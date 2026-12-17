import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from common.data import cosine_lr_scale, use_bf16
from common.gdn import GDN_VARIANTS, build_gdn_model
from common.retnet import RETNET_VARIANTS, build_retnet_model

VOCAB_SIZE = 8192
HALF = VOCAB_SIZE // 2
NUM_VALUES = 4096
NUM_PAIRS = 32


def sample_patched_mqar(count, packs, seed):
    rng = np.random.default_rng(seed)
    context = NUM_PAIRS // packs
    ids = np.zeros((count, context + NUM_PAIRS, 2 * packs), dtype=np.int64)
    labels = np.zeros((count, NUM_PAIRS), dtype=np.int64)
    orders = np.zeros((count, NUM_PAIRS), dtype=np.int64)
    key_pool = np.arange(1, HALF)
    value_pool = np.arange(HALF, HALF + NUM_VALUES)
    for i in range(count):
        keys = rng.choice(key_pool, size=NUM_PAIRS, replace=False)
        values = rng.choice(value_pool, size=NUM_PAIRS, replace=False)
        ids[i, :context] = np.stack((keys, values), axis=1).reshape(context, 2 * packs)
        order = rng.permutation(NUM_PAIRS)
        ids[i, context:, 0] = keys[order]
        labels[i] = values[order] - HALF
        orders[i] = order
    return ids, labels, orders


class PatchedMQARModel(nn.Module):

    def __init__(
        self, variant, width=64, heads=4, layers=2, ffn=128, packs=4, seed=0, rank=8, head_v_dim=None
    ):
        super().__init__()
        options = dict(vocab=VOCAB_SIZE, width=width, heads=heads, layers=layers, ffn=ffn, seed=seed)
        options.update(rank=rank, head_v_dim=head_v_dim)
        if variant in GDN_VARIANTS:
            self.lm = build_gdn_model(variant, **options)
        elif variant in RETNET_VARIANTS:
            self.lm = build_retnet_model(variant, **options)
        else:
            raise ValueError(f"Unknown variant: {variant}")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 1)
            self.patch_in = nn.Linear(2 * packs * width, width, bias=False)
            nn.init.normal_(self.patch_in.weight, std=(2 * packs * width) ** -0.5)

    def forward(self, slot_ids):
        x = self.patch_in(self.lm.token_embedding(slot_ids).flatten(-2))
        for block in self.lm.blocks:
            x = block(x)
        values = self.lm.token_embedding.weight[HALF : HALF + NUM_VALUES]
        return F.linear(self.lm.norm(x), values)


def mqar_optimizer(model, lr):
    decay = []
    rest = []
    for name, param in model.named_parameters():
        (decay if param.ndim >= 2 and "norm" not in name else rest).append(param)
    groups = [{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98))


@torch.no_grad()
def predict_patched(model, ids, packs, device, batch_size=256):
    model.eval()
    context = NUM_PAIRS // packs
    bf16 = use_bf16(device)
    preds = []
    for offset in range(0, len(ids), batch_size):
        batch = torch.from_numpy(ids[offset : offset + batch_size]).to(device)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(batch)[:, context:]
        preds.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(preds)


def train_and_eval_patched(
    model,
    *,
    packs=4,
    seed=0,
    data_seed=None,
    eval_seed=None,
    train_samples=100_000,
    epochs=16,
    batch_size=128,
    lr=3e-3,
    device="cuda",
):
    if data_seed is None:
        data_seed = 10_000 + 100 * packs + seed
    if eval_seed is None:
        eval_seed = 99_000_000 + packs
    model = model.to(device)
    train_x, train_y, _ = sample_patched_mqar(train_samples, packs, data_seed)
    test_x, test_y, _ = sample_patched_mqar(2000, packs, eval_seed)

    context = NUM_PAIRS // packs
    total = epochs * math.ceil(train_samples / batch_size)
    warmup = max(1, total // 50)
    optimizer = mqar_optimizer(model, lr)
    bf16 = use_bf16(device)
    step = 0
    for epoch in range(epochs):
        model.train()
        order = np.random.default_rng(seed * 1000 + epoch).permutation(train_samples)
        for offset in range(0, train_samples, batch_size):
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = lr * cosine_lr_scale(step, total, warmup)
            idx = order[offset : offset + batch_size]
            bx = torch.from_numpy(train_x[idx]).to(device)
            by = torch.from_numpy(train_y[idx]).to(device)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
                logits = model(bx)[:, context:]
            loss = F.cross_entropy(logits.float().flatten(0, 1), by.flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    preds = predict_patched(model, test_x, packs, device)
    accuracy = float((preds == test_y).mean())
    return {"accuracy": accuracy, "parameters": sum(p.numel() for p in model.parameters())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gdn", "gdn_cwcb", "retnet", "retnet_ucwcb"])
    parser.add_argument("--packs", type=int, default=4, choices=(1, 2, 4))
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/patched_mqar"))
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for variant in args.models:
        rows = []
        for seed in args.seeds:
            model = PatchedMQARModel(
                variant, heads=args.heads, head_v_dim=64 // args.heads, packs=args.packs, seed=seed
            )
            res = train_and_eval_patched(
                model, packs=args.packs, seed=seed, epochs=args.epochs, device=args.device
            )
            rows.append({"seed": seed, **res})
            print(f"{variant} m={args.packs} seed={seed} acc={res['accuracy']:.4f}", flush=True)
            if args.save_checkpoints:
                folder = args.output_dir / "checkpoints" / variant
                folder.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), folder / f"m{args.packs}_s{seed}.pt")
        mean = sum(r["accuracy"] for r in rows) / len(rows)
        summary[variant] = {"mean_accuracy": mean, "per_seed": rows}

    path = args.output_dir / f"summary_m{args.packs}.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
