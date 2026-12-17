import argparse
import itertools
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from common.copy_rules import copy_and_other_masks, top_frequent_tokens
from common.data import PackedTokenSplit, non_overlapping_starts, use_bf16
from common.gdn import build_gdn_model
from common.stats import exact_sign_flip

WEIGHTS = (1.0, 2.0, 4.0, 8.0)


def copy_masks(tokens, excluded):
    return np.stack([copy_and_other_masks(row, excluded)[0] for row in tokens])


def finetune_weighted(model, train_split, excluded, seed, copy_weight, steps=600, device="cuda"):
    torch.manual_seed(seed)
    decay = []
    rest = []
    for name, param in model.named_parameters():
        (decay if param.ndim >= 2 and "norm" not in name else rest).append(param)
    groups = [{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=3e-4, betas=(0.9, 0.98))
    rng = np.random.default_rng(1_000_003 * seed + 17)
    bf16 = use_bf16(device)
    model = model.to(device)
    model.train()
    for step in range(steps):
        lr = 3e-4 * min(1.0, (step + 1) / 60) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch = train_split.batch(rng.integers(0, len(train_split) - 257, 32), 257)
        mask = torch.from_numpy(copy_masks(batch.numpy(), excluded)).to(device)
        weights = 1.0 + (copy_weight - 1.0) * mask.float()
        batch = batch.to(device)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(batch[:, :-1])
        token_loss = F.cross_entropy(logits.float().flatten(0, 1), batch[:, 1:].flatten(), reduction="none")
        loss = (weights * token_loss.view_as(weights)).sum() / weights.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model


@torch.no_grad()
def eval_copy_and_other(model, test_split, excluded, device="cuda"):
    model.eval()
    starts = non_overlapping_starts(test_split, 256)
    bf16 = use_bf16(device)
    sums = np.zeros(3)
    counts = np.zeros(3)
    for offset in range(0, len(starts), 64):
        batch = test_split.batch(starts[offset : offset + 64], 257)
        x = batch.to(device)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(x[:, :-1])
        losses = F.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten(), reduction="none")
        losses = losses.view(len(batch), 256).cpu().numpy()
        for row, loss in zip(batch.numpy(), losses):
            copy, other = copy_and_other_masks(row, excluded)
            for i, mask in enumerate((copy, other, np.ones_like(copy))):
                sums[i] += loss[mask].sum()
                counts[i] += mask.sum()
    copy_nll, other_nll, all_nll = sums / counts
    return {"copy": copy_nll, "other": other_nll, "all": all_nll}


def frontier_gap(gdn_copy, gdn_other, cwcb_copy, cwcb_other):
    order = np.argsort(gdn_copy)
    x = np.asarray(gdn_copy)[order]
    y = np.asarray(gdn_other)[order]

    def frontier(c):
        k = int(np.clip(np.searchsorted(x, c) - 1, 0, len(x) - 2))
        if x[k + 1] == x[k]:
            return (y[k] + y[k + 1]) / 2
        return y[k] + (y[k + 1] - y[k]) * (c - x[k]) / (x[k + 1] - x[k])

    return float(np.mean([o - frontier(c) for c, o in zip(cwcb_copy, cwcb_other)]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10, 20)))
    parser.add_argument("--output", type=Path, default=Path("outputs/copy_weight_finetune.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    train_split = PackedTokenSplit(args.data_dir / "train.bin")
    test_split = PackedTokenSplit(args.data_dir / "test.bin")
    excluded = top_frequent_tokens(test_split.tokens, top_k=500)

    scores = {}
    for seed, variant, weight in itertools.product(args.seeds, ("gdn", "gdn_cwcb"), WEIGHTS):
        model = build_gdn_model(variant, seed=seed)
        path = args.checkpoint_dir / variant / f"seed_{seed}.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        finetune_weighted(model, train_split, excluded, seed, weight, device=args.device)
        scores[variant, weight, seed] = eval_copy_and_other(model, test_split, excluded, args.device)
        print(variant, weight, seed, scores[variant, weight, seed], flush=True)

    def get(variant, weight, key):
        return np.array([scores[variant, weight, s][key] for s in args.seeds])

    def point(variant, seed, key):
        return [scores[variant, w, seed][key] for w in WEIGHTS]

    gaps = []
    for s in args.seeds:
        gdn = point("gdn", s, "copy"), point("gdn", s, "other")
        cwcb = point("gdn_cwcb", s, "copy"), point("gdn_cwcb", s, "other")
        gaps.append(frontier_gap(*gdn, *cwcb))

    def did(w):
        copy = get("gdn_cwcb", w, "copy") - get("gdn", w, "copy")
        return copy - (get("gdn_cwcb", w, "other") - get("gdn", w, "other"))

    summary = {
        "frontier_gap": exact_sign_flip(gaps, alternative="less"),
        "per_weight": {f"W{w:g}": exact_sign_flip(did(w), alternative="greater") for w in WEIGHTS},
        "did_W8_minus_W1": exact_sign_flip(did(8.0) - did(1.0), alternative="less"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
