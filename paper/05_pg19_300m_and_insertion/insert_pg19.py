import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
for path in (str(HERE.parent), str(HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)

from common.data import BookWindowSampler, PackedTokenSplit, cosine_lr_scale, load_pg19_metadata, use_bf16
from common.pg19_model import insert_cwcb_pg19, load_pg19_checkpoint
from common.stats import holm_correction, paired_bootstrap
from train_pg19_300m import evaluate_pg19_books

CONFIGS = {
    "config1": {"updates": 2000, "warmup": 100, "lr_bind": 1e-3, "arms": ("A0", "A1", "A2")},
    "config2": {"updates": 8000, "warmup": 500, "lr_bind": 3e-4, "arms": ("A0", "A1", "A2")},
    "config3": {"updates": 20000, "warmup": 500, "lr_bind": 3e-4, "arms": ("A0", "A1")},
}
BINDING = ("kz_proj", "qz_proj", "code")


def is_binding(name):
    return any(name.endswith(b) or f".{b}." in name for b in BINDING)


def retrofit_optimizer(model, arm, lr_bind):
    groups = []
    for bind in (False, True):
        params = [(n, p) for n, p in model.named_parameters() if is_binding(n) == bind]
        if arm == "A2" and not bind:
            for _, p in params:
                p.requires_grad_(False)
            continue
        lr = lr_bind if bind else 5e-5
        decay = [p for n, p in params if p.ndim >= 2 and "norm" not in n and "embedding" not in n]
        rest = [p for n, p in params if not (p.ndim >= 2 and "norm" not in n and "embedding" not in n)]
        groups.append({"params": decay, "weight_decay": 0.1, "base_lr": lr})
        groups.append({"params": rest, "weight_decay": 0.0, "base_lr": lr})
    groups = [g for g in groups if g["params"]]
    return torch.optim.AdamW(groups, lr=5e-5, betas=(0.9, 0.95))


def finetune_pg19_arm(model, train_split, arm, cfg, micro_batch=8, device="cuda"):
    meta = load_pg19_metadata()
    sampler = BookWindowSampler(meta["splits"]["train"]["books"], 1024, 77000)
    optimizer = retrofit_optimizer(model, arm, cfg["lr_bind"])
    trainable = [p for g in optimizer.param_groups for p in g["params"]]
    bf16 = use_bf16(device)
    sequences = 16
    model.train()
    for step in range(1, cfg["updates"] + 1):
        scale = cosine_lr_scale(step, cfg["updates"], cfg["warmup"])
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * scale
        batch = train_split.batch(sampler.batch(step, sequences), 1025)
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, sequences, micro_batch):
            part = batch[offset : offset + micro_batch].to(device)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
                logits = model(part[:, :-1])
            loss = F.cross_entropy(logits.float().flatten(0, 1), part[:, 1:].flatten())
            (loss * part.shape[0] / sequences).backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=list(CONFIGS), default="config3")
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/insert_pg19"))
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = CONFIGS[args.config]
    train_split = PackedTokenSplit(args.data_dir / "train.bin")
    test_split = PackedTokenSplit(args.data_dir / "test.bin")
    test_books = load_pg19_metadata()["splits"]["test"]["books"]
    out_dir = args.output_dir / args.config
    out_dir.mkdir(parents=True, exist_ok=True)

    start = load_pg19_checkpoint(args.baseline_checkpoint, arm="baseline", device=args.device)
    _, books = evaluate_pg19_books(start, test_split, test_books, device=args.device)
    per_arm = {"start": books}
    summary = {"config": args.config, **cfg, "arms": {}}
    for arm in cfg["arms"]:
        model = load_pg19_checkpoint(args.baseline_checkpoint, arm="baseline", device=args.device)
        model.layer_checkpoint = True
        if arm != "A0":
            model = insert_cwcb_pg19(model, seed=77000)
        model = finetune_pg19_arm(model, train_split, arm, cfg, args.micro_batch, args.device)
        scores, books = evaluate_pg19_books(model, test_split, test_books, device=args.device)
        per_arm[arm] = books
        summary["arms"][arm] = scores
        path = out_dir / f"{arm}_per_book.json"
        path.write_text(json.dumps(books, indent=2) + "\n", encoding="utf-8")
        print(f"{args.config} {arm} test_nll={scores['nll']:.6f}", flush=True)

    ids = sorted(per_arm["A0"])

    def gap(a, b):
        return np.array([per_arm[a][k]["nll"] - per_arm[b][k]["nll"] for k in ids])

    tests = {"A1_minus_A0": paired_bootstrap(gap("A1", "A0"), resamples=10000, seed=0, alternative="less")}
    if "A2" in per_arm:
        tests["A2_minus_start"] = paired_bootstrap(
            gap("A2", "start"), resamples=10000, seed=0, alternative="less"
        )
        p_holm = holm_correction([t["p_one_sided"] for t in tests.values()])
        for test, p in zip(tests.values(), p_holm):
            test["p_holm"] = p
    summary["tests"] = tests
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
