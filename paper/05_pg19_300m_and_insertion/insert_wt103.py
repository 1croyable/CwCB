import argparse
import copy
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

from common.data import PackedTokenSplit, evaluate_wikitext_lm, use_bf16
from common.gdn import build_gdn_model, insert_cwcb_small
from common.stats import exact_sign_flip, holm_correction

BINDING = ("kz_proj", "qz_proj", "code")


def is_binding(name):
    return any(f".{b}" in name or name.startswith(b) for b in BINDING)


def finetune_arm(model, train_split, seed, arm, updates=1500, device="cuda"):
    torch.manual_seed(seed)
    groups = []
    for bind in (False, True):
        params = [(n, p) for n, p in model.named_parameters() if is_binding(n) == bind]
        if arm == "A2" and not bind:
            for _, p in params:
                p.requires_grad_(False)
            continue
        lr = 1e-3 if bind else 3e-4
        decay = [p for n, p in params if p.ndim >= 2 and "norm" not in n]
        rest = [p for n, p in params if not (p.ndim >= 2 and "norm" not in n)]
        groups.append({"params": decay, "weight_decay": 0.1, "base_lr": lr})
        groups.append({"params": rest, "weight_decay": 0.0, "base_lr": lr})
    groups = [g for g in groups if g["params"]]
    optimizer = torch.optim.AdamW(groups, lr=3e-4, betas=(0.9, 0.98))
    trainable = [p for g in groups for p in g["params"]]
    rng = np.random.default_rng(1_000_003 * seed + 17)
    bf16 = use_bf16(device)
    model = model.to(device)
    model.train()
    for step in range(updates):
        scale = min(1.0, (step + 1) / 60) * 0.5 * (1 + math.cos(math.pi * step / updates))
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * scale
        starts = rng.integers(0, len(train_split) - 257, 32)
        batch = train_split.batch(starts, 257).to(device)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.float().flatten(0, 1), batch[:, 1:].flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10, 20)))
    parser.add_argument("--updates", type=int, default=1500, choices=(260, 1500))
    parser.add_argument("--output", type=Path, default=Path("outputs/insert_wt103.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    train_split = PackedTokenSplit(args.data_dir / "train.bin")
    test_split = PackedTokenSplit(args.data_dir / "test.bin")

    rows = []
    max_insert_diff = 0.0
    for seed in args.seeds:
        base = build_gdn_model("gdn", seed=seed).to(args.device)
        base.load_state_dict(
            torch.load(args.checkpoint_dir / f"seed_{seed}.pt", map_location=args.device, weights_only=True)
        )
        start_nll = evaluate_wikitext_lm(base, test_split, device=args.device)["nll"]

        a1_model = insert_cwcb_small(copy.deepcopy(base), seed=seed)
        inserted_nll = evaluate_wikitext_lm(a1_model, test_split, device=args.device)["nll"]
        max_insert_diff = max(max_insert_diff, abs(inserted_nll - start_nll))

        a0_model = finetune_arm(
            copy.deepcopy(base), train_split, seed, "A0", updates=args.updates, device=args.device
        )
        a1_model = finetune_arm(a1_model, train_split, seed, "A1", updates=args.updates, device=args.device)
        a2_model = finetune_arm(
            insert_cwcb_small(copy.deepcopy(base), seed=seed),
            train_split,
            seed,
            "A2",
            updates=args.updates,
            device=args.device,
        )

        row = {
            "seed": seed,
            "start": start_nll,
            "A0": evaluate_wikitext_lm(a0_model, test_split, device=args.device)["nll"],
            "A1": evaluate_wikitext_lm(a1_model, test_split, device=args.device)["nll"],
            "A2": evaluate_wikitext_lm(a2_model, test_split, device=args.device)["nll"],
        }
        rows.append(row)
        print(
            f"seed={seed} A1-A0={row['A1'] - row['A0']:+.5f} A2-start={row['A2'] - row['start']:+.5f}",
            flush=True,
        )

    r1 = exact_sign_flip([r["A1"] - r["A0"] for r in rows], alternative="less")
    r2 = exact_sign_flip([r["A2"] - r["start"] for r in rows], alternative="less")
    r1["p_holm"], r2["p_holm"] = holm_correction([r1["p_sign_flip"], r2["p_sign_flip"]])

    report = {
        "updates": args.updates,
        "insertion_max_abs_nll_change": max_insert_diff,
        "A1_minus_A0": r1,
        "A2_minus_start": r2,
        "per_seed": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
