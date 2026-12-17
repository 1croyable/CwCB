import argparse
import csv
import json
from pathlib import Path
import sys
import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from common.data import PackedTokenSplit, evaluate_wikitext_lm, train_wikitext_lm
from common.gdn import build_gdn_model
from common.retnet import build_retnet_model

MODEL_SPECS = {
    "gdn": ("gdn", "gdn", 96),
    "gdn_cwcb": ("gdn", "gdn_cwcb", 96),
    "gdn_ffn288": ("gdn", "gdn", 288),
    "gdn_cwcb_ffn288": ("gdn", "gdn_cwcb", 288),
    "gdn_cwcb_fixed": ("gdn", "gdn_cwcb_fixed", 96),
    "retnet": ("retnet", "retnet", 110),
    "retnet_ucwcb": ("retnet", "retnet_ucwcb", 110),
}


def build_model(name, seed, vocab_size=50257):
    family, variant, ffn = MODEL_SPECS[name]
    if family == "gdn":
        return build_gdn_model(variant, vocab=vocab_size, width=64, heads=4, layers=3, ffn=ffn, seed=seed)
    return build_retnet_model(variant, vocab=vocab_size, width=64, heads=4, layers=3, ffn=ffn, seed=seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/wt103"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gdn", "gdn_cwcb", "retnet", "retnet_ucwcb"],
        choices=list(MODEL_SPECS),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    train_split = PackedTokenSplit(args.data_dir / "train.bin")
    test_split = PackedTokenSplit(args.data_dir / "test.bin")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for name in args.models:
        rows = []
        for seed in args.seeds:
            model = build_model(name, seed)
            params = sum(p.numel() for p in model.parameters())
            train_wikitext_lm(model, train_split, seed=seed, updates=args.updates, device=args.device)
            scores = evaluate_wikitext_lm(model, test_split, device=args.device)
            row = {
                "model": name,
                "seed": seed,
                "parameters": params,
                "state_elements": model.state_elements(),
                "test_nll": scores["nll"],
                "test_ppl": scores["ppl"],
            }
            rows.append(row)
            print(f"{name} seed={seed} nll={scores['nll']:.4f} ppl={scores['ppl']:.2f}", flush=True)

            if args.save_checkpoints:
                ckpt_dir = args.output_dir / "checkpoints" / name
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), ckpt_dir / f"seed_{seed}.pt")

        csv_path = args.output_dir / f"{name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        summary[name] = {
            "mean_nll": sum(r["test_nll"] for r in rows) / len(rows),
            "mean_ppl": sum(r["test_ppl"] for r in rows) / len(rows),
            "parameters": rows[0]["parameters"],
        }

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
