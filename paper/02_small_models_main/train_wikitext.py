import argparse
import csv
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
    parser.add_argument("--data-dir", type=Path, default=Path("data/wt103"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/wt103"))
    parser.add_argument("--models", nargs="+", default=["gdn", "gdn_cwcb", "retnet", "retnet_ucwcb"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_split = PackedTokenSplit(args.data_dir / "train.bin")
    test_split = PackedTokenSplit(args.data_dir / "test.bin")
    for name in args.models:
        folder = args.output_dir / "checkpoints" / name
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for seed in args.seeds:
            model = build_model(name, seed)
            train_wikitext_lm(model, train_split, seed=seed, device=device)
            scores = evaluate_wikitext_lm(model, test_split, device=device)
            rows.append(
                {
                    "model": name,
                    "seed": seed,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "state_elements": model.state_elements(),
                    "test_nll": scores["nll"],
                }
            )
            torch.save(model.state_dict(), folder / f"seed_{seed}.pt")
            print(f"{name} seed={seed} nll={scores['nll']:.4f}", flush=True)
        with (args.output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
