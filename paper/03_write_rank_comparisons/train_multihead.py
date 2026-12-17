import argparse
import json
from pathlib import Path
import sys
import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
for path in (str(PAPER_DIR), str(PAPER_DIR / "02_small_models_main")):
    if path not in sys.path:
        sys.path.insert(0, path)

from common.data import PackedTokenSplit, evaluate_wikitext_lm, train_wikitext_lm
from common.gdn import build_gdn_model
from common.stats import exact_sign_flip, holm_correction
from train_patched_mqar import PatchedMQARModel, train_and_eval_patched

MULTIHEAD_SPECS = {
    "gdn_h8": {"heads": 8, "head_v_dim": 8, "wt_ffn": 104, "mq_ffn": 136},
    "gdn_h16": {"heads": 16, "head_v_dim": 4, "wt_ffn": 96, "mq_ffn": 128},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("wikitext", "patched_mqar", "both"), default="both")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--models", nargs="+", default=["gdn_h8", "gdn_h16"], choices=list(MULTIHEAD_SPECS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/multihead"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"wikitext": {}, "patched_mqar": {}}

    if args.task in ("wikitext", "both"):
        if args.data_dir is None:
            raise ValueError("--data-dir is required for wikitext")
        train_split = PackedTokenSplit(args.data_dir / "train.bin")
        test_split = PackedTokenSplit(args.data_dir / "test.bin")
        for name in args.models:
            spec = MULTIHEAD_SPECS[name]
            rows = []
            for seed in args.seeds:
                model = build_gdn_model(
                    "gdn",
                    heads=spec["heads"],
                    head_v_dim=spec["head_v_dim"],
                    ffn=spec["wt_ffn"],
                    seed=seed,
                )
                train_wikitext_lm(model, train_split, seed=seed, device=args.device)
                scores = evaluate_wikitext_lm(model, test_split, device=args.device)
                rows.append(
                    {"seed": seed, "parameters": sum(p.numel() for p in model.parameters()), **scores}
                )
                print(f"WT103 {name} seed={seed} nll={scores['nll']:.4f}", flush=True)
            report["wikitext"][name] = {
                "mean_nll": sum(r["nll"] for r in rows) / len(rows),
                "per_seed": rows,
            }

    if args.task in ("patched_mqar", "both"):
        for name in args.models:
            spec = MULTIHEAD_SPECS[name]
            rows = []
            for seed in args.seeds:
                model = PatchedMQARModel(
                    "gdn",
                    heads=spec["heads"],
                    head_v_dim=spec["head_v_dim"],
                    ffn=spec["mq_ffn"],
                    packs=4,
                    seed=seed,
                )
                scores = train_and_eval_patched(model, packs=4, seed=seed, device=args.device)
                rows.append({"seed": seed, **scores})
                print(f"MQAR {name} seed={seed} acc={scores['accuracy']:.4f}", flush=True)
            report["patched_mqar"][name] = {
                "mean_accuracy": sum(r["accuracy"] for r in rows) / len(rows),
                "per_seed": rows,
            }

    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
