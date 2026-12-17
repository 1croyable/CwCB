import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from common.data import PackedTokenSplit, evaluate_wikitext_lm, train_wikitext_lm
from common.gdn import build_gdn_model
from common.stats import exact_sign_flip, holm_correction, paired_t_ci95

ARMS = ("gdn", "gdn_cwcb_write_only", "gdn_cwcb_read_only", "gdn_cwcb")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20, 30)))
    parser.add_argument("--output", type=Path, default=Path("outputs/one_sided.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    train_split = PackedTokenSplit(args.data_dir / "train.bin")
    test_split = PackedTokenSplit(args.data_dir / "test.bin")

    nlls = {}
    params = {}
    for arm in ARMS:
        vals = []
        for seed in args.seeds:
            model = build_gdn_model(arm, seed=seed)
            params[arm] = sum(p.numel() for p in model.parameters())
            train_wikitext_lm(model, train_split, seed=seed, device=args.device)
            val = evaluate_wikitext_lm(model, test_split, device=args.device)["nll"]
            vals.append(val)
            print(f"{arm} seed={seed} nll={val:.4f}", flush=True)
        nlls[arm] = vals

    gdn = np.array(nlls["gdn"])
    both = np.array(nlls["gdn_cwcb"])
    write = np.array(nlls["gdn_cwcb_write_only"])
    read = np.array(nlls["gdn_cwcb_read_only"])
    tests = {
        "H1_read_only_minus_gdn": exact_sign_flip(read - gdn, alternative="less"),
        "H2_write_only_minus_gdn": exact_sign_flip(write - gdn, alternative="less"),
        "H3_read_only_minus_write_only": exact_sign_flip(read - write, alternative="two-sided"),
        "H4_read_only_noninferior": exact_sign_flip(read - both - 0.005, alternative="less"),
        "H5_write_only_noninferior": exact_sign_flip(write - both - 0.005, alternative="less"),
    }
    p_holm = holm_correction([t["p_sign_flip"] for t in tests.values()])
    for test, p in zip(tests.values(), p_holm):
        test["p_holm"] = p

    report = {
        "parameters": params,
        "means": {k: float(np.mean(v)) for k, v in nlls.items()},
        "tests": tests,
        "write_only_minus_both_ci95": paired_t_ci95(write - both),
        "per_seed": nlls,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
