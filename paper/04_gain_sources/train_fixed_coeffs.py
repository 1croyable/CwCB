import argparse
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
from common.stats import exact_sign_flip, exact_wilcoxon


def run_backbone(backbone, train_split, test_split, seeds, device):
    if backbone == "gdn":
        dyn_fn = lambda s: build_gdn_model("gdn_cwcb", seed=s)
        fix_fn = lambda s: build_gdn_model("gdn_cwcb_fixed", seed=s)
    else:
        dyn_fn = lambda s: build_retnet_model("retnet_ucwcb_dynamic_residual", seed=s)
        fix_fn = lambda s: build_retnet_model("retnet_ucwcb_fixed", seed=s)

    dyn_nlls = []
    fix_nlls = []
    for seed in seeds:
        dyn = dyn_fn(seed)
        train_wikitext_lm(dyn, train_split, seed=seed, device=device)
        d_nll = evaluate_wikitext_lm(dyn, test_split, device=device)["nll"]

        fix = fix_fn(seed)
        train_wikitext_lm(fix, train_split, seed=seed, device=device)
        f_nll = evaluate_wikitext_lm(fix, test_split, device=device)["nll"]

        dyn_nlls.append(d_nll)
        fix_nlls.append(f_nll)
        print(f"{backbone} seed={seed} dynamic={d_nll:.4f} fixed={f_nll:.4f}", flush=True)

    gains = [f - d for f, d in zip(fix_nlls, dyn_nlls)]
    stats = exact_sign_flip(gains, alternative="greater")
    stats["p_wilcoxon"] = exact_wilcoxon(gains, alternative="greater")
    stats["mean_dynamic_nll"] = sum(dyn_nlls) / len(dyn_nlls)
    stats["mean_fixed_nll"] = sum(fix_nlls) / len(fix_nlls)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--backbones", nargs="+", default=["gdn", "retnet"], choices=("gdn", "retnet"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--output", type=Path, default=Path("outputs/fixed_coeffs.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    train_split = PackedTokenSplit(args.data_dir / "train.bin")
    test_split = PackedTokenSplit(args.data_dir / "test.bin")
    report = {b: run_backbone(b, train_split, test_split, args.seeds, args.device) for b in args.backbones}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
