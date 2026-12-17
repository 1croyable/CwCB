import argparse
import json
from pathlib import Path
import sys
import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
for path in (str(PAPER_DIR), str(PAPER_DIR / "02_small_models_main"), str(Path(__file__).resolve().parent)):
    if path not in sys.path:
        sys.path.insert(0, path)

from common.data import PackedTokenSplit, evaluate_wikitext_lm, train_wikitext_lm
from common.stats import exact_sign_flip, holm_correction, paired_t_ci95
from mechanisms import ARMS, build_arm_lm, build_arm_patched
from train_patched_mqar import train_and_eval_patched

DELTA_CONTRASTS = (
    ("D1", "gdn_cwcb", "gdn"),
    ("D2", "dp2", "gdn"),
    ("D3", "gdn_cwcb", "dp2_matched"),
    ("D4", "dp2_cwcb", "dp2"),
    ("D5", "dp2_cwcb", "dp2_wide"),
    ("D6", "dp2_cwcb", "gdn_cwcb"),
)

KEYGATE_CONTRASTS = (
    ("K1", "keygate_cwcb", "keygate"),
    ("K2", "keygate_cwcb", "keygate_wide"),
)


def summarize_contrasts(wt_scores, mq_scores, contrasts):
    entries = []
    for label, left, right in contrasts:
        if left in wt_scores and right in wt_scores:
            diffs = [a - b for a, b in zip(wt_scores[left], wt_scores[right])]
            res = exact_sign_flip(diffs, alternative="less")
            res["ci95"] = paired_t_ci95(diffs)
            entries.append((f"{label}_wt", res))
        if left in mq_scores and right in mq_scores:
            diffs = [a - b for a, b in zip(mq_scores[left], mq_scores[right])]
            res = exact_sign_flip(diffs, alternative="greater")
            res["ci95"] = paired_t_ci95(diffs)
            entries.append((f"{label}_mqar", res))

    if entries:
        adjusted = holm_correction([e[1]["p_sign_flip"] for e in entries])
        for (_, res), p_holm in zip(entries, adjusted):
            res["p_holm"] = p_holm
    return dict(entries)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("wikitext", "patched_mqar", "both"), default="both")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/multiwrite_kda"))
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    wt_scores = {}
    mq_scores = {}

    if args.task in ("wikitext", "both"):
        if args.data_dir is None:
            raise ValueError("--data-dir is required for wikitext")
        train_split = PackedTokenSplit(args.data_dir / "train.bin")
        test_split = PackedTokenSplit(args.data_dir / "test.bin")
        for arm in args.arms:
            vals = []
            for seed in args.seeds:
                model = build_arm_lm(arm, seed)
                train_wikitext_lm(model, train_split, seed=seed, device=args.device)
                scores = evaluate_wikitext_lm(model, test_split, device=args.device)
                vals.append(scores["nll"])
                print(f"WT103 {arm} seed={seed} nll={scores['nll']:.4f}", flush=True)
            wt_scores[arm] = vals

    if args.task in ("patched_mqar", "both"):
        for arm in args.arms:
            vals = []
            for seed in args.seeds:
                model = build_arm_patched(arm, seed)
                scores = train_and_eval_patched(model, packs=4, seed=seed, device=args.device)
                vals.append(scores["accuracy"])
                print(f"MQAR {arm} seed={seed} acc={scores['accuracy']:.4f}", flush=True)
                if args.save_checkpoints:
                    folder = args.output_dir / "checkpoints" / arm
                    folder.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), folder / f"m4_s{seed}.pt")
            mq_scores[arm] = vals

    report = {
        "wt_means": {k: sum(v) / len(v) for k, v in wt_scores.items()},
        "mqar_means": {k: sum(v) / len(v) for k, v in mq_scores.items()},
        "delta_tests": summarize_contrasts(wt_scores, mq_scores, DELTA_CONTRASTS),
        "keygate_tests": summarize_contrasts(wt_scores, mq_scores, KEYGATE_CONTRASTS),
    }
    (args.output_dir / "analysis.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
