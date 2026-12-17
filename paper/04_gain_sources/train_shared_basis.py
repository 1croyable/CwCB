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
from common.retnet import build_retnet_model
from common.stats import exact_sign_flip, holm_correction, paired_t_ci95, tost_equivalence
from train_patched_mqar import PatchedMQARModel, train_and_eval_patched


def run_wt103(train_split, test_split, seeds, device):
    configs = {
        "gdn": ("gdn", 8),
        "gdn_cwcb": ("gdn_cwcb", 8),
        "gdn_shared_r8": ("gdn_cwcb_shared", 8),
        "gdn_shared_r48": ("gdn_cwcb_shared", 48),
        "retnet_ucwcb": ("retnet_ucwcb", 8),
        "retnet_shared_r8": ("retnet_ucwcb_shared", 8),
    }

    scores = {}
    for name, (variant, rank) in configs.items():
        vals = []
        for seed in seeds:
            if variant.startswith("gdn"):
                model = build_gdn_model(variant, rank=rank, seed=seed)
            else:
                model = build_retnet_model(variant, rank=rank, seed=seed)
            train_wikitext_lm(model, train_split, seed=seed, device=device)
            nll = evaluate_wikitext_lm(model, test_split, device=device)["nll"]
            vals.append(nll)
            print(f"WT103 {name} seed={seed} nll={nll:.4f}", flush=True)
        scores[name] = vals

    gdn_gain = [s - c for s, c in zip(scores["gdn_shared_r8"], scores["gdn_cwcb"])]
    ret_gain = [s - c for s, c in zip(scores["retnet_shared_r8"], scores["retnet_ucwcb"])]
    r48_gain = [s - c for s, c in zip(scores["gdn_shared_r48"], scores["gdn_cwcb"])]

    f1_gdn = exact_sign_flip(gdn_gain, alternative="greater")
    f1_ret = exact_sign_flip(ret_gain, alternative="greater")
    p_holm = holm_correction([f1_gdn["p_sign_flip"], f1_ret["p_sign_flip"]])
    f1_gdn["p_holm"], f1_ret["p_holm"] = p_holm

    matched = exact_sign_flip(r48_gain, alternative="greater")
    r48_vs_r8 = [a - b for a, b in zip(scores["gdn_shared_r48"], scores["gdn_shared_r8"])]

    return {
        "means": {k: sum(v) / len(v) for k, v in scores.items()},
        "per_seed": scores,
        "F1_gdn": f1_gdn,
        "F1_retnet": f1_ret,
        "cwcb_vs_shared_r48": matched,
        "shared_r48_minus_r8_ci95": paired_t_ci95(r48_vs_r8),
    }


def run_factorial_mqar(seeds, device):
    report = {}
    pairs = (("gdn", "gdn_cwcb", "gdn_cwcb_shared"), ("retnet", "retnet_ucwcb", "retnet_ucwcb_shared"))
    for backbone, per_var, shared_var in pairs:
        grid = {}
        for heads in (1, 2, 4):
            for packs in (1, 2, 4):
                acc = {per_var: [], shared_var: []}
                for seed in seeds:
                    for variant in (shared_var, per_var):
                        model = PatchedMQARModel(
                            variant, heads=heads, head_v_dim=64 // heads, packs=packs, seed=seed
                        )
                        res = train_and_eval_patched(
                            model,
                            packs=packs,
                            seed=seed,
                            data_seed=10_000 + seed,
                            eval_seed=87_000_000,
                            device=device,
                        )
                        acc[variant].append(res["accuracy"])
                diffs = [a - b for a, b in zip(acc[per_var], acc[shared_var])]
                cell = {"shared": acc[shared_var], "cwcb": acc[per_var], "diffs": diffs}
                cell["diff_mean"] = sum(diffs) / len(diffs)
                if packs == 1:
                    cell["F2_tost"] = tost_equivalence(diffs, margin=0.02)
                grid[f"H{heads}_m{packs}"] = cell
                print(f"{backbone} H={heads} m={packs} D={cell['diff_mean']:+.3f}", flush=True)

        inter = []
        for i in range(len(seeds)):
            low = grid["H1_m4"]["diffs"][i] - grid["H1_m1"]["diffs"][i]
            high = grid["H4_m4"]["diffs"][i] - grid["H4_m1"]["diffs"][i]
            inter.append(low - high)
        report[backbone] = {"grid": grid, "F3_interaction": exact_sign_flip(inter, alternative="greater")}

    p_values = [report[b]["F3_interaction"]["p_sign_flip"] for b in ("gdn", "retnet")]
    for backbone, p in zip(("gdn", "retnet"), holm_correction(p_values)):
        report[backbone]["F3_interaction"]["p_holm"] = p
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("wikitext", "factorial_mqar", "both"), default="both")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20, 30)))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/shared_basis"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.task in ("wikitext", "both"):
        if args.data_dir is None:
            raise ValueError("--data-dir is required for wikitext")
        train_split = PackedTokenSplit(args.data_dir / "train.bin")
        test_split = PackedTokenSplit(args.data_dir / "test.bin")
        wt_report = run_wt103(train_split, test_split, args.seeds, args.device)
        (args.output_dir / "wt103_shared_basis.json").write_text(
            json.dumps(wt_report, indent=2) + "\n", encoding="utf-8"
        )

    if args.task in ("factorial_mqar", "both"):
        mq_report = run_factorial_mqar(args.seeds, args.device)
        (args.output_dir / "factorial_mqar.json").write_text(
            json.dumps(mq_report, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
