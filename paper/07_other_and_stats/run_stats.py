import argparse
import csv
import json
from pathlib import Path
import sys

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from common.stats import exact_sign_flip, exact_wilcoxon, holm_correction


def load_wt_csv(path):
    rows = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[int(row["seed"])] = float(row["test_nll"])
    return [rows[s] for s in range(10)]


def load_seed_jsons(folder, prefix, field):
    return [
        json.loads((folder / f"{prefix}_seed_{s}.json").read_text(encoding="utf-8"))[field] for s in range(10)
    ]


def run_test(diffs, alternative="greater"):
    res = exact_sign_flip(diffs, alternative=alternative)
    res["p_wilcoxon"] = exact_wilcoxon(diffs, alternative=alternative)
    return res


def recompute_table14(results_dir):
    wt_dir = results_dir / "02_small_models_main" / "wt103_per_seed"
    wt = {
        name: load_wt_csv(wt_dir / f"{name}.csv")
        for name in (
            "gdn",
            "gdn_circ",
            "gdn_wide",
            "gdn_circ_wide",
            "gdn_circ_static",
            "retnet",
            "retnet_ucirc",
        )
    }
    mq = json.loads(
        (results_dir / "02_small_models_main" / "patched_mqar_summary.json").read_text(encoding="utf-8")
    )["table"]["m4"]
    zoo = json.loads(
        (results_dir / "02_small_models_main" / "zoology_mqar_summary.json").read_text(encoding="utf-8")
    )
    zoo_gdn = [zoo[f"gdn|d64|e16|seed{s}"]["mean_accuracy"] for s in range(10)]
    zoo_cwcb = [zoo[f"gdn_circ|d64|e16|seed{s}"]["mean_accuracy"] for s in range(10)]

    g_tests = {
        "G1": run_test([a - b for a, b in zip(mq["gdn_circ"]["per_seed"], mq["gdn"]["per_seed"])]),
        "G2": run_test([b - a for a, b in zip(wt["gdn_circ"], wt["gdn"])]),
        "G3": exact_sign_flip([b - a for a, b in zip(wt["gdn_circ"], wt["gdn_wide"])]),
        "G4": run_test([b - a for a, b in zip(wt["gdn_circ"], wt["gdn_circ_static"])]),
        "G5": run_test([b - a for a, b in zip(wt["gdn_circ_wide"], wt["gdn_wide"])]),
        "G6": exact_sign_flip([a - b for a, b in zip(zoo_cwcb, zoo_gdn)]),
    }
    g_tests["G6"]["p_noninferiority"] = run_test([a - b + 0.02 for a, b in zip(zoo_cwcb, zoo_gdn)])[
        "p_sign_flip"
    ]
    holm_g = holm_correction([g_tests[k]["p_sign_flip"] for k in ("G1", "G2", "G4", "G5")])
    for key, p_adj in zip(("G1", "G2", "G4", "G5"), holm_g):
        g_tests[key]["p_holm"] = p_adj

    mh_dir = results_dir / "03_write_rank_comparisons" / "multihead_per_seed"
    h8_wt = load_seed_jsons(mh_dir / "wt", "gdn_h8", "test_nll")
    h16_wt = load_seed_jsons(mh_dir / "wt", "gdn_h16", "test_nll")
    h8_mq = load_seed_jsons(mh_dir / "mqar", "gdn_h8", "accuracy")
    h16_mq = load_seed_jsons(mh_dir / "mqar", "gdn_h16", "accuracy")

    m_tests = {
        "M1": run_test([b - a for a, b in zip(wt["gdn_circ"], h8_wt)]),
        "M2": run_test([a - b for a, b in zip(mq["gdn_circ"]["per_seed"], h8_mq)]),
        "M3": run_test([b - a for a, b in zip(wt["gdn_circ"], h16_wt)]),
        "M4": run_test([a - b for a, b in zip(mq["gdn_circ"]["per_seed"], h16_mq)]),
    }
    holm_m = holm_correction([m_tests[k]["p_sign_flip"] for k in ("M1", "M2", "M3", "M4")])
    for key, p_adj in zip(("M1", "M2", "M3", "M4"), holm_m):
        m_tests[key]["p_holm"] = p_adj

    r3_json = json.loads(
        (results_dir / "04_gain_sources" / "retnet_fixed_control_stats.json").read_text(encoding="utf-8")
    )
    r_tests = {
        "R1": run_test([a - b for a, b in zip(mq["retnet_ucirc"]["per_seed"], mq["retnet"]["per_seed"])]),
        "R2": run_test([b - a for a, b in zip(wt["retnet_ucirc"], wt["retnet"])]),
        "R3": run_test(r3_json["diffs"]),
    }
    return {"G": g_tests, "M": m_tests, "R": r_tests}


def recompute_table15(results_dir):
    base = results_dir / "03_write_rank_comparisons" / "multiwrite_kda_per_seed"
    arms = (
        "gdn",
        "gdn_cwcb",
        "dp2",
        "dp2_cwcb",
        "dp2_wide",
        "dp2_matched",
        "keygate",
        "keygate_cwcb",
        "keygate_wide",
    )
    wt = {a: load_seed_jsons(base / "wt", a, "test_nll") for a in arms}
    mq = {a: load_seed_jsons(base / "mqar", a, "accuracy") for a in arms}

    def eval_group(pairs):
        out = []
        for label, left, right in pairs:
            wt_res = run_test([a - b for a, b in zip(wt[left], wt[right])], alternative="less")
            mq_res = run_test([a - b for a, b in zip(mq[left], mq[right])], alternative="greater")
            out.append((f"{label}_wt", wt_res))
            out.append((f"{label}_mqar", mq_res))
        p_holm = holm_correction([item[1]["p_sign_flip"] for item in out])
        for (_, res), p_adj in zip(out, p_holm):
            res["p_holm"] = p_adj
        return dict(out)

    d_pairs = (
        ("D1", "gdn_cwcb", "gdn"),
        ("D2", "dp2", "gdn"),
        ("D3", "gdn_cwcb", "dp2_matched"),
        ("D4", "dp2_cwcb", "dp2"),
        ("D5", "dp2_cwcb", "dp2_wide"),
        ("D6", "dp2_cwcb", "gdn_cwcb"),
    )
    k_pairs = (
        ("K1", "keygate_cwcb", "keygate"),
        ("K2", "keygate_cwcb", "keygate_wide"),
    )
    return {"D": eval_group(d_pairs), "K": eval_group(k_pairs)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=PAPER_DIR / "results")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = {
        "table14": recompute_table14(args.results_dir),
        "table15": recompute_table15(args.results_dir),
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
