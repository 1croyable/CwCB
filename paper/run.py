import argparse
from pathlib import Path
import subprocess
import sys

PAPER = Path(__file__).resolve().parent
WT = Path("data/wt103")
PG = Path("data/pg19")
OUT = Path("outputs")


def script(path, *args):
    subprocess.run([sys.executable, str(PAPER / path)] + [str(a) for a in args], check=True)


def wt103_data():
    if not (WT / "train.bin").exists():
        script("data/prepare_wikitext103.py", "--output-dir", WT)
    return WT


def pg19_data():
    if not (PG / "train.bin").exists():
        script("data/prepare_pg19.py", "--output-dir", PG)
    return PG


def wt103_checkpoints(models, first_seed):
    folder = OUT / "wt103" if first_seed == 0 else OUT / f"wt103_s{first_seed}"
    seeds = list(range(first_seed, first_seed + 10))
    for model in models:
        done = [(folder / "checkpoints" / model / f"seed_{s}.pt").exists() for s in seeds]
        if not all(done):
            args = ["--data-dir", wt103_data(), "--output-dir", folder, "--models", model, "--seeds"] + seeds
            script("02_small_models_main/train_wikitext.py", *args)
    return folder / "checkpoints"


def pg19_checkpoint(arm):
    path = OUT / "pg19_300m" / arm / "best_model.pt"
    if not path.exists():
        micro_batch = 4 if arm == "baseline" else 16
        args = ["--data-dir", pg19_data(), "--arm", arm, "--micro-batch", micro_batch]
        script("05_pg19_300m_and_insertion/train_pg19_300m.py", *args)
    return path


def operator_checks():
    script("01_operator_and_checks/check_zero_init.py")
    script("01_operator_and_checks/benchmark_binding.py", "--output", OUT / "01_binding_benchmark.json")


def main_results():
    wt103_checkpoints(["gdn", "gdn_cwcb", "retnet", "retnet_ucwcb"], 0)
    script("02_small_models_main/train_patched_mqar.py", "--output-dir", OUT / "02_patched_mqar")


def single_association():
    script("02_small_models_main/train_zoology_mqar.py", "--output-dir", OUT / "03_zoology_mqar")
    args = ["--packs", 1, "--models", "gdn", "gdn_cwcb", "--seeds", 0, 1, 2]
    script("02_small_models_main/train_patched_mqar.py", *args, "--output-dir", OUT / "03_patched_mqar_m1")


def recall_per_position():
    folder = OUT / "04_mqar_checkpoints"
    if not (folder / "checkpoints" / "gdn_cwcb" / "m4_s9.pt").exists():
        args = ["--task", "patched_mqar", "--arms", "gdn", "gdn_cwcb", "--output-dir", folder]
        script("03_write_rank_comparisons/train_multiwrite_kda.py", *args, "--save-checkpoints")
    args = ["--checkpoint-dir", folder / "checkpoints", "--output", OUT / "04_mqar_slots.json"]
    script("02_small_models_main/eval_mqar_slots.py", *args)


def write_rank():
    checkpoints = wt103_checkpoints(["gdn_cwcb"], 0)
    for seed in range(10):
        args = ["--mode", "wt103", "--data-bin", wt103_data() / "test.bin"]
        args += ["--checkpoint", checkpoints / "gdn_cwcb" / f"seed_{seed}.pt"]
        args += ["--output", OUT / "05_write_rank" / f"wt103_s{seed}.json"]
        script("02_small_models_main/eval_write_rank.py", *args)
    args = ["--mode", "pg19", "--data-bin", pg19_data() / "test.bin", "--checkpoint", pg19_checkpoint("cwcb")]
    script("02_small_models_main/eval_write_rank.py", *args, "--output", OUT / "05_write_rank" / "pg19.json")


def multihead():
    args = ["--data-dir", wt103_data(), "--output-dir", OUT / "06_multihead"]
    script("03_write_rank_comparisons/train_multihead.py", *args)


def two_writes():
    arms = ["gdn", "gdn_cwcb", "dp2", "dp2_cwcb", "dp2_wide", "dp2_matched"]
    args = ["--data-dir", wt103_data(), "--output-dir", OUT / "07_two_writes", "--arms"] + arms
    script("03_write_rank_comparisons/train_multiwrite_kda.py", *args)


def key_gating():
    arms = ["keygate", "keygate_cwcb", "keygate_wide"]
    args = ["--data-dir", wt103_data(), "--output-dir", OUT / "08_key_gating", "--arms"] + arms
    script("03_write_rank_comparisons/train_multiwrite_kda.py", *args)


def wider_ffn():
    wt103_checkpoints(["gdn", "gdn_cwcb", "gdn_ffn288", "gdn_cwcb_ffn288"], 0)


def fixed_coefficients():
    args = ["--data-dir", wt103_data(), "--output", OUT / "10_fixed_coeffs.json"]
    script("04_gain_sources/train_fixed_coeffs.py", *args)


def shared_basis():
    args = ["--task", "wikitext", "--data-dir", wt103_data(), "--output-dir", OUT / "11_shared_basis"]
    script("04_gain_sources/train_shared_basis.py", *args)


def one_sided():
    args = ["--data-dir", wt103_data(), "--output", OUT / "12_one_sided.json"]
    script("04_gain_sources/train_one_sided.py", *args)


def factorial_mqar():
    args = ["--task", "factorial_mqar", "--output-dir", OUT / "13_factorial_mqar"]
    script("04_gain_sources/train_shared_basis.py", *args)


def higher_rank():
    for mode in ["select", "confirm_retnet", "confirm_gdn"]:
        args = ["--mode", mode, "--output-dir", OUT / "14_r32", "--save-checkpoints"]
        script("04_gain_sources/train_r32_confirm.py", *args)


def pg19_300m():
    for arm in ["baseline", "cwcb", "cwcb_matched"]:
        pg19_checkpoint(arm)
    args = ["--results-dir", OUT / "pg19_300m", "--output", OUT / "15_pg19_bootstrap.json"]
    script("05_pg19_300m_and_insertion/bootstrap_pg19.py", *args)


def insertion():
    checkpoints = wt103_checkpoints(["gdn"], 10)
    for updates in [260, 1500]:
        args = ["--data-dir", wt103_data(), "--checkpoint-dir", checkpoints / "gdn", "--updates", updates]
        args += ["--output", OUT / f"16_insert_wt103_{updates}.json"]
        script("05_pg19_300m_and_insertion/insert_wt103.py", *args)
    for config in ["config1", "config2", "config3"]:
        args = ["--config", config, "--data-dir", pg19_data(), "--output-dir", OUT / "16_insert_pg19"]
        args += ["--baseline-checkpoint", pg19_checkpoint("baseline")]
        script("05_pg19_300m_and_insertion/insert_pg19.py", *args)


def copy_positions():
    for first_seed in [0, 10]:
        checkpoints = wt103_checkpoints(["gdn", "gdn_cwcb"], first_seed)
        args = ["--dataset", "wt103", "--data-bin", wt103_data() / "test.bin", "--sweep-81"]
        args += ["--base-checkpoint", checkpoints / "gdn", "--cwcb-checkpoint", checkpoints / "gdn_cwcb"]
        args += ["--output", OUT / f"17_copy_did_wt103_s{first_seed}.csv", "--seeds"]
        args += list(range(first_seed, first_seed + 10))
        script("06_copying_cost/eval_copy_did.py", *args)
    for arm in ["cwcb", "cwcb_matched"]:
        args = ["--dataset", "pg19", "--data-bin", pg19_data() / "test.bin", "--sweep-81"]
        args += ["--base-checkpoint", pg19_checkpoint("baseline"), "--cwcb-checkpoint", pg19_checkpoint(arm)]
        args += ["--cwcb-arm", arm, "--output", OUT / f"17_copy_did_pg19_{arm}.csv"]
        script("06_copying_cost/eval_copy_did.py", *args)


def loss_weighting():
    checkpoints = wt103_checkpoints(["gdn", "gdn_cwcb"], 10)
    args = [
        "--data-dir",
        wt103_data(),
        "--checkpoint-dir",
        checkpoints,
        "--output",
        OUT / "18_copy_weight.json",
    ]
    script("06_copying_cost/finetune_copy_weight.py", *args)


def consistent_variants():
    for variant in ["tied", "shift", "shift_unitary"]:
        args = ["--data-dir", wt103_data(), "--variant", variant]
        script("06_copying_cost/train_consistent_variants.py", *args, "--output", OUT / f"19_{variant}.json")


def pg19_analysis(name, output):
    for arm in ["baseline", "cwcb", "cwcb_matched"]:
        pg19_checkpoint(arm)
    args = [
        "--data-bin",
        pg19_data() / "test.bin",
        "--checkpoint-dir",
        OUT / "pg19_300m",
        "--output",
        OUT / output,
    ]
    script(f"06_copying_cost/{name}.py", *args)


def readout():
    pg19_analysis("analyze_300m_readout", "20_readout_300m.json")


def interventions():
    pg19_analysis("intervene_copy_heads", "22_interventions.json")


def channel_mean():
    pg19_analysis("intervene_channel_mean", "23_channel_mean.json")


def triadic():
    args = ["--data-dir", wt103_data(), "--output-dir", OUT / "24_triadic"]
    script("07_other_and_stats/train_triadic.py", *args)


def statistics():
    script("07_other_and_stats/run_stats.py", "--output", OUT / "25_stats.json")
    script("05_pg19_300m_and_insertion/bootstrap_pg19.py", "--output", OUT / "25_pg19_bootstrap.json")


EXPERIMENTS = {
    1: operator_checks,
    2: main_results,
    3: single_association,
    4: recall_per_position,
    5: write_rank,
    6: multihead,
    7: two_writes,
    8: key_gating,
    9: wider_ffn,
    10: fixed_coefficients,
    11: shared_basis,
    12: one_sided,
    13: factorial_mqar,
    14: higher_rank,
    15: pg19_300m,
    16: insertion,
    17: copy_positions,
    18: loss_weighting,
    19: consistent_variants,
    20: readout,
    21: readout,
    22: interventions,
    23: channel_mean,
    24: triadic,
    25: statistics,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=int, choices=sorted(EXPERIMENTS))
    EXPERIMENTS[parser.parse_args().experiment]()
