import argparse
from pathlib import Path
import subprocess
import sys

PAPER = Path(__file__).resolve().parent
WT = Path("data/wt103")
PG = Path("data/pg19")
OUT = Path("outputs")


def script(path, *args):
    subprocess.run([sys.executable, str(PAPER / path), *map(str, args)], check=True)


def wt103_data():
    if not (WT / "train.bin").exists():
        script("data/prepare_wikitext103.py", "--output-dir", WT)
    return WT


def pg19_data():
    if not (PG / "train.bin").exists():
        script("data/prepare_pg19.py", "--output-dir", PG)
    return PG


def wt103_checkpoints(models, first_seed):
    folder = OUT / ("wt103" if first_seed == 0 else f"wt103_s{first_seed}")
    seeds = range(first_seed, first_seed + 10)
    for model in models:
        if not all((folder / "checkpoints" / model / f"seed_{s}.pt").exists() for s in seeds):
            script(
                "02_small_models_main/train_wikitext.py",
                *("--data-dir", wt103_data(), "--output-dir", folder),
                *("--models", model, "--seeds", *seeds),
            )
    return folder / "checkpoints"


def pg19_checkpoint(arm):
    path = OUT / "pg19_300m" / arm / "best_model.pt"
    if not path.exists():
        micro_batch = 4 if arm == "baseline" else 16
        script(
            "05_pg19_300m_and_insertion/train_pg19_300m.py",
            *("--data-dir", pg19_data(), "--arm", arm, "--micro-batch", micro_batch),
        )
    return path


def operator_checks():
    script("01_operator_and_checks/check_zero_init.py")
    script("01_operator_and_checks/benchmark_binding.py", "--output", OUT / "01_binding_benchmark.json")


def main_results():
    wt103_checkpoints(["gdn", "gdn_cwcb", "retnet", "retnet_ucwcb"], 0)
    script("02_small_models_main/train_patched_mqar.py", "--output-dir", OUT / "02_patched_mqar")


def single_association():
    script("02_small_models_main/train_zoology_mqar.py", "--output-dir", OUT / "03_zoology_mqar")
    script(
        "02_small_models_main/train_patched_mqar.py",
        *("--packs", 1, "--models", "gdn", "gdn_cwcb", "--seeds", 0, 1, 2),
        *("--output-dir", OUT / "03_patched_mqar_m1"),
    )


def recall_per_position():
    folder = OUT / "04_mqar_checkpoints"
    if not (folder / "checkpoints" / "gdn_cwcb" / "m4_s9.pt").exists():
        script(
            "03_write_rank_comparisons/train_multiwrite_kda.py",
            *("--task", "patched_mqar", "--arms", "gdn", "gdn_cwcb"),
            *("--output-dir", folder, "--save-checkpoints"),
        )
    script(
        "02_small_models_main/eval_mqar_slots.py",
        *("--checkpoint-dir", folder / "checkpoints", "--output", OUT / "04_mqar_slots.json"),
    )


def write_rank():
    checkpoints = wt103_checkpoints(["gdn_cwcb"], 0)
    for seed in range(10):
        script(
            "02_small_models_main/eval_write_rank.py",
            *("--mode", "wt103", "--data-bin", wt103_data() / "test.bin"),
            *("--checkpoint", checkpoints / "gdn_cwcb" / f"seed_{seed}.pt"),
            *("--output", OUT / "05_write_rank" / f"wt103_s{seed}.json"),
        )
    script(
        "02_small_models_main/eval_write_rank.py",
        *("--mode", "pg19", "--data-bin", pg19_data() / "test.bin", "--checkpoint", pg19_checkpoint("cwcb")),
        *("--output", OUT / "05_write_rank" / "pg19.json"),
    )


def multihead():
    script(
        "03_write_rank_comparisons/train_multihead.py",
        *("--data-dir", wt103_data(), "--output-dir", OUT / "06_multihead"),
    )


def two_writes():
    script(
        "03_write_rank_comparisons/train_multiwrite_kda.py",
        *("--data-dir", wt103_data(), "--output-dir", OUT / "07_two_writes"),
        *("--arms", "gdn", "gdn_cwcb", "dp2", "dp2_cwcb", "dp2_wide", "dp2_matched"),
    )


def key_gating():
    script(
        "03_write_rank_comparisons/train_multiwrite_kda.py",
        *("--data-dir", wt103_data(), "--output-dir", OUT / "08_key_gating"),
        *("--arms", "keygate", "keygate_cwcb", "keygate_wide"),
    )


def wider_ffn():
    wt103_checkpoints(["gdn", "gdn_cwcb", "gdn_ffn288", "gdn_cwcb_ffn288"], 0)


def fixed_coefficients():
    script(
        "04_gain_sources/train_fixed_coeffs.py",
        *("--data-dir", wt103_data(), "--output", OUT / "10_fixed_coeffs.json"),
    )


def shared_basis():
    script(
        "04_gain_sources/train_shared_basis.py",
        *("--task", "wikitext", "--data-dir", wt103_data(), "--output-dir", OUT / "11_shared_basis"),
    )


def one_sided():
    script(
        "04_gain_sources/train_one_sided.py",
        *("--data-dir", wt103_data(), "--output", OUT / "12_one_sided.json"),
    )


def factorial_mqar():
    script(
        "04_gain_sources/train_shared_basis.py",
        *("--task", "factorial_mqar", "--output-dir", OUT / "13_factorial_mqar"),
    )


def higher_rank():
    for mode in ("select", "confirm_retnet", "confirm_gdn"):
        script(
            "04_gain_sources/train_r32_confirm.py",
            *("--mode", mode, "--output-dir", OUT / "14_r32", "--save-checkpoints"),
        )


def pg19_300m():
    for arm in ("baseline", "cwcb", "cwcb_matched"):
        pg19_checkpoint(arm)
    script(
        "05_pg19_300m_and_insertion/bootstrap_pg19.py",
        *("--results-dir", OUT / "pg19_300m", "--output", OUT / "15_pg19_bootstrap.json"),
    )


def insertion():
    checkpoints = wt103_checkpoints(["gdn"], 10)
    for updates in (260, 1500):
        script(
            "05_pg19_300m_and_insertion/insert_wt103.py",
            *("--data-dir", wt103_data(), "--checkpoint-dir", checkpoints / "gdn"),
            *("--updates", updates, "--output", OUT / f"16_insert_wt103_{updates}.json"),
        )
    for config in ("config1", "config2", "config3"):
        script(
            "05_pg19_300m_and_insertion/insert_pg19.py",
            *("--config", config, "--data-dir", pg19_data()),
            *("--baseline-checkpoint", pg19_checkpoint("baseline"), "--output-dir", OUT / "16_insert_pg19"),
        )


def copy_positions():
    for first_seed in (0, 10):
        checkpoints = wt103_checkpoints(["gdn", "gdn_cwcb"], first_seed)
        script(
            "06_copying_cost/eval_copy_did.py",
            *("--dataset", "wt103", "--data-bin", wt103_data() / "test.bin", "--sweep-81"),
            *("--base-checkpoint", checkpoints / "gdn", "--cwcb-checkpoint", checkpoints / "gdn_cwcb"),
            *("--seeds", *range(first_seed, first_seed + 10)),
            *("--output", OUT / f"17_copy_did_wt103_s{first_seed}.csv"),
        )
    for arm in ("cwcb", "cwcb_matched"):
        script(
            "06_copying_cost/eval_copy_did.py",
            *("--dataset", "pg19", "--data-bin", pg19_data() / "test.bin", "--sweep-81"),
            *("--base-checkpoint", pg19_checkpoint("baseline"), "--cwcb-checkpoint", pg19_checkpoint(arm)),
            *("--cwcb-arm", arm, "--output", OUT / f"17_copy_did_pg19_{arm}.csv"),
        )


def loss_weighting():
    script(
        "06_copying_cost/finetune_copy_weight.py",
        *("--data-dir", wt103_data(), "--checkpoint-dir", wt103_checkpoints(["gdn", "gdn_cwcb"], 10)),
        *("--output", OUT / "18_copy_weight.json"),
    )


def consistent_variants():
    for variant in ("tied", "shift", "shift_unitary"):
        script(
            "06_copying_cost/train_consistent_variants.py",
            *("--data-dir", wt103_data(), "--variant", variant),
            *("--output", OUT / f"19_consistent_{variant}.json"),
        )


def pg19_analysis(name, output):
    for arm in ("baseline", "cwcb", "cwcb_matched"):
        pg19_checkpoint(arm)
    args = ("--data-bin", pg19_data() / "test.bin", "--checkpoint-dir", OUT / "pg19_300m")
    script(f"06_copying_cost/{name}.py", *args, "--output", OUT / output)


def readout():
    pg19_analysis("analyze_300m_readout", "20_readout_300m.json")


def interventions():
    pg19_analysis("intervene_copy_heads", "22_interventions.json")


def channel_mean():
    pg19_analysis("intervene_channel_mean", "23_channel_mean.json")


def triadic():
    script(
        "07_other_and_stats/train_triadic.py",
        *("--data-dir", wt103_data(), "--output-dir", OUT / "24_triadic"),
    )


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
