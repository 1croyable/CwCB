"""Reproduce the paper with its fixed training and evaluation settings."""

import argparse
from functools import cache
from hashlib import sha256
import os
import shutil
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


PAPER = Path(__file__).resolve().parent
WORK = PAPER.parents[1] / "_runs"
WIKITEXT = WORK / "data" / "wikitext103"
WIKITEXT_METADATA = WORK / "wikitext" / "data" / "wt103.json"


@cache
def sources():
    bundle = PAPER / "protocols.zip"
    digest = sha256(bundle.read_bytes()).hexdigest()[:24]
    parent = WORK / "protocols"
    target = parent / digest
    if target.is_dir():
        return target

    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as temporary:
        staging = Path(temporary) / "source"
        with ZipFile(bundle) as archive:
            archive.extractall(staging)
        try:
            staging.rename(target)
        except OSError:
            if not target.is_dir():
                raise
    return target


def run(script, *args):
    entry = sources() / script
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("TRITON_CACHE_DIR", str(WORK / "cache" / "triton"))
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(WORK / "cache" / "inductor"))
    print(f"Running {script}", flush=True)
    subprocess.run(
        [sys.executable, "-u", str(entry), *map(str, args)],
        cwd=entry.parent,
        env=env,
        check=True,
    )


def wikitext():
    run(
        "wikitext/run_article.py",
        "--suite",
        "lm_main,lm_identity,lm_auxiliary",
        "--data-root",
        WIKITEXT,
        "--output-dir",
        WORK / "wikitext",
        "--no-keep-going",
    )


def context64():
    context = WORK / "context64"
    run("context64/wikitext103_convergence.py", "--data-root", WIKITEXT, "--output-dir", context)
    run(
        "context64_delta/wikitext103_delta_baseline.py",
        "--data-root",
        WIKITEXT,
        "--output-dir",
        WORK / "context64-delta",
        "--reference-zip",
        context / "results_to_share.zip",
    )


def small_generation():
    timing = WORK / "small-generation"
    metadata = timing / "data" / "metadata.json"
    run("timing/prepare_tokens.py", "--output", metadata)
    run("timing/prepare_fixed_weights.py", "--metadata", metadata, "--output", timing)
    for repeat in range(3):
        run(
            "timing/bench_first_token.py",
            "--metadata",
            metadata,
            "--output",
            timing,
            "--repeat",
            repeat,
        )


def recall():
    output = WORK / "associative"
    run(
        "wikitext/run_article.py",
        "--suite",
        "associative",
        "--output-dir",
        output,
        "--no-keep-going",
    )
    run(
        "wikitext-inspection.py",
        "--run",
        "--jobs-root",
        output / "jobs",
        "--seeds",
        0,
        "--examples",
        64,
        "--output",
        WORK / "training-shape",
    )


@cache
def prepare_wikitext_metadata():
    run(
        "wikitext/prepare_data.py",
        "--data-root",
        WIKITEXT,
        "--output",
        WIKITEXT_METADATA,
    )


def binding():
    prepare_wikitext_metadata()
    run(
        "binding/run_framework.py",
        "--run",
        "--data-meta",
        WIKITEXT_METADATA,
        "--output",
        WORK / "binding",
    )


def injection():
    prepare_wikitext_metadata()
    run(
        "injection/run_injection.py",
        "--workers",
        1,
        "--data-meta",
        WIKITEXT_METADATA,
        "--output",
        WORK / "injection",
    )


def two_key():
    run(
        "two_key/run_night.py",
        "--suites",
        "joint",
        "--models",
        "binding_joint,binding_rotation_delta",
        "--output-dir",
        WORK / "two-key-recall",
    )
    run(
        "two_key/run_night.py",
        "--suites",
        "lm",
        "--models",
        "binding_delta,binding_joint,binding_rotation_delta",
        "--data-root",
        WIKITEXT,
        "--full-eval",
        "--output-dir",
        WORK / "two-key-wikitext",
    )


def pg19():
    data = WORK / "data" / "pg19"
    results = WORK / "pg19"
    evaluation = WORK / "pg19-evaluation"
    data.mkdir(parents=True, exist_ok=True)
    if not (data / "source.json").is_file():
        shutil.copyfile(sources() / "pg19" / "pg19-source.json", data / "source.json")
    run("pg19/reference/scale_data.py", "--data-dir", data)
    # The pair trainer defaults to RayBind and Transformer at the paper budget.
    run(
        "pg19/app/train_300m_cuda.py",
        "--mode",
        "train",
        "--data",
        data / "metadata.json",
        "--output",
        results,
    )

    # Mamba-2 used microbatch 1 through update 25,952 and 4 afterwards.
    mamba = ("train", "--data-dir", data, "--output", results)
    run("mamba2/run_mamba.py", *mamba, "--micro-batch", 1, "--stop-after-updates", 25_952)
    run("mamba2/run_mamba.py", *mamba, "--micro-batch", 4)
    run(
        "gated_delta/run_delta.py",
        "train",
        "--data-dir",
        data,
        "--output",
        results,
        "--micro-batch",
        4,
    )

    raw = evaluation / "extrapolation.json"
    interpolated = evaluation / "interpolation.json"
    pair = ("--checkpoints", results, "--data-dir", data)
    run("pg19/pg19_3060_eval.py", "extrapolation", *pair, "--output", raw)
    run(
        "pg19/pg19_3060_eval.py",
        "interpolation",
        *pair,
        "--reference",
        raw,
        "--output",
        interpolated,
    )
    run(
        "pg19/pg19_recurrent_extrapolation.py",
        "--data-dir",
        data,
        "--reference",
        raw,
        "--interpolated",
        interpolated,
        "--mamba-archive",
        results,
        "--delta-archive",
        results,
        "--output",
        evaluation / "recurrent.json",
        "--cache-dir",
        evaluation / "cache",
    )
    run(
        "pg19/pg19_3060_eval.py",
        "generation",
        *pair,
        "--prompts",
        5,
        "--repeats",
        3,
        "--lengths",
        1024,
        2048,
        4096,
        8192,
        16384,
        24576,
        32768,
        "--response-lengths",
        16,
        32,
        64,
        128,
        256,
        "--output",
        evaluation / "generation.json",
    )


EXPERIMENTS = {
    "wikitext": wikitext,
    "context64": context64,
    "small-generation": small_generation,
    "recall": recall,
    "binding": binding,
    "injection": injection,
    "two-key": two_key,
    "pg19": pg19,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        choices=tuple(EXPERIMENTS),
        help="Run one experiment. By default, run all experiments.",
    )
    args = parser.parse_args(argv)
    names = (args.experiment,) if args.experiment else EXPERIMENTS
    for name in names:
        print(f"Experiment: {name}", flush=True)
        EXPERIMENTS[name]()


if __name__ == "__main__":
    main()
