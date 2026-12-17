import argparse
import json
from pathlib import Path
import sys
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from common.stats import paired_bootstrap


def summarize_books(root, resamples=10000, seed=0):
    base_books = json.loads((root / "baseline" / "per_book.json").read_text(encoding="utf-8-sig"))
    base_res = json.loads((root / "baseline" / "result.json").read_text(encoding="utf-8-sig"))
    book_ids = sorted(base_books)
    tokens = np.array([base_books[k]["tokens"] for k in book_ids], dtype=np.float64)

    report = {"resamples": resamples, "seed": seed, "baseline_test": base_res["test"], "arms": {}}
    for arm in ("A", "B", "cwcb", "cwcb_matched"):
        arm_dir = root / arm
        if not (arm_dir / "per_book.json").is_file():
            continue
        arm_books = json.loads((arm_dir / "per_book.json").read_text(encoding="utf-8-sig"))
        arm_res = json.loads((arm_dir / "result.json").read_text(encoding="utf-8-sig"))
        diffs = np.array([arm_books[k]["nll"] - base_books[k]["nll"] for k in book_ids], dtype=np.float64)

        equal_book = paired_bootstrap(diffs, resamples=resamples, seed=seed, alternative="less")

        rng = np.random.default_rng(seed)
        idx = rng.integers(len(book_ids), size=(resamples, len(book_ids)))
        tok_boot = (diffs[idx] * tokens[idx]).sum(axis=1) / tokens[idx].sum(axis=1)
        tok_mean = float((diffs * tokens).sum() / tokens.sum())

        report["arms"][arm] = {
            "test": arm_res["test"],
            "equal_book": equal_book,
            "token_weighted": {
                "mean": tok_mean,
                "ci95": np.quantile(tok_boot, [0.025, 0.975]).tolist(),
            },
            "books_better": int(np.sum(diffs < 0)),
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PAPER_DIR / "results" / "05_pg19_300m_and_insertion" / "pg19_300m",
    )
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = summarize_books(args.results_dir, resamples=args.resamples, seed=args.seed)
    print(json.dumps(report, indent=2), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
