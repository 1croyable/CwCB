import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode(tokenizer, rows, path):
    count = 0
    with path.open("wb") as handle:
        for start in range(0, len(rows), 512):
            text = "".join(row + "\n" for row in rows[start : start + 512])
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            np.asarray(ids, dtype=np.uint16).tofile(handle)
            count += len(ids)
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/wt103"))
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    meta = json.loads((PAPER_DIR / "common" / "wt_schedule.json").read_text(encoding="utf-8"))
    raw = load_dataset(meta["dataset"], meta["config"])
    tokenizer = AutoTokenizer.from_pretrained(meta["tokenizer"], use_fast=True)
    tokenizer.model_max_length = 10**30
    args.output_dir.mkdir(parents=True, exist_ok=True)

    failed = False
    for split in ("test", "validation", "train"):
        path = args.output_dir / f"{split}.bin"
        count = encode(tokenizer, raw[split]["text"], path)
        expected = meta["splits"][split]
        same = count == expected["tokens"] and file_sha256(path) == expected["sha256"]
        status = "ok" if same else "MISMATCH"
        print(f"{split}: {count:,} tokens, expected {expected['tokens']:,}, {status}")
        failed = failed or not same
    if failed:
        raise SystemExit("WikiText-103 differs from the data used in the paper.")


if __name__ == "__main__":
    main()
