import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import urllib.request
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]


def fetch(url):
    with urllib.request.urlopen(url, timeout=90) as response:
        text = response.read().decode("utf-8")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    meta = json.loads((PAPER_DIR / "common" / "pg19_splits.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(meta["tokenizer"], revision=meta["tokenizer_revision"])
    eos = meta["eos_token_id"]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for split in ("validation", "test", "train"):
        info = meta["splits"][split]
        books = info["books"]
        path = args.output_dir / f"{split}.bin"
        urls = [f"{meta['book_root']}{split}/{book['id']}.txt" for book in books]
        count = 0
        with path.open("wb") as handle, ThreadPoolExecutor(max_workers=6) as pool:
            for book, text in zip(books, pool.map(fetch, urls)):
                ids = tokenizer.encode(text, add_special_tokens=False) + [eos]
                ids = ids[: book["end"] - book["start"]]
                assert count == book["start"], (split, book["id"])
                np.asarray(ids, dtype="<u2").tofile(handle)
                count += len(ids)
                assert count == book["end"], (split, book["id"])
        assert count == info["tokens"] and file_sha256(path) == info["sha256"], split
        print(f"{split}: {count:,} tokens, {len(books)} books", flush=True)


if __name__ == "__main__":
    main()
