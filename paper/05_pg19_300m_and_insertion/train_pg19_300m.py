import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from common.data import (
    BookWindowSampler,
    PackedTokenSplit,
    cosine_lr_scale,
    evenly_spaced,
    load_pg19_metadata,
    param_groups,
    pg19_book_windows,
    use_bf16,
)
from common.pg19_model import build_pg19_model


@torch.no_grad()
def evaluate_pg19_books(model, split, books, seq_len=1024, limit=None, device="cuda"):
    model.eval()
    windows = evenly_spaced(pg19_book_windows(books, seq_len), limit)
    bf16 = use_bf16(device)
    per_book = {}
    total_loss = 0.0
    total_tokens = 0
    for start, size, book_id in windows:
        batch = split.batch([start], size + 1).to(device)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(batch[:, :-1])
        loss = float(F.cross_entropy(logits.float()[0], batch[0, 1:], reduction="sum"))
        total_loss += loss
        total_tokens += size
        acc = per_book.setdefault(book_id, [0.0, 0])
        acc[0] += loss
        acc[1] += size
    nll = total_loss / total_tokens
    book_table = {bid: {"nll": v[0] / v[1], "tokens": v[1]} for bid, v in per_book.items()}
    return {"nll": nll, "ppl": math.exp(nll), "tokens": total_tokens, "windows": len(windows)}, book_table


def train_pg19(model, train_split, args):
    meta = load_pg19_metadata()
    cfg = meta["training_config"]
    seq_len = cfg["sequence_length"]
    sequences = cfg["tokens_per_update"] // seq_len
    updates = args.updates or cfg["updates"]
    val_split = PackedTokenSplit(args.data_dir / "validation.bin")
    val_books = meta["splits"]["validation"]["books"]

    model = model.to(args.device)
    groups = param_groups(model, cfg["weight_decay"])
    optimizer = torch.optim.AdamW(groups, lr=cfg["learning_rate"], betas=tuple(cfg["betas"]))
    sampler = BookWindowSampler(meta["splits"]["train"]["books"], seq_len, args.seed + 40000)
    order = sha256()
    bf16 = use_bf16(args.device)
    best = float("inf")
    curve = []
    folder = args.output_dir / args.arm
    folder.mkdir(parents=True, exist_ok=True)

    for step in range(1, updates + 1):
        model.train()
        lr = cfg["learning_rate"] * cosine_lr_scale(step, updates, cfg["warmup_updates"], cfg["min_lr_ratio"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        starts = sampler.batch(step, sequences)
        order.update(np.asarray(starts, dtype="<i8").tobytes())
        batch = train_split.batch(starts, seq_len + 1)
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, sequences, args.micro_batch):
            part = batch[offset : offset + args.micro_batch].to(args.device)
            with torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16, enabled=bf16):
                logits = model(part[:, :-1])
            loss = F.cross_entropy(logits.float().flatten(0, 1), part[:, 1:].flatten())
            (loss * part.shape[0] / sequences).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()

        if step % 1000 == 0 or step == updates:
            scores, _ = evaluate_pg19_books(
                model, val_split, val_books, seq_len, limit=128, device=args.device
            )
            curve.append({"update": step, "val128_nll": scores["nll"]})
            print(f"update={step} val128_nll={scores['nll']:.4f}", flush=True)
            if scores["nll"] < best:
                best = scores["nll"]
                torch.save({"model": model.state_dict(), "update": step}, folder / "best_model.pt")

    if updates == cfg["updates"] and args.seed == cfg["seed"]:
        assert order.hexdigest() == cfg["training_order_sha256"]
    return curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("baseline", "cwcb", "cwcb_matched"), default="cwcb")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pg19_300m"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=0)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = build_pg19_model(arm=args.arm, seed=args.seed)
    curve = train_pg19(model, PackedTokenSplit(args.data_dir / "train.bin"), args)

    folder = args.output_dir / args.arm
    best = torch.load(folder / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model"])
    test_books = load_pg19_metadata()["splits"]["test"]["books"]
    test_split = PackedTokenSplit(args.data_dir / "test.bin")
    scores, per_book = evaluate_pg19_books(model, test_split, test_books, device=args.device)
    result = {"arm": args.arm, "best_update": best["update"], "test": scores}
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (folder / "per_book.json").write_text(json.dumps(per_book, indent=2) + "\n", encoding="utf-8")
    (folder / "curve.json").write_text(json.dumps(curve, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
