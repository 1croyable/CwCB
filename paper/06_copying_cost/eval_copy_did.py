import argparse
import csv
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from common.copy_rules import compute_did, copy_and_other_masks, top_frequent_tokens
from common.data import (
    PackedTokenSplit,
    load_pg19_metadata,
    non_overlapping_starts,
    pg19_book_windows,
    use_bf16,
)
from common.gdn import build_gdn_model
from common.pg19_model import load_pg19_checkpoint
from common.stats import exact_sign_flip, paired_bootstrap

NGRAMS = (2, 3, 4)
GAPS = (32, 64, 128)
TOP_KS = (100, 500, 1000)
MIN_POSITIONS = (64, 128, 192)


@torch.no_grad()
def per_token_nll_wt103(model, test_split, seq_len=256, batch_size=32, device="cuda"):
    model.eval()
    starts = non_overlapping_starts(test_split, seq_len)
    windows = []
    losses = []

    for offset in range(0, len(starts), batch_size):
        batch = test_split.batch(starts[offset : offset + batch_size], seq_len + 1)
        windows.append(batch.numpy())
        inp = batch[:, :-1].to(device)
        tgt = batch[:, 1:].to(device)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=use_bf16(device)):
            logits = model(inp)
        tok_loss = F.cross_entropy(logits.float().flatten(0, 1), tgt.flatten(), reduction="none")
        losses.append(tok_loss.view(inp.shape).cpu().numpy())

    return np.concatenate(windows, axis=0), np.concatenate(losses, axis=0)


@torch.no_grad()
def per_token_nll_pg19(model, test_split, books, seq_len=1024, device="cuda"):
    model.eval()
    windows = pg19_book_windows(books, seq_len=seq_len)
    win_tokens = []
    win_losses = []
    book_ids = []

    for start, size, book_id in windows:
        batch = test_split.batch([start], size + 1)
        inp = batch[:, :-1].to(device)
        tgt = batch[:, 1:].to(device)
        logits = model(inp).float()
        tok_loss = F.cross_entropy(logits[0], tgt[0], reduction="none").cpu().numpy()
        win_tokens.append(batch[0].numpy())
        win_losses.append(tok_loss)
        book_ids.append(book_id)

    return win_tokens, win_losses, book_ids


def evaluate_rule_on_wt103(windows, base_losses, cwcb_losses, excluded, ngram, gap, min_pos):
    copy_masks = []
    other_masks = []
    for win in windows:
        cm, om = copy_and_other_masks(win, excluded, ngram=ngram, min_gap=gap, min_pos=min_pos)
        copy_masks.append(cm)
        other_masks.append(om)
    copy_mask = np.stack(copy_masks, axis=0)
    other_mask = np.stack(other_masks, axis=0)

    dids = []
    copy_diffs = []
    other_diffs = []
    for base_l, cwcb_l in zip(base_losses, cwcb_losses):
        row = compute_did(
            cwcb_l[copy_mask].mean(),
            base_l[copy_mask].mean(),
            cwcb_l[other_mask].mean(),
            base_l[other_mask].mean(),
        )
        dids.append(row["did"])
        copy_diffs.append(row["copy_diff"])
        other_diffs.append(row["other_diff"])

    test = exact_sign_flip(dids, alternative="greater")
    boot = paired_bootstrap(dids, resamples=10000, seed=0, alternative="greater")
    return {
        "ngram": ngram,
        "gap": gap,
        "min_pos": min_pos,
        "copy_count": int(copy_mask.sum()),
        "copy_diff": float(np.mean(copy_diffs)),
        "other_diff": float(np.mean(other_diffs)),
        "did": test["mean"],
        "ci_low": boot["ci95"][0],
        "ci_high": boot["ci95"][1],
        "wins": test["wins"],
        "p_one_sided": test["p_sign_flip"],
    }


def evaluate_rule_on_pg19(win_tokens, base_losses, cwcb_losses, book_ids, excluded, ngram, gap, min_pos):
    per_book = {}
    total_copy = 0
    for win, bl, cl, bid in zip(win_tokens, base_losses, cwcb_losses, book_ids):
        cm, om = copy_and_other_masks(win, excluded, ngram=ngram, min_gap=gap, min_pos=min_pos)
        total_copy += int(cm.sum())
        acc = per_book.setdefault(bid, [0.0, 0.0, 0, 0.0, 0.0, 0])
        if cm.any():
            acc[0] += float(cl[cm].sum())
            acc[1] += float(bl[cm].sum())
            acc[2] += int(cm.sum())
        if om.any():
            acc[3] += float(cl[om].sum())
            acc[4] += float(bl[om].sum())
            acc[5] += int(om.sum())

    book_dids = []
    book_copy = []
    book_other = []
    for bid in sorted(per_book):
        c_sum, b_sum, c_cnt, co_sum, bo_sum, o_cnt = per_book[bid]
        if c_cnt == 0 or o_cnt == 0:
            continue
        row = compute_did(c_sum / c_cnt, b_sum / c_cnt, co_sum / o_cnt, bo_sum / o_cnt)
        book_dids.append(row["did"])
        book_copy.append(row["copy_diff"])
        book_other.append(row["other_diff"])

    boot = paired_bootstrap(book_dids, resamples=10000, seed=0, alternative="greater")
    return {
        "ngram": ngram,
        "gap": gap,
        "min_pos": min_pos,
        "copy_count": total_copy,
        "copy_diff": float(np.mean(book_copy)),
        "other_diff": float(np.mean(book_other)),
        "did": boot["mean"],
        "ci_low": boot["ci95"][0],
        "ci_high": boot["ci95"][1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("wt103", "pg19"), required=True)
    parser.add_argument("--data-bin", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--cwcb-checkpoint", type=Path, required=True)
    parser.add_argument("--cwcb-arm", choices=("cwcb", "cwcb_matched"), default="cwcb")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--sweep-81", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs/copy_did.csv"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    split = PackedTokenSplit(args.data_bin)
    rules = (
        list(itertools.product(NGRAMS, GAPS, TOP_KS, MIN_POSITIONS)) if args.sweep_81 else [(3, 64, 500, 128)]
    )
    top_cache = {k: top_frequent_tokens(split.tokens, top_k=k) for k in {r[2] for r in rules}}
    rows = []

    if args.dataset == "wt103":
        base_losses = []
        cwcb_losses = []
        windows = None
        for seed in args.seeds:
            base_m = build_gdn_model("gdn", seed=seed).to(args.device)
            base_m.load_state_dict(
                torch.load(
                    args.base_checkpoint / f"seed_{seed}.pt", map_location=args.device, weights_only=True
                )
            )
            cwcb_m = build_gdn_model("gdn_cwcb", seed=seed).to(args.device)
            cwcb_m.load_state_dict(
                torch.load(
                    args.cwcb_checkpoint / f"seed_{seed}.pt", map_location=args.device, weights_only=True
                )
            )
            windows, bl = per_token_nll_wt103(base_m, split, device=args.device)
            _, cl = per_token_nll_wt103(cwcb_m, split, device=args.device)
            base_losses.append(bl)
            cwcb_losses.append(cl)
        for ngram, gap, top_k, min_pos in rules:
            row = evaluate_rule_on_wt103(
                windows, base_losses, cwcb_losses, top_cache[top_k], ngram, gap, min_pos
            )
            row["top_k"] = top_k
            rows.append(row)
    else:
        books = load_pg19_metadata()["splits"]["test"]["books"]
        base_m = load_pg19_checkpoint(args.base_checkpoint, arm="baseline", device=args.device)
        cwcb_m = load_pg19_checkpoint(args.cwcb_checkpoint, arm=args.cwcb_arm, device=args.device)
        win_tokens, bl, book_ids = per_token_nll_pg19(base_m, split, books, device=args.device)
        _, cl, _ = per_token_nll_pg19(cwcb_m, split, books, device=args.device)
        for ngram, gap, top_k, min_pos in rules:
            row = evaluate_rule_on_pg19(win_tokens, bl, cl, book_ids, top_cache[top_k], ngram, gap, min_pos)
            row["top_k"] = top_k
            rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows[0], indent=2), flush=True)


if __name__ == "__main__":
    main()
