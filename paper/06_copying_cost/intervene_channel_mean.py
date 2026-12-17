import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

PAPER_DIR = Path(__file__).resolve().parents[1]
for path in (str(PAPER_DIR.parent), str(PAPER_DIR), str(Path(__file__).resolve().parent)):
    if path not in sys.path:
        sys.path.insert(0, path)

from analyze_300m_readout import analyze_arm
from common.copy_rules import copy_and_other_masks, copy_position_pairs, top_frequent_tokens
from common.data import PackedTokenSplit, load_pg19_metadata, pg19_book_windows
from common.pg19_model import load_pg19_checkpoint
from common.scans import channel_mean_readout
from intervene_copy_heads import group_heads


def split_disjoint_windows(test_split, books):
    excluded = top_frequent_tokens(test_split.tokens, top_k=500)
    raw = pg19_book_windows(books, seq_len=1024)
    eligible = []
    all_windows = []

    for idx, (start, size, book_id) in enumerate(raw):
        ids = np.asarray(test_split.tokens[start : start + size], dtype=np.int64)
        pairs = copy_position_pairs(ids, excluded, ngram=3, min_gap=64, min_pos=128)
        all_windows.append({"window": idx, "book": book_id, "ids": ids, "pairs": pairs})
        if size >= 1024 and len(pairs) >= 8:
            eligible.append(idx)

    rng0 = np.random.default_rng(0)
    old_idx = set(eligible[i] for i in rng0.choice(len(eligible), size=120, replace=False))
    rem_eligible = sorted(set(eligible) - old_idx)

    rng1 = np.random.default_rng(1)
    sel_ids = sorted(int(i) for i in rng1.choice(rem_eligible, size=120, replace=False))
    selection = []
    for wid in sel_ids:
        win = dict(all_windows[wid])
        pairs = win["pairs"]
        if len(pairs) > 16:
            keep = sorted(rng1.choice(len(pairs), size=16, replace=False).tolist())
            pairs = [pairs[j] for j in keep]
        max_p = max(p for p, _ in pairs)
        win["pairs"] = pairs
        win["rand_pos"] = np.sort(rng1.choice(np.arange(max_p + 1), size=min(64, max_p + 1), replace=False))
        selection.append(win)

    rem_all = sorted(set(range(len(all_windows))) - old_idx - set(sel_ids))
    eval_ids = sorted(int(i) for i in np.random.default_rng(2).choice(rem_all, size=300, replace=False))
    evaluation = [all_windows[wid] for wid in eval_ids]
    return selection, evaluation, excluded


@torch.no_grad()
def eval_channel_mean_window(model, win, heads_by_layer, excluded, device="cuda"):
    ids = torch.tensor(win["ids"][None], device=device)
    targets = torch.tensor(win["ids"][1:], device=device)

    def hook(layer_idx, write, read, v, g, beta, out):
        selected = heads_by_layer.get(layer_idx)
        if not selected:
            return None
        edited = out.clone()
        h_idx = torch.as_tensor(selected, device=device)
        avg = channel_mean_readout(write[0, h_idx], read[0, h_idx], v[0, h_idx], g[0, h_idx], beta[0, h_idx])
        edited[0, h_idx] = avg
        return edited

    logits = model(ids, hook=hook)[0, :-1].float()
    losses = F.cross_entropy(logits, targets, reduction="none").cpu().numpy()
    copy_mask, other_mask = copy_and_other_masks(win["ids"], excluded, ngram=3, min_gap=64, min_pos=128)
    return {
        "copy_sum": float(losses[copy_mask].sum()),
        "copy_cnt": int(copy_mask.sum()),
        "other_sum": float(losses[other_mask].sum()),
        "other_cnt": int(other_mask.sum()),
        "total_sum": float(losses.sum()),
        "total_cnt": int(len(losses)),
    }


def token_weighted_bootstrap(num_diffs, counts, resamples=10000, seed=0):
    num_diffs = np.asarray(num_diffs, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(counts), size=(resamples, len(counts)))
    boot = num_diffs[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return {
        "mean": float(num_diffs.sum() / counts.sum()),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def sample_random_head_sets(num_layers, num_heads, exclude_pairs, seeds=(3, 4, 5)):
    pool = [(l, h) for l in range(num_layers) for h in range(num_heads) if (l, h) not in exclude_pairs]
    sets = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        chosen = [pool[i] for i in rng.choice(len(pool), size=5, replace=False)]
        sets[f"rand5_s{seed}"] = group_heads(chosen)
    return sets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-bin", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=["cwcb", "cwcb_matched"])
    parser.add_argument("--output", type=Path, default=Path("outputs/channel_mean_300w.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    split = PackedTokenSplit(args.data_bin)
    books = load_pg19_metadata()["splits"]["test"]["books"]
    selection, evaluation, excluded = split_disjoint_windows(split, books)

    report = {"selection_windows": len(selection), "evaluation_windows": len(evaluation), "arms": {}}
    for arm in args.arms:
        model = load_pg19_checkpoint(args.checkpoint_dir / arm / "best_model.pt", arm=arm, device=args.device)
        selected = analyze_arm(model, selection, device=args.device)["top5_heads_random_past"]
        top5 = group_heads(selected)
        n_layers = len(model.layers)
        n_heads = model.layers[0].attn.num_heads
        all_heads = {li: list(range(n_heads)) for li in range(n_layers)}
        rand_sets = sample_random_head_sets(n_layers, n_heads, {tuple(p) for p in selected})

        conditions = {"none": {}, "copy_top5": top5, **rand_sets, "all_heads": all_heads}
        raw_out = {
            name: [eval_channel_mean_window(model, w, hm, excluded, args.device) for w in evaluation]
            for name, hm in conditions.items()
        }

        effects = {}
        base_rows = raw_out["none"]
        for name, rows in raw_out.items():
            if name == "none":
                continue
            effects[name] = {}
            for kind in ("copy", "other", "total"):
                diffs = [r[f"{kind}_sum"] - b[f"{kind}_sum"] for r, b in zip(rows, base_rows)]
                cnts = [r[f"{kind}_cnt"] for r in rows]
                effects[name][kind] = token_weighted_bootstrap(diffs, cnts)
            print(
                arm,
                name,
                f"copy={effects[name]['copy']['mean']:+.4f}",
                f"other={effects[name]['other']['mean']:+.4f}",
                flush=True,
            )

        report["arms"][arm] = {"copy_heads": selected, "effects": effects}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
