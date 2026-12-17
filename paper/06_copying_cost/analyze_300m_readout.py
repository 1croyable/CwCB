import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

PAPER_DIR = Path(__file__).resolve().parents[1]
for path in (str(PAPER_DIR.parent), str(PAPER_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from common.copy_rules import copy_position_pairs, top_frequent_tokens
from common.data import PackedTokenSplit, load_pg19_metadata, pg19_book_windows
from common.pg19_model import load_pg19_checkpoint
from common.scans import adjoint_readout_weights


def select_copy_windows(test_split, books, n_windows=120, max_pairs=16, seed=0):
    excluded = top_frequent_tokens(test_split.tokens, top_k=500)
    raw_windows = pg19_book_windows(books, seq_len=1024)
    eligible = []

    for idx, (start, size, book_id) in enumerate(raw_windows):
        if size < 1024:
            continue
        ids = np.asarray(test_split.tokens[start : start + size], dtype=np.int64)
        pairs = copy_position_pairs(ids, excluded, ngram=3, min_gap=64, min_pos=128)
        if len(pairs) >= 8:
            eligible.append((idx, book_id, ids, pairs))

    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(eligible), size=min(n_windows, len(eligible)), replace=False).tolist())
    selected = []
    for c_idx in chosen:
        win_idx, book_id, ids, pairs = eligible[c_idx]
        if len(pairs) > max_pairs:
            keep = sorted(rng.choice(len(pairs), size=max_pairs, replace=False).tolist())
            pairs = [pairs[j] for j in keep]
        max_p = max(p for p, _ in pairs)
        rand_pos = np.sort(rng.choice(np.arange(max_p + 1), size=min(64, max_p + 1), replace=False))
        selected.append(
            {"window": win_idx, "book": book_id, "ids": ids, "pairs": pairs, "rand_pos": rand_pos}
        )
    return selected


def decompose_layer(weights, values, out, pred_pos, src_pos, rand_pos):
    device = weights.device
    p_idx = torch.arange(len(pred_pos), device=device)
    pt = torch.as_tensor(pred_pos, device=device)
    it = torch.as_tensor(src_pos, device=device)
    rt = torch.as_tensor(rand_pos, device=device)

    rec = torch.einsum("phct,htc->phc", weights, values)
    op = out[:, pt].transpose(0, 1)
    recon_err = float((rec - op).norm() / op.norm().clamp_min(1e-30))

    vi = values[:, it].transpose(0, 1)
    a_src = weights[p_idx, :, :, it]
    a_bar = weights.mean(dim=2)
    a_bar_src = a_bar[p_idx, :, it]

    src_term = a_src * vi
    mean_term = torch.einsum("pht,htc->phc", a_bar, values) - a_bar_src[..., None] * vi
    dev_term = (rec - src_term) - mean_term
    rest_term = mean_term + dev_term

    mag = a_bar.abs()
    valid_all = torch.arange(weights.shape[-1], device=device)[None, None, :] <= pt[:, None, None]
    rank_all = ((mag > a_bar_src.abs()[..., None]) & valid_all).sum(dim=-1)
    top1_all = (rank_all == 0).float()

    rand_valid = (rt[None, :] <= pt[:, None]) & ((rt[None, :] - it[:, None]).abs() > 2)
    rand_mag = mag[:, :, rt].masked_fill(~rand_valid[:, None, :], -1.0)
    top1_rand = (a_bar_src.abs() > rand_mag.max(dim=-1).values).float()

    cv = a_src.std(dim=-1, unbiased=False) / a_src.abs().mean(dim=-1).clamp_min(1e-12)
    cos_actual = F.cosine_similarity(rec, vi, dim=-1)
    cos_flat_src = F.cosine_similarity(rec - src_term + a_bar_src[..., None] * vi, vi, dim=-1)

    rest_energy = rest_term.square().sum(dim=-1).clamp_min(1e-30)
    dev_share = dev_term.square().sum(dim=-1) / rest_energy
    sir = src_term.square().sum(dim=-1) / rest_energy

    return {
        "top1_all": top1_all.cpu().numpy(),
        "top1_rand": top1_rand.cpu().numpy(),
        "cv": cv.cpu().numpy(),
        "cos_delta": (cos_flat_src - cos_actual).cpu().numpy(),
        "dev_share": dev_share.cpu().numpy(),
        "sir": sir.cpu().numpy(),
        "recon_err": recon_err,
    }


@torch.no_grad()
def analyze_arm(model, windows, device="cuda"):
    n_layers = len(model.layers)
    n_heads = model.layers[0].attn.num_heads
    buckets = {k: [] for k in ("top1_all", "top1_rand", "cv", "cos_delta", "dev_share", "sir")}
    max_recon_err = 0.0

    for win in windows:
        ids = torch.tensor(win["ids"][None], device=device)
        ps = [p for p, _ in win["pairs"]]
        srcs = [i for _, i in win["pairs"]]
        layer_out = {k: np.zeros((len(ps), n_layers, n_heads), dtype=np.float32) for k in buckets}

        def capture(layer_idx, write, read, v, g, beta, out):
            nonlocal max_recon_err
            weights = adjoint_readout_weights(write[0], read[0], g[0], beta[0], ps)
            metrics = decompose_layer(weights, v[0], out[0], ps, srcs, win["rand_pos"])
            max_recon_err = max(max_recon_err, metrics["recon_err"])
            for key in buckets:
                layer_out[key][:, layer_idx] = metrics[key]

        model(ids, hook=capture)
        for key in buckets:
            buckets[key].append(layer_out[key])

    merged = {k: np.concatenate(v, axis=0) for k, v in buckets.items()}
    flat_all = np.argsort(-merged["top1_all"].mean(axis=0).ravel())[:5]
    flat_rand = np.argsort(-merged["top1_rand"].mean(axis=0).ravel())[:5]

    def pick(name, flat):
        return merged[name].reshape(len(merged[name]), -1)[:, flat]

    return {
        "top5_heads_all_past": [list(divmod(int(f), n_heads)) for f in flat_all],
        "top5_heads_random_past": [list(divmod(int(f), n_heads)) for f in flat_rand],
        "best_head_top1_rand": float(merged["top1_rand"].mean(axis=0).max()),
        "top5_mean_top1_rand": float(pick("top1_rand", flat_rand).mean()),
        "top5_median_cv": float(np.median(pick("cv", flat_rand))),
        "top5_mean_cos_delta": float(pick("cos_delta", flat_rand).mean()),
        "top5_median_deviation_energy_share": float(np.median(pick("dev_share", flat_all))),
        "top5_median_sir": float(np.median(pick("sir", flat_all))),
        "max_reconstruction_error": max_recon_err,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-bin", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=["baseline", "cwcb", "cwcb_matched"])
    parser.add_argument("--windows", type=int, default=120)
    parser.add_argument("--output", type=Path, default=Path("outputs/readout_decomposition.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    split = PackedTokenSplit(args.data_bin)
    books = load_pg19_metadata()["splits"]["test"]["books"]
    windows = select_copy_windows(split, books, n_windows=args.windows)

    report = {"windows": len(windows), "copy_positions": sum(len(w["pairs"]) for w in windows), "arms": {}}
    for arm in args.arms:
        ckpt = args.checkpoint_dir / arm / "best_model.pt"
        model = load_pg19_checkpoint(ckpt, arm=arm, device=args.device)
        report["arms"][arm] = analyze_arm(model, windows, device=args.device)
        print(arm, json.dumps(report["arms"][arm]), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
