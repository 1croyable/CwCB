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

from analyze_300m_readout import analyze_arm, select_copy_windows
from common.data import PackedTokenSplit, load_pg19_metadata
from common.pg19_model import load_pg19_checkpoint
from common.scans import adjoint_readout_weights
from common.stats import paired_bootstrap


def compute_terms(weights, values, pred_pos, src_pos):
    p_idx = torch.arange(len(pred_pos), device=weights.device)
    it = torch.as_tensor(src_pos, device=weights.device)
    rec = torch.einsum("phct,htc->phc", weights, values)
    vi = values[:, it].transpose(0, 1)
    a_src = weights[p_idx, :, :, it]
    a_bar = weights.mean(dim=2)
    a_bar_src = a_bar[p_idx, :, it]

    mean_term = torch.einsum("pht,htc->phc", a_bar, values) - a_bar_src[..., None] * vi
    dev_term = (rec - a_src * vi) - mean_term
    return dev_term, mean_term


@torch.no_grad()
def eval_window_intervention(model, win, condition, heads_by_layer, win_seed, device="cuda"):
    ids = torch.tensor(win["ids"][None], device=device)
    targets = torch.tensor(win["ids"][1:], device=device)
    ps = [p for p, _ in win["pairs"]]
    srcs = [i for _, i in win["pairs"]]
    pt = torch.as_tensor(ps, device=device)

    def hook(layer_idx, write, read, v, g, beta, out):
        selected = heads_by_layer.get(layer_idx)
        if not selected or condition == "none":
            return None
        weights = adjoint_readout_weights(write[0], read[0], g[0], beta[0], ps)
        dev_term, mean_term = compute_terms(weights, v[0], ps, srcs)

        if condition == "remove_dev":
            delta = dev_term
        elif condition == "remove_mean":
            delta = mean_term
        elif condition == "random_norm":
            gen = torch.Generator(device=device).manual_seed(10_000 * win_seed + layer_idx)
            noise = torch.randn(dev_term.shape, generator=gen, device=device, dtype=dev_term.dtype)
            scale = dev_term.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            delta = noise * scale
        else:
            raise ValueError(f"Unknown condition: {condition}")

        edited = out.clone()
        h_idx = torch.as_tensor(selected, device=device)
        edited[0, h_idx[:, None], pt[None, :]] -= delta[:, h_idx].transpose(0, 1)
        return edited

    logits = model(ids, hook=hook)[0, :-1].float()
    tok_loss = F.cross_entropy(logits, targets, reduction="none")
    return float(tok_loss[pt].mean().item())


def group_heads(head_pairs):
    grouped = {}
    for layer_idx, head_idx in head_pairs:
        grouped.setdefault(int(layer_idx), []).append(int(head_idx))
    return {k: sorted(v) for k, v in grouped.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-bin", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=["baseline", "cwcb", "cwcb_matched"])
    parser.add_argument("--windows", type=int, default=120)
    parser.add_argument("--output", type=Path, default=Path("outputs/intervene_copy_heads.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    split = PackedTokenSplit(args.data_bin)
    books = load_pg19_metadata()["splits"]["test"]["books"]
    windows = select_copy_windows(split, books, n_windows=args.windows)

    report = {"windows": len(windows), "arms": {}}
    for arm in args.arms:
        model = load_pg19_checkpoint(args.checkpoint_dir / arm / "best_model.pt", arm=arm, device=args.device)
        decomp = analyze_arm(model, windows, device=args.device)
        top5 = group_heads(decomp["top5_heads_all_past"])
        all_heads = {li: list(range(model.layers[0].attn.num_heads)) for li in range(len(model.layers))}

        base_nlls = np.array(
            [
                eval_window_intervention(model, w, "none", {}, idx, args.device)
                for idx, w in enumerate(windows)
            ]
        )
        arm_out = {
            "top5_heads": decomp["top5_heads_all_past"],
            "baseline_copy_nll": float(base_nlls.mean()),
            "effects": {},
        }

        plan = [("top5_remove_mean", "remove_mean", top5)]
        if arm != "baseline":
            plan = [
                ("top5_remove_dev", "remove_dev", top5),
                ("top5_random_norm", "random_norm", top5),
                ("top5_remove_mean", "remove_mean", top5),
                ("all_remove_dev", "remove_dev", all_heads),
            ]

        for label, cond, head_map in plan:
            edited = np.array(
                [
                    eval_window_intervention(model, w, cond, head_map, idx, args.device)
                    for idx, w in enumerate(windows)
                ]
            )
            arm_out["effects"][label] = paired_bootstrap(
                edited - base_nlls, resamples=2000, seed=0, alternative="less"
            )
            print(arm, label, f"{arm_out['effects'][label]['mean']:+.4f}", flush=True)

        report["arms"][arm] = arm_out

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
