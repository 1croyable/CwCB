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

from cwcb import circular_bind, unitary_circular_bind
from common.data import (
    PackedTokenSplit,
    load_pg19_metadata,
    non_overlapping_starts,
    pg19_book_windows,
    use_bf16,
)
from common.gdn import build_gdn_model, split_heads
from common.pg19_model import load_pg19_checkpoint
from common.retnet import apply_rotary
from train_patched_mqar import PatchedMQARModel, sample_patched_mqar


def write_rank_metrics(delta_state):
    energy = torch.linalg.svdvals(delta_state.double()).square()
    total = energy.sum(dim=-1)
    probs = energy / total.clamp_min(1e-30)[..., None]
    numerical = total / energy[..., 0].clamp_min(1e-30)
    entropy = (-(probs * probs.clamp_min(1e-30).log()).sum(dim=-1)).exp()
    numerical = torch.where(total > 0, numerical, 0.0)
    entropy = torch.where(total > 0, entropy, 0.0)
    return numerical.mean().item(), entropy.mean().item()


@torch.no_grad()
def measure_gdn_layer_ranks(mixer, x, num_steps=None):
    heads = mixer.heads
    k = F.normalize(F.silu(split_heads(mixer.k_conv(mixer.k_proj(x)).float(), heads)), dim=-1, eps=1e-6)
    v = split_heads(F.silu(mixer.v_conv(mixer.v_proj(x))).float(), heads)
    beta = mixer.b_proj(x).float().sigmoid().transpose(1, 2)
    g = (-mixer.A_log.float().exp() * F.softplus(mixer.a_proj(x).float() + mixer.dt_bias.float())).transpose(
        1, 2
    )
    if mixer.uses_binding:
        kz = split_heads(mixer.kz_proj(x).float(), heads)
        with torch.autocast(x.device.type, enabled=False):
            write = circular_bind(k, kz, mixer._binding_basis(), normalize=True, backend="torch")
    else:
        write = k.unsqueeze(-2).expand(-1, -1, -1, mixer.head_v_dim, -1)

    write, v, beta, g = write.double(), v.double(), beta.double(), g.double()
    steps = x.shape[1] if num_steps is None else min(num_steps, x.shape[1])
    state = write.new_zeros(x.shape[0], heads, mixer.head_v_dim, mixer.head_k_dim)
    decay = g.exp()
    nrs = []
    ers = []
    for t in range(steps):
        state = state * decay[:, :, t, None, None]
        w_t = write[:, :, t]
        err = beta[:, :, t, None] * (v[:, :, t] - (state * w_t).sum(dim=-1))
        delta = err[..., None] * w_t
        state = state + delta
        nr, er = write_rank_metrics(delta)
        nrs.append(nr)
        ers.append(er)
    return float(np.mean(nrs)), float(np.mean(ers))


@torch.no_grad()
def measure_retnet_layer_ranks(mixer, x, num_steps=None):
    heads = mixer.heads
    k = apply_rotary(split_heads(mixer.k_proj(x).float(), heads))
    v = split_heads(mixer.v_proj(x).float(), heads)
    if mixer.uses_binding:
        kz, _ = mixer._coords(x)
        write = unitary_circular_bind(k, kz, mixer.code.float())
    else:
        write = k.unsqueeze(-2).expand(-1, -1, -1, mixer.head_v_dim, -1)

    steps = x.shape[1] if num_steps is None else min(num_steps, x.shape[1])
    nrs = []
    ers = []
    for t in range(steps):
        delta = v[:, :, t, :, None] * write[:, :, t]
        nr, er = write_rank_metrics(delta)
        nrs.append(nr)
        ers.append(er)
    return float(np.mean(nrs)), float(np.mean(ers))


@torch.no_grad()
def eval_wt103_rank(ckpt_path, variant, test_split, device="cuda"):
    model = build_gdn_model(variant).to(device).eval()
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    starts = non_overlapping_starts(test_split, 256)
    chosen = np.sort(np.random.default_rng(20261209).choice(starts, 32, replace=False))
    tokens = test_split.batch(chosen, 256).to(device)
    bf16 = use_bf16(device)
    nrs = []
    ers = []
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
        x = model.token_embedding(tokens)
        for block in model.blocks:
            nr, er = measure_gdn_layer_ranks(block.mixer, block.norm(x))
            nrs.append(nr)
            ers.append(er)
            x = block(x)
    return float(np.mean(nrs)), float(np.mean(ers))


@torch.no_grad()
def eval_mqar_r32_rank(ckpt_path, variant, device="cuda"):
    model = PatchedMQARModel(variant, heads=1, head_v_dim=64, packs=4, rank=32).to(device).eval()
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_x, _, _ = sample_patched_mqar(32, packs=4, seed=777_777)
    slot_ids = torch.from_numpy(test_x).to(device)
    x = model.patch_in(model.lm.token_embedding(slot_ids).flatten(-2))

    per_layer = []
    for block in model.lm.blocks:
        normed = block.norm(x)
        if variant.startswith("retnet"):
            nr, er = measure_retnet_layer_ranks(block.mixer, normed, num_steps=8)
        else:
            nr, er = measure_gdn_layer_ranks(block.mixer, normed, num_steps=8)
        per_layer.append({"numerical_rank": nr, "energy_entropy_rank": er})
        x = block(x)
    return per_layer


@torch.no_grad()
def eval_pg19_rank(ckpt_path, test_split, device="cuda"):
    model = load_pg19_checkpoint(ckpt_path, arm="cwcb", device=device)
    windows = pg19_book_windows(load_pg19_metadata()["splits"]["test"]["books"], 1024)
    eligible = [i for i, w in enumerate(windows) if w[1] >= 1024]
    chosen = sorted(int(i) for i in np.random.default_rng(20261210).choice(eligible, 16, replace=False))
    bf16 = use_bf16(device)
    nrs = []
    ers = []

    def capture_rank(layer_idx, write, read, v, g, beta, out):
        state = write.new_zeros(1, write.shape[1], write.shape[3], write.shape[4]).double()
        decay = g.double().exp()
        for t in range(write.shape[2]):
            state = state * decay[:, :, t, None, None]
            w_t = write[:, :, t].double()
            err = beta[:, :, t, None].double() * (v[:, :, t].double() - (state * w_t).sum(dim=-1))
            delta = err[..., None] * w_t
            state = state + delta
            nr, er = write_rank_metrics(delta)
            nrs.append(nr)
            ers.append(er)

    for index in chosen:
        ids = test_split.batch([windows[index][0]], 1024).to(device)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
            model(ids, hook=capture_rank)
    return float(np.mean(nrs)), float(np.mean(ers))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("wt103", "mqar_r32", "pg19"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--variant", default="gdn_cwcb")
    parser.add_argument("--data-bin", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/write_rank.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.mode == "wt103":
        nr, er = eval_wt103_rank(
            args.checkpoint, args.variant, PackedTokenSplit(args.data_bin), device=args.device
        )
        out = {"numerical_rank": nr, "energy_entropy_rank": er}
    elif args.mode == "mqar_r32":
        out = {"layers": eval_mqar_r32_rank(args.checkpoint, args.variant, device=args.device)}
    else:
        nr, er = eval_pg19_rank(args.checkpoint, PackedTokenSplit(args.data_bin), device=args.device)
        out = {"numerical_rank": nr, "energy_entropy_rank": er}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
