import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PAPER_DIR = Path(__file__).resolve().parents[1]
for path in (str(PAPER_DIR.parent), str(PAPER_DIR), str(Path(__file__).resolve().parent)):
    if path not in sys.path:
        sys.path.insert(0, path)

from cwcb import circular_bind, unitary_circular_bind
from common.copy_rules import copy_position_pairs, top_frequent_tokens
from common.data import PackedTokenSplit, non_overlapping_starts, train_wikitext_lm, use_bf16
from common.gdn import GatedDeltaNet, LanguageModel, build_gdn_model, split_heads
from common.scans import per_channel_gated_delta
from common.stats import exact_sign_flip
from finetune_copy_weight import eval_copy_and_other


class KeyTiedCwCB(GatedDeltaNet):

    def __init__(self, d_model, heads, *, head_k_dim=64, rank=8):
        super().__init__(d_model, heads, variant="gdn_cwcb", head_k_dim=head_k_dim, rank=rank)
        del self.qz_proj
        del self.kz_proj
        self.tie = nn.Parameter(torch.randn(heads, rank, head_k_dim))

    def reset_binding_projections(self):
        with torch.no_grad():
            self.tie.normal_()

    def forward(self, x):
        heads = self.heads
        q = self.q_conv(self.q_proj(x))
        k = self.k_conv(self.k_proj(x))
        v = F.silu(self.v_conv(self.v_proj(x)))
        gate = self.g_proj(x)

        with torch.autocast(x.device.type, enabled=False):
            beta = self.b_proj(x).float().sigmoid().transpose(1, 2)
            g = (
                -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
            ).transpose(1, 2)
            q = F.normalize(F.silu(split_heads(q.float(), heads)), dim=-1, eps=1e-6)
            k = F.normalize(F.silu(split_heads(k.float(), heads)), dim=-1, eps=1e-6)
            v = split_heads(v.float(), heads)

            tie = self.tie.float()
            kz = torch.einsum("bhtk,hrk->bhtr", k, tie)
            qz = torch.einsum("bhtk,hrk->bhtr", q, tie)
            code = self.code.float()
            write = circular_bind(k, kz, code, normalize=True, backend="torch")
            read = circular_bind(q, qz, code, normalize=True, backend="torch") * (self.head_k_dim**-0.5)
            out = per_channel_gated_delta(write, read, v, g, beta, mode=self.scan_mode)
            out = self.o_norm(out, split_heads(gate.float(), heads))

        return self.o_proj(out.transpose(1, 2).flatten(-2).to(x.dtype))


class ShiftedConsistentCwCB(GatedDeltaNet):

    def __init__(self, d_model, heads, *, head_k_dim=64, rank=8, unitary=False):
        super().__init__(d_model, heads, variant="gdn_cwcb", head_k_dim=head_k_dim, rank=rank)
        del self.kz_proj
        self.unitary = unitary
        if unitary:
            del self.code
            self.phase = nn.Parameter(torch.randn(heads, self.head_v_dim, rank, head_k_dim // 2 - 1) * 0.02)

    def reset_binding_projections(self):
        with torch.no_grad():
            self.qz_proj.weight.normal_(std=self.qz_proj.in_features**-0.5)

    def codes(self, x):
        z = split_heads(self.qz_proj(x).float(), self.heads)
        return z, F.pad(z[:, :, :-1], (0, 0, 1, 0))

    def forward(self, x):
        heads = self.heads
        q = self.q_conv(self.q_proj(x))
        k = self.k_conv(self.k_proj(x))
        v = F.silu(self.v_conv(self.v_proj(x)))
        gate = self.g_proj(x)

        with torch.autocast(x.device.type, enabled=False):
            beta = self.b_proj(x).float().sigmoid().transpose(1, 2)
            g = (
                -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
            ).transpose(1, 2)
            q = F.normalize(F.silu(split_heads(q.float(), heads)), dim=-1, eps=1e-6)
            k = F.normalize(F.silu(split_heads(k.float(), heads)), dim=-1, eps=1e-6)
            v = split_heads(v.float(), heads)

            qz, kz = self.codes(x)
            scale = self.head_k_dim**-0.5

            if self.unitary:
                write = unitary_circular_bind(k, kz, self.phase.float())
                read = unitary_circular_bind(q, qz, self.phase.float()) * scale
            else:
                write = circular_bind(k, kz, self.code.float(), normalize=True, backend="torch")
                read = circular_bind(q, qz, self.code.float(), normalize=True, backend="torch") * scale

            out = per_channel_gated_delta(write, read, v, g, beta, mode=self.scan_mode)
            out = self.o_norm(out, split_heads(gate.float(), heads))

        return self.o_proj(out.transpose(1, 2).flatten(-2).to(x.dtype))


def build_consistent_model(variant, seed, vocab_size=50257):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if variant == "tied":
            factory = lambda: KeyTiedCwCB(64, 4, head_k_dim=64, rank=8)
        elif variant == "shift":
            factory = lambda: ShiftedConsistentCwCB(64, 4, head_k_dim=64, rank=8, unitary=False)
        elif variant == "shift_unitary":
            factory = lambda: ShiftedConsistentCwCB(64, 4, head_k_dim=64, rank=8, unitary=True)
        else:
            raise ValueError(f"Unknown consistent variant: {variant}")
        return LanguageModel(vocab_size, 64, 4, 3, 96, factory)


@torch.no_grad()
def code_mismatch(model, test_split, excluded, device, windows=400):
    captured = {}
    hooks = []
    for idx, block in enumerate(model.blocks):
        hook = lambda m, inputs, idx=idx: captured.__setitem__(idx, m.codes(inputs[0]))
        hooks.append(block.mixer.register_forward_pre_hook(hook))
    starts = non_overlapping_starts(test_split, 256)[:windows]
    rng = np.random.default_rng(0)
    ratios = {idx: [] for idx in range(len(model.blocks))}
    bf16 = use_bf16(device)
    model.eval()
    for offset in range(0, len(starts), 32):
        batch = test_split.batch(starts[offset : offset + 32], 257)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
            model(batch[:, :-1].to(device))
        pairs = []
        for row, tokens in enumerate(batch.numpy()):
            for p, i in copy_position_pairs(tokens, excluded):
                pairs.append((row, p, i, rng.integers(2, p)))
        if not pairs:
            continue
        row, p, i, j = (torch.tensor(v, device=device) for v in zip(*pairs))
        for idx, (qz, kz) in captured.items():
            near = (qz[row, :, p] - kz[row, :, i]).norm(dim=-1)
            far = (qz[row, :, p] - kz[row, :, j]).norm(dim=-1)
            ratios[idx].append((near / far.clamp_min(1e-6)).flatten().cpu())
    for hook in hooks:
        hook.remove()
    return [float(torch.cat(v).median()) for v in ratios.values()]


def compare(scores, left, right):
    diff = {k: np.array(scores[left][k]) - np.array(scores[right][k]) for k in ("copy", "other", "all")}
    did = diff["copy"] - diff["other"]
    row = {k: float(v.mean()) for k, v in diff.items()}
    row["did"] = float(did.mean())
    row["per_seed_did"] = did.tolist()
    if len(did) == 10:
        row["p_did_gt0"] = exact_sign_flip(did, alternative="greater")["p_sign_flip"]
        row["p_did_lt0"] = exact_sign_flip(did, alternative="less")["p_sign_flip"]
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("tied", "shift", "shift_unitary"), default="tied")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("outputs/consistent_variants.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    seeds = args.seeds or (list(range(10, 20)) if args.variant == "tied" else [10, 11, 12])
    train_split = PackedTokenSplit(args.data_dir / "train.bin")
    test_split = PackedTokenSplit(args.data_dir / "test.bin")
    excluded = top_frequent_tokens(test_split.tokens, top_k=500)

    builders = {
        "gdn": lambda s: build_gdn_model("gdn", seed=s),
        "gdn_cwcb": lambda s: build_gdn_model("gdn_cwcb", seed=s),
        args.variant: lambda s: build_consistent_model(args.variant, seed=s),
    }
    scores = {name: {"copy": [], "other": [], "all": []} for name in builders}
    mismatch = {}
    for seed in seeds:
        for name, build in builders.items():
            model = build(seed)
            train_wikitext_lm(model, train_split, seed=seed, device=args.device)
            for key, value in eval_copy_and_other(model, test_split, excluded, args.device).items():
                scores[name][key].append(float(value))
            if name.startswith("shift"):
                mismatch[seed] = code_mismatch(model, test_split, excluded, args.device)
            print(name, seed, {k: v[-1] for k, v in scores[name].items()}, flush=True)

    report = {
        f"{args.variant} - gdn": compare(scores, args.variant, "gdn"),
        f"{args.variant} - gdn_cwcb": compare(scores, args.variant, "gdn_cwcb"),
        "gdn_cwcb - gdn": compare(scores, "gdn_cwcb", "gdn"),
        "code_mismatch_median_per_layer": mismatch,
        "scores": scores,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
