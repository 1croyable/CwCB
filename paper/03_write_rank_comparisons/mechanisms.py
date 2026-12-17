from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

PAPER_DIR = Path(__file__).resolve().parents[1]
for path in (str(PAPER_DIR.parent), str(PAPER_DIR), str(PAPER_DIR / "02_small_models_main")):
    if path not in sys.path:
        sys.path.insert(0, path)

from cwcb import circular_bind
from common.gdn import GatedDeltaNet, ShortConvolution, build_gdn_model, split_heads
from common.scans import (
    expand_multiwrite_steps,
    key_gated_delta,
    multiwrite_gated_delta,
    per_channel_gated_delta,
)
from train_patched_mqar import PatchedMQARModel

ARMS = (
    "gdn",
    "gdn_cwcb",
    "dp2",
    "dp2_cwcb",
    "dp2_wide",
    "dp2_matched",
    "keygate",
    "keygate_cwcb",
    "keygate_wide",
)

FFN_EXTRA = {
    "gdn": 0,
    "gdn_cwcb": 0,
    "dp2": 0,
    "dp2_cwcb": 0,
    "dp2_wide": 192,
    "dp2_matched": 77,
    "keygate": 0,
    "keygate_cwcb": 0,
    "keygate_wide": 192,
}


class MultiwriteKeyGateMixer(GatedDeltaNet):

    def forward(self, x):
        if self.key_gated:
            return self._forward_keygate(x)
        if self.writes == 1:
            return super().forward(x)

        heads = self.heads
        q = self.q_conv(self.q_proj(x))
        keys = [self.k_conv(self.k_proj(x))]
        values = [F.silu(self.v_conv(self.v_proj(x)))]
        keys += [conv(proj(x)) for conv, proj in zip(self.extra_k_conv, self.extra_k)]
        values += [F.silu(conv(proj(x))) for conv, proj in zip(self.extra_v_conv, self.extra_v)]
        gate = self.g_proj(x)

        with torch.autocast(x.device.type, enabled=False):
            betas = [proj(x).float().sigmoid().transpose(1, 2) for proj in (self.b_proj, *self.extra_b)]
            g = (
                -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
            ).transpose(1, 2)
            q = F.normalize(F.silu(split_heads(q.float(), heads)), dim=-1, eps=1e-6)
            keys = [F.normalize(F.silu(split_heads(k.float(), heads)), dim=-1, eps=1e-6) for k in keys]
            values = [split_heads(v.float(), heads) for v in values]
            scale = self.head_k_dim**-0.5

            if self.uses_binding:
                qz = split_heads(self.qz_proj(x).float(), heads).repeat_interleave(self.writes, dim=2)
                kz = split_heads(self.kz_proj(x).float(), heads).repeat_interleave(self.writes, dim=2)
                reads, k_all, v_all, g_all, b_all = expand_multiwrite_steps(q, keys, values, g, betas)
                code = self._binding_basis()
                write = circular_bind(k_all, kz, code, normalize=True, backend="torch")
                read = circular_bind(reads, qz, code, normalize=True, backend="torch") * scale
                out = per_channel_gated_delta(write, read, v_all, g_all, b_all, mode=self.scan_mode)
                out = out[:, :, self.writes - 1 :: self.writes]
            else:
                out, _ = multiwrite_gated_delta(q * scale, keys, values, g, betas)

            out = self.o_norm(out, split_heads(gate.float(), heads))

        return self.o_proj(out.transpose(1, 2).flatten(-2).to(x.dtype))

    def _forward_keygate(self, x):
        heads = self.heads
        q = self.q_conv(self.q_proj(x))
        k = self.k_conv(self.k_proj(x))
        v = F.silu(self.v_conv(self.v_proj(x)))
        gate = self.g_proj(x)

        with torch.autocast(x.device.type, enabled=False):
            q = F.normalize(F.silu(split_heads(q.float(), heads)), dim=-1, eps=1e-6)
            k = F.normalize(F.silu(split_heads(k.float(), heads)), dim=-1, eps=1e-6)
            v = split_heads(v.float(), heads)
            dt_key = self.dt_key.float().view(heads, self.head_k_dim)[None, :, None, :]
            g = -self.A_log.float().exp()[None, :, None, None] * F.softplus(
                split_heads(self.f_proj(x).float(), heads) + dt_key
            )
            beta = self.b_proj(x).float().sigmoid().transpose(1, 2)
            scale = self.head_k_dim**-0.5

            if self.uses_binding:
                qz = split_heads(self.qz_proj(x).float(), heads)
                kz = split_heads(self.kz_proj(x).float(), heads)
                code = self._binding_basis()
                write = circular_bind(k, kz, code, normalize=True, backend="torch")
                read = circular_bind(q, qz, code, normalize=True, backend="torch") * scale
            else:
                write = k.unsqueeze(-2).expand(-1, -1, -1, self.head_v_dim, -1)
                read = (q * scale).unsqueeze(-2).expand(-1, -1, -1, self.head_v_dim, -1)

            g_chan = g.unsqueeze(-2).expand(*v.shape, self.head_k_dim)
            beta_chan = beta.unsqueeze(-1).expand_as(v)
            out = key_gated_delta(write, read, v, g_chan, beta_chan)
            out = self.o_norm(out, split_heads(gate.float(), heads))

        return self.o_proj(out.transpose(1, 2).flatten(-2).to(x.dtype))

    def state_elements(self):
        total = super().state_elements()
        if self.writes > 1:
            total += sum(c.conv.in_channels * 3 for c in (*self.extra_k_conv, *self.extra_v_conv))
        return total


def augment_mixer(reference, *, binding, writes, binding_seed, write_seed, key_gated=False):
    if binding:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(binding_seed)
            mixer = GatedDeltaNet(
                reference.q_proj.in_features,
                reference.heads,
                variant="gdn_cwcb",
                head_k_dim=reference.head_k_dim,
                head_v_dim=reference.head_v_dim,
                rank=8,
            )
            mixer.reset_binding_projections()
        mixer.load_state_dict(reference.state_dict(), strict=False)
    else:
        mixer = reference

    mixer.__class__ = MultiwriteKeyGateMixer
    mixer.writes = writes
    mixer.key_gated = key_gated

    if key_gated:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(write_seed + 700001)
            d = mixer.q_proj.in_features
            h, k, c = mixer.heads, mixer.head_k_dim, mixer.head_v_dim
            mixer.f_proj = nn.Sequential(nn.Linear(d, c, bias=False), nn.Linear(c, h * k, bias=False))
            for layer in mixer.f_proj:
                nn.init.normal_(layer.weight, std=0.02)
            mixer.dt_key = nn.Parameter(mixer.dt_bias.detach().unsqueeze(-1).repeat(1, k).flatten())
            del mixer.a_proj
            del mixer.dt_bias

    if writes > 1:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(write_seed)
            d = mixer.q_proj.in_features
            h, k, c = mixer.heads, mixer.head_k_dim, mixer.head_v_dim
            mixer.extra_k = nn.ModuleList(nn.Linear(d, h * k, bias=False) for _ in range(writes - 1))
            mixer.extra_v = nn.ModuleList(nn.Linear(d, h * c, bias=False) for _ in range(writes - 1))
            mixer.extra_b = nn.ModuleList(nn.Linear(d, h, bias=False) for _ in range(writes - 1))
            mixer.extra_k_conv = nn.ModuleList(ShortConvolution(h * k) for _ in range(writes - 1))
            mixer.extra_v_conv = nn.ModuleList(ShortConvolution(h * c) for _ in range(writes - 1))
            for proj in (*mixer.extra_k, *mixer.extra_v, *mixer.extra_b):
                nn.init.normal_(proj.weight, std=0.02)

    return mixer


def extend_gdn_model(model, arm, seed):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 500003)
        extra = FFN_EXTRA[arm]
        if extra:
            for block in model.blocks:
                old = block.down.in_features
                new = old + extra
                up = nn.Linear(64, 2 * new, bias=False)
                down = nn.Linear(new, 64, bias=False)
                nn.init.normal_(up.weight, std=0.02)
                nn.init.normal_(down.weight, std=0.02)
                with torch.no_grad():
                    up.weight[:old].copy_(block.up.weight[:old])
                    up.weight[new : new + old].copy_(block.up.weight[old:])
                    down.weight[:, :old].copy_(block.down.weight)
                block.up = up
                block.down = down

    for idx, block in enumerate(model.blocks):
        block.mixer = augment_mixer(
            block.mixer,
            binding="cwcb" in arm,
            writes=2 if arm.startswith("dp2") else 1,
            binding_seed=seed + 100003 + 1009 * idx,
            write_seed=seed + 300007 + 1009 * idx,
            key_gated=arm.startswith("keygate"),
        )
    return model


def build_arm_lm(arm, seed, vocab_size=50257):
    base = build_gdn_model("gdn", vocab=vocab_size, width=64, heads=4, layers=3, ffn=96, seed=seed)
    return extend_gdn_model(base, arm, seed)


def build_arm_patched(arm, seed):
    model = PatchedMQARModel("gdn", width=64, heads=4, layers=2, ffn=128, packs=4, seed=seed)
    model.lm = extend_gdn_model(model.lm, arm, seed)
    return model
