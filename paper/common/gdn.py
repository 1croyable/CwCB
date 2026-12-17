from functools import cache
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from common import REPO_ROOT  # noqa: F401
from cwcb import circular_bind
from common.scans import chunk_gated_delta, per_channel_gated_delta, recurrent_gated_delta

GDN_VARIANTS = (
    "gdn",
    "gdn_cwcb",
    "gdn_cwcb_fixed",
    "gdn_cwcb_shared",
    "gdn_cwcb_write_only",
    "gdn_cwcb_read_only",
)


class GatedRMSNorm(nn.Module):

    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x, gate):
        normed = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return normed * self.weight.float() * F.silu(gate)


class ShortConvolution(nn.Module):

    def __init__(self, width, kernel_size=4):
        super().__init__()
        self.conv = nn.Conv1d(width, width, kernel_size, groups=width, padding=kernel_size - 1, bias=False)

    def forward(self, x):
        return self.conv(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)


def split_heads(x, heads):
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)


class GatedDeltaNet(nn.Module):

    def __init__(
        self,
        d_model,
        heads,
        *,
        variant="gdn",
        head_k_dim=64,
        head_v_dim=None,
        rank=8,
        scan_mode="chunk",
    ):
        super().__init__()
        if variant not in GDN_VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")

        head_v_dim = head_v_dim or d_model // heads
        self.variant = variant
        self.heads = heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.rank = rank
        self.scan_mode = scan_mode

        self.q_proj = nn.Linear(d_model, heads * head_k_dim, bias=False)
        self.k_proj = nn.Linear(d_model, heads * head_k_dim, bias=False)
        self.v_proj = nn.Linear(d_model, heads * head_v_dim, bias=False)
        self.a_proj = nn.Linear(d_model, heads, bias=False)
        self.b_proj = nn.Linear(d_model, heads, bias=False)
        self.g_proj = nn.Linear(d_model, heads * head_v_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_v_dim, d_model, bias=False)

        self.q_conv = ShortConvolution(heads * head_k_dim)
        self.k_conv = ShortConvolution(heads * head_k_dim)
        self.v_conv = ShortConvolution(heads * head_v_dim)
        self.o_norm = GatedRMSNorm(head_v_dim)

        self.A_log = nn.Parameter(torch.empty(heads).uniform_(0.0, 16.0).clamp_min(1e-4).log())
        dt = torch.exp(torch.rand(heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp_min(
            1e-4
        )
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

        self.uses_binding = variant != "gdn"
        self.fixed_coeffs = variant == "gdn_cwcb_fixed"
        self.shared_basis = variant == "gdn_cwcb_shared"
        self.bind_write = variant in ("gdn_cwcb", "gdn_cwcb_fixed", "gdn_cwcb_shared", "gdn_cwcb_write_only")
        self.bind_read = variant in ("gdn_cwcb", "gdn_cwcb_fixed", "gdn_cwcb_shared", "gdn_cwcb_read_only")

        if self.uses_binding:
            if self.fixed_coeffs:
                self.z = nn.Parameter(torch.randn(heads, rank))
            else:
                if self.bind_read:
                    self.qz_proj = nn.Linear(d_model, heads * rank, bias=False)
                if self.bind_write:
                    self.kz_proj = nn.Linear(d_model, heads * rank, bias=False)

            initial = torch.randn(heads, head_v_dim, rank, head_k_dim) * 0.02
            basis = initial[:, :1].clone() if self.shared_basis else initial
            self.code = nn.Parameter(basis)

    def reset_binding_projections(self):
        if not self.uses_binding:
            return
        with torch.no_grad():
            if self.fixed_coeffs:
                self.z.normal_()
                return
            std = self.q_proj.in_features**-0.5
            if hasattr(self, "qz_proj"):
                self.qz_proj.weight.normal_(std=std)
            if hasattr(self, "kz_proj"):
                self.kz_proj.weight.normal_(std=std)

    def _binding_basis(self):
        code = self.code.float()
        if self.shared_basis:
            return code.expand(-1, self.head_v_dim, -1, -1)
        return code

    def _bind(self, x, z, code):
        return circular_bind(x, z, code, normalize=True, backend="torch")

    def forward(self, x):
        heads = self.heads
        q = self.q_conv(self.q_proj(x))
        k = self.k_conv(self.k_proj(x))
        v = F.silu(self.v_conv(self.v_proj(x)))
        gate = self.g_proj(x)

        with torch.autocast(x.device.type, enabled=False):
            beta = self.b_proj(x).float().sigmoid().transpose(1, 2)
            g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
            g = g.transpose(1, 2)
            q = F.normalize(F.silu(split_heads(q.float(), heads)), dim=-1, eps=1e-6)
            k = F.normalize(F.silu(split_heads(k.float(), heads)), dim=-1, eps=1e-6)
            v = split_heads(v.float(), heads)
            scale = self.head_k_dim**-0.5

            if not self.uses_binding:
                scan = recurrent_gated_delta if self.scan_mode == "recurrent" else chunk_gated_delta
                o, _ = scan(q * scale, k, v, g, beta)
            elif self.shared_basis:
                qz = split_heads(self.qz_proj(x).float(), heads)
                kz = split_heads(self.kz_proj(x).float(), heads)
                w = self._bind(k, kz, self.code.float()).squeeze(-2)
                r = self._bind(q, qz, self.code.float()).squeeze(-2) * scale
                scan = recurrent_gated_delta if self.scan_mode == "recurrent" else chunk_gated_delta
                o, _ = scan(r, w, v, g, beta)
            else:
                if self.fixed_coeffs:
                    z = self.z.float()[None, :, None, :].expand(x.shape[0], heads, x.shape[1], self.rank)
                    qz, kz = z, z
                else:
                    qz = split_heads(self.qz_proj(x).float(), heads) if self.bind_read else None
                    kz = split_heads(self.kz_proj(x).float(), heads) if self.bind_write else None
                code = self._binding_basis()

                def run_memory(k_in, q_in, kz_in, qz_in, v_in, g_in, beta_in):
                    write = (
                        self._bind(k_in, kz_in, code)
                        if self.bind_write
                        else k_in.unsqueeze(-2).expand(-1, -1, -1, self.head_v_dim, -1)
                    )
                    read = (
                        self._bind(q_in, qz_in, code)
                        if self.bind_read
                        else q_in.unsqueeze(-2).expand(-1, -1, -1, self.head_v_dim, -1)
                    )
                    return per_channel_gated_delta(
                        write, read * scale, v_in, g_in, beta_in, mode=self.scan_mode
                    )

                if self.training and torch.is_grad_enabled() and qz is not None and kz is not None:
                    o = checkpoint(run_memory, k, q, kz, qz, v, g, beta, use_reentrant=False)
                else:
                    o = run_memory(k, q, kz, qz, v, g, beta)

            o = self.o_norm(o, split_heads(gate.float(), heads))

        return self.o_proj(o.transpose(1, 2).flatten(-2).to(x.dtype))

    def state_elements(self):
        conv = 2 * self.q_conv.conv.in_channels + self.v_conv.conv.in_channels
        return self.heads * self.head_v_dim * self.head_k_dim + conv * 3


class Block(nn.Module):

    def __init__(self, width, heads, ffn, mixer):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.mixer = mixer
        self.ffn_norm = nn.RMSNorm(width, eps=1e-5)
        self.up = nn.Linear(width, 2 * ffn, bias=False)
        self.down = nn.Linear(ffn, width, bias=False)

    def forward(self, x):
        x = x + self.mixer(self.norm(x))
        gate, value = self.up(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class LanguageModel(nn.Module):

    def __init__(self, vocab, width, heads, layers, ffn, mixer_factory, recompute=False):
        super().__init__()
        self.recompute = recompute
        self.token_embedding = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, heads, ffn, mixer_factory()) for _ in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-5)

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:
            block.mixer.reset_binding_projections()

    def hidden_states(self, tokens):
        x = self.token_embedding(tokens)
        for block in self.blocks:
            if self.recompute and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.norm(x)

    def forward(self, tokens):
        return F.linear(self.hidden_states(tokens), self.token_embedding.weight)

    def state_elements(self):
        return sum(block.mixer.state_elements() for block in self.blocks)


def build_gdn_model(
    variant,
    vocab=50257,
    width=64,
    heads=4,
    layers=3,
    ffn=96,
    seed=0,
    head_k_dim=64,
    head_v_dim=None,
    rank=8,
    scan_mode="chunk",
    recompute=False,
):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return LanguageModel(
            vocab,
            width,
            heads,
            layers,
            ffn,
            lambda: GatedDeltaNet(
                width,
                heads,
                variant=variant,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                rank=rank,
                scan_mode=scan_mode,
            ),
            recompute=recompute,
        )


def insert_cwcb_small(model, rank=8, seed=0):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for block in model.blocks:
            old = block.mixer
            new = GatedDeltaNet(
                old.q_proj.in_features,
                old.heads,
                variant="gdn_cwcb",
                head_k_dim=old.head_k_dim,
                head_v_dim=old.head_v_dim,
                rank=rank,
                scan_mode=old.scan_mode,
            )
            new.reset_binding_projections()
            new.load_state_dict(old.state_dict(), strict=False)
            with torch.no_grad():
                new.code.zero_()
            block.mixer = new.to(next(old.parameters()).device)
    return model


@cache
def matched_ffn(variant, vocab, width, heads, layers, target, head_k_dim=64, head_v_dim=None, rank=8):
    with torch.device("meta"):
        template = build_gdn_model(
            variant,
            vocab=vocab,
            width=width,
            heads=heads,
            layers=layers,
            ffn=1,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            rank=rank,
        )
    per_unit = 3 * width * layers
    fixed = sum(p.numel() for p in template.parameters()) - per_unit
    return max(8, 8 * round((target - fixed) / (8 * per_unit)))
