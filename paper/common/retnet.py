import torch
from torch import nn
from torch.nn import functional as F

from common import REPO_ROOT  # noqa: F401
from cwcb import circular_bind, unitary_circular_bind
from common.gdn import LanguageModel, split_heads
from common.scans import chunk_retention, recurrent_retention

RETNET_VARIANTS = (
    "retnet",
    "retnet_ucwcb",
    "retnet_ucwcb_fixed",
    "retnet_ucwcb_dynamic_residual",
    "retnet_ucwcb_shared",
    "retnet_cwcb_unnormalized",
)


def retnet_decays(heads):
    return 1.0 - 2.0 ** (-5.0 - torch.arange(heads, dtype=torch.float64))


def apply_rotary(x, base=10000.0):
    steps, width = x.shape[-2], x.shape[-1]
    inv = base ** (-torch.arange(0, width, 2, dtype=torch.float64, device=x.device) / width)
    angle = torch.arange(steps, dtype=torch.float64, device=x.device)[:, None] * inv
    cos = angle.cos().to(x.dtype)
    sin = angle.sin().to(x.dtype)
    a = x[..., 0::2]
    b = x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class RetNetMixer(nn.Module):

    def __init__(
        self,
        d_model,
        heads,
        *,
        variant="retnet",
        head_k_dim=64,
        head_v_dim=None,
        rank=8,
        scan_mode="chunk",
    ):
        super().__init__()
        if variant not in RETNET_VARIANTS:
            raise ValueError(f"Unknown RetNet variant: {variant}")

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
        self.g_proj = nn.Linear(d_model, heads * head_v_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_v_dim, d_model, bias=False)
        self.group_norm = nn.GroupNorm(heads, heads * head_v_dim)
        self.register_buffer("gamma", retnet_decays(heads).float())

        self.uses_binding = variant != "retnet"
        self.unitary = variant.startswith("retnet_ucwcb")
        self.fixed_coeffs = variant == "retnet_ucwcb_fixed"
        self.dynamic_residual = variant == "retnet_ucwcb_dynamic_residual"
        self.shared_basis = variant == "retnet_ucwcb_shared"

        if self.uses_binding:
            code_width = head_k_dim // 2 - 1 if self.unitary else head_k_dim
            if self.fixed_coeffs or self.dynamic_residual:
                self.kz_fixed = nn.Parameter(torch.randn(heads, rank))
                self.qz_fixed = nn.Parameter(torch.randn(heads, rank))
            if not self.fixed_coeffs:
                self.kz_proj = nn.Linear(d_model, heads * rank, bias=False)
                self.qz_proj = nn.Linear(d_model, heads * rank, bias=False)

            initial = torch.randn(heads, head_v_dim, rank, code_width) * 0.02
            basis = initial[:, :1].clone() if self.shared_basis else initial
            self.code = nn.Parameter(basis)

    def reset_binding_projections(self):
        if not self.uses_binding:
            return
        with torch.no_grad():
            if hasattr(self, "kz_fixed"):
                self.kz_fixed.normal_()
                self.qz_fixed.normal_()
            if hasattr(self, "kz_proj"):
                if self.dynamic_residual:
                    self.kz_proj.weight.zero_()
                    self.qz_proj.weight.zero_()
                else:
                    std = self.q_proj.in_features**-0.5
                    self.kz_proj.weight.normal_(std=std)
                    self.qz_proj.weight.normal_(std=std)

    def _coords(self, x):
        batch, steps, _ = x.shape
        if self.fixed_coeffs:
            kz = self.kz_fixed.float()[None, :, None, :].expand(batch, self.heads, steps, self.rank)
            qz = self.qz_fixed.float()[None, :, None, :].expand(batch, self.heads, steps, self.rank)
            return kz, qz

        kz = split_heads(self.kz_proj(x).float(), self.heads)
        qz = split_heads(self.qz_proj(x).float(), self.heads)
        if self.dynamic_residual:
            kz = kz + self.kz_fixed.float()[None, :, None, :]
            qz = qz + self.qz_fixed.float()[None, :, None, :]
        return kz, qz

    def forward(self, x):
        heads = self.heads
        q = apply_rotary(split_heads(self.q_proj(x).float(), heads))
        k = apply_rotary(split_heads(self.k_proj(x).float(), heads))
        v = split_heads(self.v_proj(x).float(), heads)
        gate = self.g_proj(x).float()

        with torch.autocast(x.device.type, enabled=False):
            scale = self.head_k_dim**-0.5
            scan = recurrent_retention if self.scan_mode == "recurrent" else chunk_retention
            if not self.uses_binding:
                write = k.unsqueeze(-2)
                read = q.unsqueeze(-2)
            else:
                kz, qz = self._coords(x)
                code = self.code.float()
                if self.unitary:
                    write = unitary_circular_bind(k, kz, code)
                    read = unitary_circular_bind(q, qz, code)
                else:
                    write = circular_bind(k, kz, code, normalize=False, backend="torch")
                    read = circular_bind(q, qz, code, normalize=False, backend="torch")

            out = scan(write, read, v, self.gamma) * scale
            out = out.transpose(1, 2).flatten(-2)
            normed = self.group_norm(out.flatten(0, 1)).view_as(out)
            mixed = F.silu(gate) * normed

        return self.o_proj(mixed.to(x.dtype))

    def state_elements(self):
        return self.heads * self.head_v_dim * self.head_k_dim


def build_retnet_model(
    variant,
    vocab=50257,
    width=64,
    heads=4,
    layers=3,
    ffn=110,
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
            lambda: RetNetMixer(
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
