import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from common import REPO_ROOT  # noqa: F401
from cwcb import circular_bind
from common.scans import chunk_gated_delta, per_channel_gated_delta, recurrent_gated_delta


class RMSNorm(nn.Module):

    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        normed = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class GatedRMSNorm(nn.Module):

    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x, gate):
        normed = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float() * F.silu(gate.float())).to(x.dtype)


class CausalConv1d(nn.Module):

    def __init__(self, channels, kernel_size=4):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size))
        self.kernel_size = kernel_size
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x):
        y = F.conv1d(x.transpose(1, 2), self.weight, padding=self.kernel_size - 1, groups=x.shape[-1])
        return F.silu(y[..., : x.shape[1]].transpose(1, 2))


class SwiGLUMLP(nn.Module):

    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class PG19GatedDeltaAttention(nn.Module):

    def __init__(
        self,
        hidden_size=1024,
        num_heads=12,
        head_k_dim=64,
        head_v_dim=128,
        conv_size=4,
        use_cwcb=False,
        rank=8,
        scan_mode="chunk",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = num_heads * head_k_dim
        self.value_dim = num_heads * head_v_dim
        self.use_cwcb = use_cwcb
        self.rank = rank
        self.scan_mode = scan_mode

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

        self.q_conv1d = CausalConv1d(self.key_dim, conv_size)
        self.k_conv1d = CausalConv1d(self.key_dim, conv_size)
        self.v_conv1d = CausalConv1d(self.value_dim, conv_size)
        self.o_norm = GatedRMSNorm(head_v_dim)

        self.A_log = nn.Parameter(torch.empty(num_heads).uniform_(0.0, 16.0).clamp_min(1e-4).log())
        dt = torch.exp(torch.rand(num_heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp_min(
            1e-4
        )
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

        if use_cwcb:
            self.kz_proj = nn.Linear(hidden_size, num_heads * rank, bias=False)
            self.qz_proj = nn.Linear(hidden_size, num_heads * rank, bias=False)
            self.code = nn.Parameter(torch.randn(num_heads, head_v_dim, rank, head_k_dim) * 0.02)

    def forward(self, x, layer_idx=0, hook=None):
        batch, steps, _ = x.shape
        q = self.q_conv1d(self.q_proj(x)).view(batch, steps, self.num_heads, self.head_k_dim).transpose(1, 2)
        k = self.k_conv1d(self.k_proj(x)).view(batch, steps, self.num_heads, self.head_k_dim).transpose(1, 2)
        v = self.v_conv1d(self.v_proj(x)).view(batch, steps, self.num_heads, self.head_v_dim).transpose(1, 2)
        gate = self.g_proj(x).view(batch, steps, self.num_heads, self.head_v_dim)

        with torch.autocast(x.device.type, enabled=False):
            q = F.normalize(q.float(), dim=-1, eps=1e-6)
            k = F.normalize(k.float(), dim=-1, eps=1e-6)
            v = v.float()
            beta = self.b_proj(x).float().sigmoid().transpose(1, 2)
            g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
            g = g.transpose(1, 2)
            scale = self.head_k_dim**-0.5

            if self.use_cwcb:
                kz = self.kz_proj(x).float().view(batch, steps, self.num_heads, self.rank).transpose(1, 2)
                qz = self.qz_proj(x).float().view(batch, steps, self.num_heads, self.rank).transpose(1, 2)
                write = circular_bind(k, kz, self.code.float(), normalize=True, backend="torch")
                read = circular_bind(q, qz, self.code.float(), normalize=True, backend="torch") * scale
                out = per_channel_gated_delta(write, read, v, g, beta, mode=self.scan_mode)
            else:
                scan = recurrent_gated_delta if self.scan_mode == "recurrent" else chunk_gated_delta
                out, _ = scan(q * scale, k, v, g, beta)
                write = k.unsqueeze(-2).expand(-1, -1, -1, self.head_v_dim, -1) if hook is not None else None
                read = (
                    (q * scale).unsqueeze(-2).expand(-1, -1, -1, self.head_v_dim, -1)
                    if hook is not None
                    else None
                )

            if hook is not None:
                edited = hook(layer_idx, write, read, v, g, beta, out)
                if edited is not None:
                    out = edited

            out = self.o_norm(out.transpose(1, 2), gate)

        return self.o_proj(out.reshape(batch, steps, self.value_dim).to(x.dtype))


class PG19Block(nn.Module):

    def __init__(
        self, hidden_size, num_heads, head_k_dim, head_v_dim, ffn_dim, conv_size, use_cwcb, rank, scan_mode
    ):
        super().__init__()
        self.attn_norm = RMSNorm(hidden_size)
        self.attn = PG19GatedDeltaAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            conv_size=conv_size,
            use_cwcb=use_cwcb,
            rank=rank,
            scan_mode=scan_mode,
        )
        self.mlp_norm = RMSNorm(hidden_size)
        self.mlp = SwiGLUMLP(hidden_size, ffn_dim)

    def forward(self, x, layer_idx=0, hook=None):
        x = x + self.attn(self.attn_norm(x), layer_idx=layer_idx, hook=hook)
        return x + self.mlp(self.mlp_norm(x))


class PG19GatedDeltaModel(nn.Module):

    def __init__(
        self,
        vocab_size=50257,
        hidden_size=1024,
        num_layers=20,
        num_heads=12,
        head_k_dim=64,
        head_v_dim=128,
        ffn_dim=1888,
        conv_size=4,
        use_cwcb=False,
        rank=8,
        scan_mode="chunk",
        layer_checkpoint=True,
    ):
        super().__init__()
        self.use_cwcb = use_cwcb
        self.layer_checkpoint = layer_checkpoint
        self.embeddings = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            PG19Block(
                hidden_size, num_heads, head_k_dim, head_v_dim, ffn_dim, conv_size, use_cwcb, rank, scan_mode
            )
            for _ in range(num_layers)
        )
        self.norm = RMSNorm(hidden_size)

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, input_ids, hook=None):
        x = self.embeddings(input_ids)
        for idx, block in enumerate(self.layers):
            if self.layer_checkpoint and self.training and hook is None:
                x = checkpoint(block, x, idx, None, use_reentrant=False)
            else:
                x = block(x, layer_idx=idx, hook=hook)
        return F.linear(self.norm(x), self.embeddings.weight)


def build_pg19_model(arm="baseline", seed=0, scan_mode="chunk", layer_checkpoint=True):
    if arm not in ("baseline", "cwcb", "cwcb_matched"):
        raise ValueError(f"Unknown PG-19 arm: {arm}")

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = PG19GatedDeltaModel(
            ffn_dim=1888,
            use_cwcb=False,
            scan_mode=scan_mode,
            layer_checkpoint=layer_checkpoint,
        )

    if arm == "baseline":
        return model

    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    for block in model.layers:
        attn = block.attn
        attn.use_cwcb = True
        attn.rank = 8
        for name in ("kz_proj", "qz_proj"):
            proj = nn.Linear(attn.hidden_size, attn.num_heads * 8, bias=False)
            with torch.no_grad():
                proj.weight.normal_(std=attn.hidden_size**-0.5, generator=gen)
            setattr(attn, name, proj)
        code = torch.empty(attn.num_heads, attn.head_v_dim, 8, attn.head_k_dim)
        code.normal_(std=0.02, generator=gen)
        attn.code = nn.Parameter(code)

        if arm == "cwcb_matched":
            width = 1568
            for name in ("gate_proj", "up_proj", "down_proj"):
                proj = getattr(block.mlp, name)
                kept = proj.weight[:width] if name != "down_proj" else proj.weight[:, :width]
                proj.weight = nn.Parameter(kept.detach().contiguous().clone())
                proj.out_features, proj.in_features = proj.weight.shape
            block.mlp.intermediate_size = width

    model.use_cwcb = True
    return model


def insert_cwcb_pg19(baseline_model, seed=77000):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    device = next(baseline_model.parameters()).device
    for block in baseline_model.layers:
        attn = block.attn
        attn.use_cwcb = True
        attn.rank = 8
        for name in ("kz_proj", "qz_proj"):
            proj = nn.Linear(attn.hidden_size, attn.num_heads * 8, bias=False)
            with torch.no_grad():
                proj.weight.normal_(std=attn.hidden_size**-0.5, generator=gen)
            setattr(attn, name, proj.to(device))
        attn.code = nn.Parameter(
            torch.zeros(attn.num_heads, attn.head_v_dim, 8, attn.head_k_dim, device=device)
        )
    baseline_model.use_cwcb = True
    return baseline_model


def load_pg19_checkpoint(path, arm="baseline", device="cpu", scan_mode="chunk"):
    model = build_pg19_model(arm=arm, scan_mode=scan_mode, layer_checkpoint=False)
    checkpoint_data = torch.load(path, map_location="cpu", weights_only=False)
    state = (
        checkpoint_data["model"]
        if isinstance(checkpoint_data, dict) and "model" in checkpoint_data
        else checkpoint_data
    )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
