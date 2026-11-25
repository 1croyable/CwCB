import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .binding import SphericalBinding
from .cuda import supports_cuda
from .cuda.factored_delta import scan as factored_scan
from .utils import expand_identity, reference_delta_scan


class ContentState(NamedTuple):
    memory: torch.Tensor
    convolution: torch.Tensor


class LinearAddress(nn.Module):
    def __init__(self, heads, head_dim, address_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(heads, address_dim, head_dim) * .02)
        self.bias = nn.Parameter(torch.zeros(heads, address_dim))

    def forward(self, vectors):
        scores = torch.einsum("bhtd,hrd->bhtr", vectors.float(), self.weight.float())
        return (scores + self.bias.float()[None, :, None]).softmax(dim=-1)


class SphBind(nn.Module):
    kernel_size = 4

    def __init__(self, d_model, *, heads=4, address_dim=8, binding_dim=8):
        super().__init__()
        if min(d_model, heads) < 1:
            raise ValueError("d_model and heads must be positive.")
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads.")
        if address_dim < 2:
            raise ValueError("address_dim must be at least two.")

        self.heads = heads
        width = d_model
        head_dim = width // heads

        self.query = nn.Linear(width, width)

        self.key = nn.Linear(width, width)

        self.value = nn.Linear(width, width)

        for projection in (self.query, self.key, self.value):
            nn.init.eye_(projection.weight)
            nn.init.zeros_(projection.bias)

        self.address = LinearAddress(heads, head_dim, address_dim)
        self.binding = SphericalBinding(heads, head_dim, binding_dim)

        decay = math.log(2) / 128
        self.soft_lambda_bias = nn.Parameter(torch.full((self.heads,), math.log(math.expm1(1))))
        self.decay_weight = nn.Parameter(torch.zeros(self.heads, width))
        self.decay_bias = nn.Parameter(torch.full((self.heads,), math.log(math.expm1(decay))))
        self.write_weight = nn.Parameter(torch.zeros(self.heads, width))
        self.write_bias = nn.Parameter(torch.zeros(self.heads))

        channels = 3 * width
        self.short_conv = nn.Conv1d(channels, channels, self.kernel_size, groups=channels, bias=False)

        with torch.no_grad():
            self.short_conv.weight.zero_()
            self.short_conv.weight[..., -1] = 1

    def forward(self, x):
        return self.forward_with_state(x)[0]

    def forward_with_state(self, x, state=None):
        if x.ndim not in (2, 3) or x.size(-1) != self.query.in_features:
            raise ValueError("Expected [batch, time, d_model] or [batch, d_model].")

        single = x.ndim == 2

        if single:
            x = x.unsqueeze(1)
        if x.size(0) == 0 or x.size(1) == 0:
            raise ValueError("Expected a nonempty batch and sequence.")

        projected = torch.cat((self.query(x), self.key(x), self.value(x)), dim=-1).transpose(1, 2)

        lookback = self.kernel_size - 1
        past = projected.new_zeros((*projected.shape[:2], lookback)) if state is None else state.convolution
        window = torch.cat((past.to(projected.dtype), projected), dim=-1)

        after_short_conv = self.short_conv(window).transpose(1, 2).chunk(3, dim=-1)

        q, k, v = (part.unflatten(-1, (self.heads, -1)).transpose(1, 2) for part in after_short_conv)

        with torch.autocast(x.device.type, enabled=False):
            key_address = self.address(k)

            address_sq = key_address.square().sum(dim=-1)

            regularized_sq = address_sq + 1e-8
            strength = F.softplus(self.soft_lambda_bias.float())[None, :, None]
            base_beta = strength * regularized_sq / (1 + strength * regularized_sq)

            gate = F.linear(x.float(), self.write_weight.float(), self.write_bias.float()).transpose(1, 2)
            decay = F.linear(x.float(), self.decay_weight.float(), self.decay_bias.float()).transpose(1, 2)
            beta = (base_beta.clamp(1e-6, 1 - 1e-6).logit() + gate).sigmoid()
            beta = beta * (address_sq / regularized_sq)

            alpha = (-F.softplus(decay)).exp().clamp(1e-6, 1)

            target = v.float() / address_sq.clamp_min(1e-24).sqrt()[..., None]

            write_address = F.normalize(key_address, dim=-1)
            write_code = self.binding(k).transpose(-1, -2)

            read_address = self.address(q)
            read_code = self.binding(q).transpose(-1, -2)

            memory_width = write_address.size(-1) * write_code.size(-1)

            content = target.new_zeros((*target.shape[:2], target.size(-1), memory_width)) if state is None else state.memory

            if x.is_cuda and supports_cuda(x.device):
                output, content = factored_scan(content, write_address, write_code, read_address, read_code, alpha, beta, target)
            else:
                write = expand_identity(write_address, write_code)
                read = expand_identity(read_address, read_code)
                output, content = reference_delta_scan(content, write, read, alpha, beta, target)

        output = output.to(q.dtype).transpose(1, 2).reshape_as(x)

        next_state = ContentState(content, window[..., window.size(-1) - lookback:].clone())
        
        return (output.squeeze(1) if single else output), next_state
