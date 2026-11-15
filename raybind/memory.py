import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .addressing import RayAddressing
from .binding import SphericalBinding
from .cuda import _supports_cuda, cuda_scan
from .utils import reference_scan


def _scan_for_device(content, history, factors):
    if (
        content.is_cuda
        and content.dtype == torch.float32
        and content.shape[0] > 0
        and content.shape[-1] <= 256
        and _supports_cuda(content.device)
    ):
        return cuda_scan(content, history, factors)
    return reference_scan(content, history, factors)


class MemoryState(NamedTuple):
    content: torch.Tensor
    history: torch.Tensor
    address: torch.Tensor
    binding: torch.Tensor
    key: torch.Tensor


class MemoryControls(nn.Module):
    def __init__(self, config):
        super().__init__()
        heads, width = config.heads, config.d_model
        decay = math.log(2) / 128
        self.soft_lambda_bias = nn.Parameter(torch.full((heads,), math.log(math.expm1(1))))
        self.compact_decay_weight = nn.Parameter(torch.zeros(heads, width))
        self.compact_decay_bias = nn.Parameter(torch.full((heads,), math.log(math.expm1(decay))))
        self.write_gate_weight = nn.Parameter(torch.zeros(heads, width))
        self.write_gate_bias = nn.Parameter(torch.zeros(heads))
        self.rotation_projection = nn.Parameter(torch.zeros(heads, 2 * config.head_dim))
        self.rotation_bias = nn.Parameter(torch.zeros(heads))

    def forward(self, x, address, keys, previous_key, value):
        squared_length = address.square().sum(dim=-1)
        regularized_length = squared_length + 1e-8
        strength = F.softplus(self.soft_lambda_bias.float())[None, :, None]
        beta = strength * regularized_length / (1 + strength * regularized_length)
        write = F.linear(x.float(), self.write_gate_weight.float(), self.write_gate_bias.float())
        decay = F.linear(
            x.float(), self.compact_decay_weight.float(), self.compact_decay_bias.float()
        )
        beta = (torch.logit(beta.clamp(1e-6, 1 - 1e-6)) + write.transpose(1, 2)).sigmoid()
        beta = beta * squared_length / regularized_length
        alpha = (-F.softplus(decay.transpose(1, 2))).exp().clamp(1e-6, 1)

        prior = keys.new_zeros(keys.shape[0], keys.shape[1], keys.shape[-1])
        if previous_key is not None:
            prior = previous_key
        previous = torch.cat((prior.unsqueeze(2), keys[:, :, :-1]), dim=2)
        pairs = torch.cat((previous, keys), dim=-1)
        angle = torch.einsum("bhtd,hd->bht", pairs, self.rotation_projection.float())
        angle = angle + self.rotation_bias.float()[None, :, None]
        if previous_key is None:
            angle = torch.cat((torch.zeros_like(angle[:, :, :1]), angle[:, :, 1:]), dim=2)
        target = value.float() / squared_length.clamp_min(1e-24).sqrt()[..., None]
        return alpha, beta, target, angle


class RayMemory(nn.Module):
    def __init__(self, config, scan=None):
        super().__init__()
        self.config = config
        self.scan = _scan_for_device if scan is None else scan
        self.query = nn.Linear(config.d_model, config.d_model)
        self.key = nn.Linear(config.d_model, config.d_model)
        self.value = nn.Linear(config.d_model, config.d_model)
        for projection in (self.query, self.key, self.value):
            nn.init.eye_(projection.weight)
            nn.init.zeros_(projection.bias)
        self.scorer = RayAddressing(config)
        self.binding = SphericalBinding(config)
        self.controls = MemoryControls(config)

        memory_width = config.rays * config.binding_dim
        self.edit_map = nn.Parameter(torch.zeros(config.heads, memory_width, memory_width))
        self.identity_gain = nn.Parameter(torch.full((config.heads,), math.atanh(0.1)))
        rows = torch.arange(config.rays, dtype=torch.float64)[:, None] + 0.5
        columns = torch.arange(2, dtype=torch.float64)[None, :]
        basis = (math.pi * rows * columns / config.rays).cos() * math.sqrt(2 / config.rays)
        basis[:, 0] /= math.sqrt(2)
        self.register_buffer("identity_projection", basis.float())

    def split_heads(self, x):
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.config.heads, self.config.head_dim).transpose(1, 2)

    def labels(self, addresses):
        return F.normalize(addresses @ self.identity_projection.float(), dim=-1, eps=1e-8)

    def forward(self, x, state=None):
        query = self.split_heads(self.query(x))
        key = self.split_heads(self.key(x))
        value = self.split_heads(self.value(x))
        write_address = self.scorer(key)
        read_address = self.scorer(query)

        with torch.autocast(x.device.type, enabled=False):
            key_binding = self.binding(key).transpose(-1, -2)
            read_binding = self.binding(query).transpose(-1, -2)
            if state is None:
                shape = (
                    x.shape[0],
                    self.config.heads,
                    self.config.head_dim,
                    self.edit_map.shape[-1],
                )
                content = x.new_zeros(shape, dtype=torch.float32)
                history = x.new_zeros((*shape, 2), dtype=torch.float32)
                prior_address, prior_binding = write_address[:, :, 0], key_binding[:, :, 0]
                prior_key = None
            else:
                content, history, prior_address, prior_binding, prior_key = state
            previous_address = torch.cat(
                (prior_address.unsqueeze(2), write_address[:, :, :-1]), dim=2
            )
            previous_binding = torch.cat(
                (prior_binding.unsqueeze(2), key_binding[:, :, :-1]), dim=2
            )
            address = F.normalize(write_address, dim=-1, eps=1e-12)
            previous_address = F.normalize(previous_address, dim=-1, eps=1e-12)
            edit_map = self.edit_map.float().unflatten(
                -1, (self.config.rays, self.config.binding_dim)
            )
            edit = torch.einsum("hnrs,bhtr->bhtns", edit_map, address)
            alpha, beta, target, angle = self.controls(
                x, write_address, key.float(), prior_key, value
            )
            factors = (
                address,
                key_binding,
                previous_address,
                previous_binding,
                read_address,
                read_binding,
                edit,
                alpha,
                beta,
                target,
                angle,
                self.labels(write_address),
                self.labels(read_address),
                self.identity_gain.float(),
            )
            output, content, history = self.scan(content, history, factors)
        state = MemoryState(
            content,
            history,
            write_address[:, :, -1].clone(),
            key_binding[:, :, -1].clone(),
            key[:, :, -1].float().clone(),
        )
        return output.to(query.dtype).transpose(1, 2).reshape_as(x), state
