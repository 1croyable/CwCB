import math

import torch
from torch import nn
from torch.nn import functional as F


class RayResponse(nn.Module):
    def __init__(self, config):
        super().__init__()
        heads, rays, width = config.heads, config.rays, config.head_dim
        if rays <= width:
            frames, _ = torch.linalg.qr(torch.randn(heads, width, width))
            base = frames[..., :rays].transpose(-1, -2).contiguous()
        else:
            base = F.normalize(torch.randn(heads, rays, width), dim=-1, eps=1e-8)
        self.base = nn.Parameter(base)
        self.bias = nn.Parameter(torch.zeros(heads, rays))
        self.radial_weight = nn.Parameter(torch.zeros(heads, rays))
        self.log_kappa = nn.Parameter(torch.full((heads,), math.log(6.0)))

    def forward(self, radius, direction):
        rays = F.normalize(self.base, dim=-1, eps=1e-8)
        cosine = torch.einsum("bhtd,hrd->bhtr", direction, rays)
        radial = (radius * self.radial_weight[None, :, None]).clamp(-8, 8).exp()
        sharpness = self.log_kappa.exp().clamp(0.25, 50)
        return sharpness[None, :, None, None] * radial * cosine + self.bias[None, :, None]


class RayTransport(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.response = RayResponse(config)
        self.delta_rho = nn.Parameter(torch.randn(config.heads, config.rays) * 0.02)
        self.delta_direction = nn.Parameter(
            torch.randn(config.heads, config.rays, config.head_dim)
            * 0.02
            / math.sqrt(config.head_dim)
        )
        self.gate = nn.Parameter(torch.tensor(1.0))

    def forward(self, radius, direction):
        weights = self.response(radius, direction).softmax(dim=-1)
        radial_move = torch.einsum("bhtr,hr->bht", weights, self.delta_rho)
        directional_move = torch.einsum("bhtr,hrd->bhtd", weights, self.delta_direction)
        radius = radius + self.gate * radial_move.unsqueeze(-1)
        direction = F.normalize(direction + self.gate * directional_move, dim=-1, eps=1e-8)
        return radius, direction


class RayAddressing(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.sqrt_dim = math.sqrt(config.head_dim)
        self.transport = RayTransport(config)
        self.memory_response = RayResponse(config)

    def forward(self, vector):
        radius = vector.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        direction = vector / radius
        radius = radius / self.sqrt_dim - 1
        radius, direction = self.transport(radius, direction)
        return self.memory_response(radius, direction).float().softmax(dim=-1)
