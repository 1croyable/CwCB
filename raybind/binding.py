import math

import torch
from torch import nn


class SphericalBinding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim = config.binding_dim
        self.radius_cap = 0.9 * math.pi
        scale = torch.logspace(math.log10(0.02), math.log10(0.20), config.heads)
        self.phase_scale = nn.Parameter(scale[:, None].repeat(1, config.head_dim))
        self.register_buffer("channels", torch.arange(config.head_dim), persistent=False)

    def forward(self, vectors):
        scaled = vectors.float() * self.phase_scale.float()[None, :, None]
        coordinates = [math.pi * scaled.tanh()]
        for shift in range(1, self.dim - 1):
            sign = 1 - 2 * ((self.channels + shift) % 2)
            shifted = scaled.roll(shift, dims=-1) * sign
            coordinates.append(math.pi * shifted.tanh())
        tangent = torch.stack(coordinates, dim=-2)
        length = tangent.square().sum(dim=-2, keepdim=True).clamp_min(1e-20).sqrt()
        angle = self.radius_cap * (length / self.radius_cap).tanh()
        capped = tangent * (angle / length)
        # The forward limit at zero is unchanged, with a finite derivative.
        radius = capped.square().sum(dim=-2, keepdim=True).clamp_min(1e-24).sqrt()
        return torch.cat((radius.cos(), torch.sinc(radius / math.pi) * capped), dim=-2)
