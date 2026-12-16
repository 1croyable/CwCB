import math

import torch
from torch import nn
from torch.nn import functional as F


def unitary_circular_bind(x: torch.Tensor, z: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
    if (
        x.ndim != 4
        or z.ndim != 4
        or code.ndim != 4
        or x.shape[:3] != z.shape[:3]
        or x.shape[-1] < 4
        or x.shape[-1] % 2
        or x.shape[1] != code.shape[0]
        or z.shape[-1] != code.shape[-2]
        or code.shape[-1] != x.shape[-1] // 2 - 1
        or min(code.shape) < 1
    ):
        raise ValueError("Expected x [B,H,T,K], z [B,H,T,r], code [H,C,r,K/2-1], even K >= 4.")

    if x.device != z.device or x.device != code.device:
        raise ValueError("All inputs must be on the same device.")
    if not all(t.is_floating_point() for t in (x, z, code)):
        raise TypeError("Expected real floating point inputs.")

    dtype = torch.float64 if torch.float64 in (x.dtype, z.dtype, code.dtype) else torch.float32

    with torch.autocast(device_type=x.device.type, enabled=False):
        phase = math.pi * torch.einsum("bhtr,hcrf->bhtcf", z.to(dtype), code.to(dtype))
        phase = F.pad(phase, (1, 1))  # Keep DC and Nyquist unchanged.
        rotation = torch.polar(torch.ones_like(phase), phase)

        spectrum = torch.fft.rfft(x.to(dtype), dim=-1).unsqueeze(-2)
        return torch.fft.irfft(spectrum * rotation, n=x.shape[-1], dim=-1)


class UnitaryCircularBinding(nn.Module):

    def __init__(
        self,
        heads: int,
        channels: int,
        key_width: int,
        rank: int = 8,
        *,
        zero_init: bool = True,
        device=None,
        dtype=None
    ):
        super().__init__()
        if min(heads, channels, rank) < 1 or key_width < 4 or key_width % 2:
            raise ValueError("Use positive heads, channels and rank, and even key_width >= 4.")

        code = torch.empty(heads, channels, rank, key_width // 2 - 1, device=device, dtype=dtype)
        if zero_init:
            nn.init.zeros_(code)
        else:
            nn.init.normal_(code, std=0.02)

        self.code = nn.Parameter(code)

    def forward(self, x: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        return unitary_circular_bind(x, coordinates, self.code)
