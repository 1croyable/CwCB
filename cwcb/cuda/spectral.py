from functools import cache

import torch


@cache
def basis(device, width=64):
    n = torch.arange(width, dtype=torch.float64)
    rows = [torch.full((width,), width**-0.5, dtype=torch.float64), (-1.0) ** n * width**-0.5]

    for f in range(1, width // 2):
        angle = 2 * torch.pi * f * n / width
        rows += [(2 / width) ** 0.5 * torch.cos(angle), -((2 / width) ** 0.5) * torch.sin(angle)]

    return torch.stack(rows).to(device=device, dtype=torch.float32)


@cache
def code_basis(device, width=64):
    transform = basis(device, width).clone()
    transform[:2] *= width**0.5
    transform[2:] *= (width / 2) ** 0.5
    return transform
