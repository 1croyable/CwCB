from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["CircularBinding", "circular_bind"]


def _reference(x, z, code, normalize):
    spectrum = torch.fft.rfft(code.float(), dim=-1)
    gain = 1 + torch.einsum("bhtr,hcrf->bhtcf", z.float().to(spectrum.dtype), spectrum)
    bound = torch.fft.irfft(
        torch.fft.rfft(x.float(), dim=-1)[..., None, :] * gain, n=x.shape[-1], dim=-1
    )
    return F.normalize(bound, dim=-1, eps=1e-6) if normalize else bound


def circular_bind(
    x: torch.Tensor,
    z: torch.Tensor,
    code: torch.Tensor,
    *,
    normalize: bool = True,
    backend: str = "auto",
) -> torch.Tensor:
    if backend not in ("auto", "cuda", "torch"):
        raise ValueError(f"Unknown circular binding backend: {backend!r}")

    if (
        x.ndim != 4
        or z.ndim != 4
        or code.ndim != 4
        or x.shape[:3] != z.shape[:3]
        or x.shape[1] != code.shape[0]
        or x.shape[-1] != code.shape[-1]
        or z.shape[-1] != code.shape[-2]
    ):
        raise ValueError("Expected x [B,H,T,K], z [B,H,T,rank], and code [H,C,rank,K].")

    if x.device != z.device or x.device != code.device:
        raise ValueError("Circular binding inputs must be on the same device.")

    if x.is_cuda and backend != "torch":
        from .cuda.binding import cuda_bind, supports_binding

        if supports_binding(x, code):
            try:
                return cuda_bind(x, z, code, normalize)
            except OSError:
                if backend == "cuda":
                    raise

    if backend == "cuda":
        raise ValueError(
            "CUDA binding requires nonempty CUDA inputs, width 16/32/64/128, and rank 1–32."
        )

    return _reference(x, z, code, normalize)


class CircularBinding(nn.Module):

    def __init__(
        self,
        heads: int,
        channels: int,
        key_width: int,
        rank: int = 8,
        *,
        zero_init: bool = True,
        normalize: bool = True,
        backend: str = "auto",
        device=None,
        dtype=None,
    ):
        super().__init__()
        if min(heads, channels, key_width, rank) < 1:
            raise ValueError("heads, channels, key_width and rank must be positive.")
        if backend not in ("auto", "cuda", "torch"):
            raise ValueError(f"Unknown circular binding backend: {backend!r}")

        self.backend = backend
        self.normalize = normalize

        code = torch.empty(heads, channels, rank, key_width, device=device, dtype=dtype)
        if zero_init:
            nn.init.zeros_(code)
        else:
            nn.init.normal_(code, std=0.02)

        self.code = nn.Parameter(code)

    def forward(self, x: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        return circular_bind(
            x, coordinates, self.code, normalize=self.normalize, backend=self.backend
        )
