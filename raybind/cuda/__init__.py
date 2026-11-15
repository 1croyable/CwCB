from functools import cache
from importlib.util import find_spec

import torch


@cache
def _supports_cuda(device):
    return (
        torch.version.cuda is not None
        and find_spec("triton") is not None
        and torch.cuda.get_device_capability(device)[0] >= 8
    )


def cuda_scan(content, history, factors):
    """Run the RayBind recurrence on CUDA tensors."""
    if not content.is_cuda:
        raise ValueError("cuda_scan expects CUDA tensors.")

    from .ops import compact_recurrent

    with torch.cuda.device(content.device):
        return compact_recurrent(
            0.05,
            content,
            history,
            *factors,
            chunk_size=512,
            tile=2,
        )


__all__ = ["cuda_scan"]
