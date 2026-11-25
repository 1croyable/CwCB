from functools import cache

import torch

from .native_cuda import _compiler


@cache
def supports_cuda(device):
    if torch.version.cuda is None or torch.cuda.get_device_capability(device)[0] < 8:
        return False
    try:
        _compiler()
    except OSError:
        return False
    return True
