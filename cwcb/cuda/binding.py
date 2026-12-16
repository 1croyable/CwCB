import ctypes as ct
from functools import cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from .native_cuda import _check, _compile, _driver
from .spectral import basis, code_basis


THREADS = 128
WIDTHS = (16, 32, 64, 128)


def supports_binding(x, code):
    return x.is_cuda and x.shape[-1] in WIDTHS and 1 <= code.shape[-2] <= 32 and x.numel() > 0


@cache
def kernels(device, width, rank):
    prefix = f"#define KDIM {width}\n#define RANK {rank}\n".encode()
    source = Path(__file__).with_name("binding.cu")
    binary = ct.create_string_buffer(
        _compile(source, torch.cuda.get_device_capability(device), prefix)
    )

    driver = _driver()
    _check(driver.cuInit(0))

    module, forward, backward = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    _check(driver.cuModuleLoadData(ct.byref(module), binary))
    _check(driver.cuModuleGetFunction(ct.byref(forward), module, b"cwcb_bind_forward"))
    _check(driver.cuModuleGetFunction(ct.byref(backward), module, b"cwcb_bind_backward"))

    return module, forward, backward


def launch(kernel, tensors, shape, blocks):
    args = [ct.c_void_p(t.data_ptr() if t is not None else 0) for t in tensors]
    args.extend(ct.c_int(d) for d in shape)
    ptr = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))

    stream = torch.cuda.current_stream().cuda_stream
    _check(_driver().cuLaunchKernel(kernel, blocks, 1, 1, THREADS, 1, 1, 0, stream, ptr, None))


def _channel_groups(channels, width):
    block_size = THREADS // min(width // 2, 32)
    return (channels + block_size - 1) // block_size


def _forward(x, z, code, normalize, training):
    batch, heads, steps, width = x.shape
    channels, rank = code.shape[1:3]
    shape = batch, heads, steps, channels

    bound = x.new_empty((*shape, width))
    inv = x.new_empty(shape) if training else None
    groups = _channel_groups(channels, width)

    with torch.cuda.device(x.device):
        launch(
            kernels(x.device, width, rank)[1],
            (x, z, code, bound, inv),
            (heads, steps, channels, batch, int(normalize)),
            batch * heads * steps * groups,
        )

    return bound, inv


class BindSpectrum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z, code, normalize):
        bound, inv = _forward(x, z, code, normalize, training=True)
        ctx.save_for_backward(x, z, code, bound, inv)
        return bound

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, z, code, bound, inv = ctx.saved_tensors
        batch, heads, steps, width = x.shape
        channels, rank = code.shape[1:3]
        groups = _channel_groups(channels, width)

        dx_parts = x.new_zeros((groups, *x.shape))
        d_gain = x.new_empty((heads, batch * steps, channels * width))

        with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
            launch(
                kernels(x.device, width, rank)[2],
                (x, z, code, bound, dy.contiguous(), inv, dx_parts, d_gain),
                (heads, steps, channels, batch),
                batch * heads * steps * groups,
            )

            dx = dx_parts.sum(0) if ctx.needs_input_grad[0] else None

            dz = None
            if ctx.needs_input_grad[1]:
                by_rank = code.transpose(1, 2).reshape(heads, rank, channels * width)
                dz = (
                    (d_gain @ by_rank.transpose(-1, -2))
                    .reshape(heads, batch, steps, rank)
                    .transpose(0, 1)
                )

            du = None
            if ctx.needs_input_grad[2]:
                coordinates = z.transpose(0, 1).reshape(heads, batch * steps, rank)
                du = (
                    (coordinates.transpose(-1, -2) @ d_gain)
                    .reshape(heads, rank, channels, width)
                    .transpose(1, 2)
                )

        return dx, dz, du, None


def cuda_bind(x, z, code, normalize):
    width = x.shape[-1]
    with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
        transform = basis(x.device, width)
        k = (x.float() @ transform.T).contiguous()
        u = (code.float() @ code_basis(x.device, width).T).contiguous()
        z = z.float().contiguous()

        if torch.is_grad_enabled() and any(t.requires_grad for t in (k, z, u)):
            bound = BindSpectrum.apply(k, z, u, normalize)
        else:
            bound = _forward(k, z, u, normalize, training=False)[0]

        return bound @ transform
