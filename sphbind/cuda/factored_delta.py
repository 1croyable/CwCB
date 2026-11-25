import ctypes as ct
from functools import cache
from pathlib import Path

import torch

from .native_cuda import _check, _compile, _driver, _launch

INTERVAL = 4


@cache
def kernels(device, address_dim, binding_dim):
    source = Path(__file__).with_suffix(".cu")
    prefix = f"#define ADDRESS_DIM {address_dim}\n#define BINDING_DIM {binding_dim}\n".encode()
    binary = ct.create_string_buffer(_compile(source, torch.cuda.get_device_capability(device), prefix))
    driver = _driver()
    _check(driver.cuInit(0))
    module, forward, backward = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    _check(driver.cuModuleLoadData(ct.byref(module), binary))
    _check(driver.cuModuleGetFunction(ct.byref(forward), module, b"factored_forward"))
    _check(driver.cuModuleGetFunction(ct.byref(backward), module, b"factored_backward"))
    return module, forward, backward


def forward(values, save):
    content, wa, wb, _, _, _, _, target = values
    batch, heads, steps, channels = target.shape
    with torch.cuda.device(content.device):
        results = torch.empty_like(target), torch.empty_like(content)
        slots = (steps + INTERVAL - 1) // INTERVAL
        saved = content.new_empty((batch, heads, slots, channels, content.size(-1))) if save else results[1]
        _launch(kernels(content.device, wa.size(-1), wb.size(-1))[1], (*values, *results, saved),
                (batch * heads, steps, channels, int(save)), batch * heads * channels)
    return results, saved


class FactoredScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *values):
        results, saved = forward(values, True)
        ctx.save_for_backward(*values, saved)
        ctx.set_materialize_grads(False)
        return results

    @staticmethod
    def backward(ctx, grad_output, grad_final):
        return backward(ctx.saved_tensors, grad_output, grad_final)


def backward(saved_tensors, grad_output, grad_final):
    content, wa, wb, ra, rb, alpha, beta, target, saved = saved_tensors
    batch, heads, steps, channels = target.shape
    gm, gwb, grb, gt = (torch.empty_like(t) for t in (content, wb, rb, target))
    address_dim = wa.size(-1)
    parts = content.new_empty((batch, heads, steps, channels, 2 * address_dim + 2))
    gy = torch.zeros_like(target) if grad_output is None else grad_output.contiguous()
    gf = torch.zeros_like(content) if grad_final is None else grad_final.contiguous()
    with torch.cuda.device(content.device):
        _launch(kernels(content.device, wa.size(-1), wb.size(-1))[2],
                (wa, wb, ra, rb, alpha, beta, target, saved, gy, gf, gm, gwb, grb, gt, parts),
                (batch * heads, steps, channels), batch * heads * channels)
    gwa, gra, ga, gb = parts.sum(dim=-2).split((address_dim, address_dim, 1, 1), dim=-1)
    return gm, gwa, gwb, gra, grb, ga.squeeze(-1), gb.squeeze(-1), gt


def scan(content, wa, wb, ra, rb, alpha, beta, target):
    batch, heads, steps, channels = target.shape
    token = (batch, heads, steps)
    address_dim, binding_dim = wa.size(-1), wb.size(-1)
    if (min(address_dim, binding_dim) < 1 or
            content.shape != (batch, heads, channels, address_dim * binding_dim) or
            wa.shape != (*token, address_dim) or ra.shape != wa.shape or
            wb.shape != (*token, channels, binding_dim) or rb.shape != wb.shape or
            alpha.shape != token or beta.shape != token or min(target.shape) == 0):
        raise ValueError("Invalid factored Delta state or input dimensions.")
    values = content, wa, wb, ra, rb, alpha, beta, target
    if not content.is_cuda or any(v.device != content.device or v.dtype != torch.float32 for v in values):
        raise ValueError("Factored Delta requires FP32 tensors on one CUDA device.")
    values = tuple(v.contiguous() for v in values)
    if torch.is_grad_enabled() and any(v.requires_grad for v in values):
        return FactoredScan.apply(*values)
    return forward(values, False)[0]
