"""Differentiable checkpointed RayBind recurrence. Inputs use [batch,head,time,...]."""

import os

import torch
import triton
from .kernels import forward_kernel, backward_kernel, factor_backward_kernel, prepare_editor_kernel


USE_NATIVE_CUDA = os.name == "nt"
REPLAY_INTERVAL = 6


def _grad_buffers(values, atomic):
    """One zero-fill launch for every shared reduction destination in a chunk."""
    count = sum(values[i].numel() for i in atomic)
    arena = values[0].new_zeros(count)
    result = []
    offset = 0
    for i, value in enumerate(values):
        if i in atomic:
            result.append(arena[offset : offset + value.numel()].view_as(value))
            offset += value.numel()
        else:
            result.append(torch.empty_like(value))
    return result


def forward_chunk(epsilon, values, store=False, tile=4):
    M, H, q, p, r, alpha, beta, nu, theta, label, query_label, gain = [
        x.contiguous() for x in values
    ]
    batch, heads, time, channels, n = q.shape
    if time == 0:
        raise ValueError("A recurrent chunk must contain at least one token")
    y = q.new_empty(batch, heads, time, channels)
    mf = torch.empty_like(M)
    hf = torch.empty_like(H)
    sm = torch.empty_like(q) if store else M
    sh = q.new_empty(*q.shape, 2) if store else H
    forward_kernel[(batch * heads, triton.cdiv(channels, tile))](
        M,
        H,
        q,
        p,
        r,
        alpha,
        beta,
        nu,
        theta,
        label,
        query_label,
        gain,
        y,
        mf,
        hf,
        sm,
        sh,
        M,
        M,
        M,
        M,
        M,
        M,
        M,
        time,
        channels,
        n,
        heads,
        triton.next_power_of_2(n),
        tile,
        float(epsilon),
        store,
        False,
        1,
        1,
        triton.next_power_of_2(time),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return (y, mf, hf), (sm, sh)


def backward_chunk(epsilon, values, cotangents, tile=4):
    values = tuple(x.contiguous() for x in values)
    M, H, q, p, r, alpha, beta, nu, theta, label, query_label, gain = values
    batch, heads, time, channels, n = q.shape
    _, (sm, sh) = forward_chunk(epsilon, values, store=True, tile=tile)
    gy, gm, gh = (x.contiguous() for x in cotangents)
    # Shared head controls use reductions across independently scheduled tiles.
    grads = _grad_buffers(values, (5, 6, 8, 9, 10, 11))
    gmi, ghi, gq, gp, gr, ga, gb, gn, gt, gl, glq, gg = grads
    backward_kernel[(batch * heads, triton.cdiv(channels, tile))](
        sm,
        sh,
        q,
        p,
        r,
        alpha,
        beta,
        nu,
        theta,
        label,
        query_label,
        gain,
        gy,
        gm,
        gh,
        gq,
        gp,
        gr,
        ga,
        gb,
        gn,
        gt,
        gl,
        glq,
        gg,
        gmi,
        ghi,
        M,
        M,
        M,
        M,
        M,
        M,
        M,
        M,
        M,
        M,
        M,
        M,
        M,
        M,
        M,
        time,
        channels,
        n,
        heads,
        triton.next_power_of_2(n),
        tile,
        float(epsilon),
        False,
        1,
        1,
        False,
        triton.next_power_of_2(time),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return tuple(grads)


def expand_factors(
    address, code, previous_address, previous_code, read_address, read_code, transform
):
    """Only used by the independent oracle and bounded backward replay."""
    q = (address[..., None, :, None] * code[..., :, None, :]).flatten(-2)
    previous = (previous_address[..., None, :, None] * previous_code[..., :, None, :]).flatten(-2)
    raw = previous + torch.einsum("xhtnj,xhtcj->xhtcn", transform, code)
    norm = raw.norm(dim=-1, keepdim=True)
    p = torch.where(norm > 1e-7, raw / norm.clamp_min(1e-7), previous)
    read = (read_address[..., None, :, None] * read_code[..., :, None, :]).flatten(-2)
    return q, p, read


def _prepare_editor(values):
    a, ck, pa, pc, transform = values[2], values[3], values[4], values[5], values[8]
    b, h, t, c, binding = ck.shape
    n = values[0].shape[-1]
    if not USE_NATIVE_CUDA or n != 64 or binding != 8 or a.shape[-1] != 8:
        return None
    editor = ck.new_empty(b, h, t, c, n)
    norm = ck.new_empty(b, h, t, c)
    kappa = ck.new_empty(b, h, t)
    prepare_editor_kernel[(b * h * t,)](
        ck,
        pa,
        pc,
        transform,
        editor,
        norm,
        values[10],
        kappa,
        c,
        n,
        binding,
        a.shape[-1],
        triton.next_power_of_2(max(32, c)),
        triton.next_power_of_2(n),
        16,
        "tf32x3",
        t,
        pc.ndim == 4,
        num_warps=4,
    )
    return editor, norm, kappa


def forward_compact_chunk(
    epsilon,
    values,
    tile=4,
    store=False,
    prepared=None,
    inline_editor=False,
    lanes_override=None,
):
    values = tuple(x.contiguous() for x in values)
    M, H, a, ck, pa, pc, ra, cq, transform, alpha, beta, nu, theta, label, query_label, gain = (
        values
    )
    batch, heads, time, channels, binding = ck.shape
    n = M.shape[-1]
    rays = a.shape[-1]
    y = M.new_empty(batch, heads, time, channels)
    mf = torch.empty_like(M)
    hf = torch.empty_like(H)
    sm = M.new_empty(batch, heads, time, channels, n) if store else M
    sh = M.new_empty(batch, heads, time, channels, n, 2) if store else H
    if USE_NATIVE_CUDA and n == 64 and rays == 8 and binding == 8:
        from .native_cuda import forward as native_forward

        if prepared is None and not inline_editor:
            prepared = _prepare_editor(values)
        native_forward(
            (
                M,
                H,
                a,
                ck,
                pa,
                pc,
                ra,
                cq,
                transform,
                alpha,
                beta,
                nu,
                theta,
                label,
                query_label,
                gain,
            ),
            (y, mf, hf),
            (sm, sh),
            epsilon,
            store,
            prepared,
            lanes_override=lanes_override,
        )
        if store:
            return (y, mf, hf), (sm, sh)
        return y, mf, hf
    forward_kernel[(batch * heads, triton.cdiv(channels, tile))](
        M,
        H,
        M,
        M,
        M,
        alpha,
        beta,
        nu,
        theta,
        label,
        query_label,
        gain,
        y,
        mf,
        hf,
        sm,
        sh,
        a,
        ck,
        pa,
        pc,
        ra,
        cq,
        transform,
        time,
        channels,
        n,
        heads,
        triton.next_power_of_2(n),
        tile,
        float(epsilon),
        store,
        True,
        rays,
        binding,
        triton.next_power_of_2(time),
        num_warps=1,
        enable_fp_fusion=False,
    )
    if store:
        return (y, mf, hf), (sm, sh)
    return y, mf, hf


def backward_compact_chunk(epsilon, values, cotangents, tile=4):
    values = tuple(v.contiguous() for v in values)
    M, H, a, ck, pa, pc, ra, cq, transform, alpha, beta, nu, theta, label, query_label, gain = (
        values
    )
    batch, heads, time, channels, binding = ck.shape
    n = M.shape[-1]
    rays = a.shape[-1]
    prepared = _prepare_editor(values) if USE_NATIVE_CUDA else None
    _, (sm, sh) = forward_compact_chunk(epsilon, values, tile, store=True, prepared=prepared)
    gy, gm, gh = (v.contiguous() for v in cotangents)
    defer = channels <= 128 and n <= 128 and binding <= 16
    grads = _grad_buffers(
        values, (2, 4, 6, 9, 10, 12, 13, 14, 15) if defer else (2, 4, 6, 8, 9, 10, 12, 13, 14, 15)
    )
    graw = M.new_empty(batch, heads, time, channels, n) if defer else M
    gmi, ghi, gaa, gcc, gpa, gpc, gra, gcq, gtr, gal, gb, gnu, gt, gl, glq, gg = grads
    if USE_NATIVE_CUDA and n == 64 and rays == 8 and binding == 8 and defer:
        from .native_cuda import backward as native_backward

        native_backward(
            values, (sm, sh), (gy, gm, gh), grads, graw, epsilon, prepared
        )
    else:
        backward_kernel[(batch * heads, triton.cdiv(channels, tile))](
            sm,
            sh,
            M,
            M,
            M,
            alpha,
            beta,
            nu,
            theta,
            label,
            query_label,
            gain,
            gy,
            gm,
            gh,
            M,
            M,
            M,
            gal,
            gb,
            gnu,
            gt,
            gl,
            glq,
            gg,
            gmi,
            ghi,
            a,
            ck,
            pa,
            pc,
            ra,
            cq,
            transform,
            gaa,
            gcc,
            gpa,
            gpc,
            gra,
            gcq,
            gtr,
            graw,
            time,
            channels,
            n,
            heads,
            triton.next_power_of_2(n),
            tile,
            float(epsilon),
            True,
            rays,
            binding,
            defer,
            triton.next_power_of_2(time),
            num_warps=1,
            enable_fp_fusion=False,
        )
    if defer:
        factor_backward_kernel[(batch * heads * time,)](
            graw,
            ck,
            transform,
            gcc,
            gtr,
            channels,
            n,
            binding,
            triton.next_power_of_2(max(32, channels)),
            triton.next_power_of_2(max(32, n)),
            triton.next_power_of_2(max(16, binding)),
            "ieee",
            num_warps=4,
            enable_fp_fusion=False,
        )
    return tuple(grads)


class _Compact(torch.autograd.Function):
    @staticmethod
    def forward(ctx, epsilon, chunk_size, tile, *values):
        (
            M,
            H,
            a,
            ck,
            pa,
            pc,
            ra,
            cq,
            transform,
            alpha,
            beta,
            nu,
            theta,
            label,
            query_label,
            gain,
        ) = values
        batch, heads, time, channels, binding = ck.shape
        n = a.shape[-1] * binding
        if (
            time < 1
            or n > 256
            or M.shape != (batch, heads, channels, n)
            or H.shape != (*M.shape, 2)
        ):
            raise ValueError("Invalid compact RayBind state/identity shape")
        if not M.is_cuda or any(v.dtype != torch.float32 or v.device != M.device for v in values):
            raise ValueError("All compact recurrent inputs must be FP32 on the same CUDA device")
        if (
            pc.shape != ck.shape
            or cq.shape != ck.shape
            or pa.shape != a.shape
            or ra.shape != a.shape
        ):
            raise ValueError("Invalid compact address or binding shape")
        if transform.shape != (batch, heads, time, n, binding):
            raise ValueError("Expected shared dense-W contraction [batch,head,time,N,binding]")
        if any(v.shape != (batch, heads, time) for v in (alpha, beta, theta)) or nu.shape != (
            batch,
            heads,
            time,
            channels,
        ):
            raise ValueError("Invalid compact controls")
        if (
            label.shape != (batch, heads, time, 2)
            or query_label.shape != label.shape
            or gain.shape != (heads,)
        ):
            raise ValueError("Expected canonical two-slot identity labels")
        outputs = []
        bounds = []
        for start in range(0, time, chunk_size):
            bounds.extend((M, H))
            local = (
                (M, H)
                + tuple(v[:, :, start : start + chunk_size].contiguous() for v in values[2:15])
                + (gain,)
            )
            y, M, H = forward_compact_chunk(epsilon, local, tile)
            outputs.append(y)
        ctx.save_for_backward(*values, *bounds)
        ctx.epsilon = epsilon
        ctx.chunk_size = chunk_size
        ctx.tile = tile
        return torch.cat(outputs, 2), M, H

    @staticmethod
    def backward(ctx, gy, gm, gh):
        saved = ctx.saved_tensors
        values = saved[:16]
        bounds = saved[16:]
        M, H = values[:2]
        time = values[2].shape[2]
        if gy is None:
            gy = M.new_zeros(*values[3].shape[:-1])
        if gm is None:
            gm = torch.zeros_like(M)
        if gh is None:
            gh = torch.zeros_like(H)
        grads = [torch.empty_like(v) for v in values]
        grads[15].zero_()
        starts = list(range(0, time, ctx.chunk_size))
        for block in range(len(starts) - 1, -1, -1):
            start = starts[block]
            stop = min(time, start + ctx.chunk_size)
            rays = values[2].shape[-1]
            binding = values[3].shape[-1]
            if rays & (rays - 1) == 0 and binding & (binding - 1) == 0:
                local = (
                    tuple(bounds[2 * block : 2 * block + 2])
                    + tuple(v[:, :, start:stop].contiguous() for v in values[2:15])
                    + (values[15],)
                )
                row = backward_compact_chunk(
                    ctx.epsilon, local, (gy[:, :, start:stop].contiguous(), gm, gh), ctx.tile
                )
                gm, gh = row[:2]
                for i in range(2, 15):
                    grads[i][:, :, start:stop] = row[i]
                grads[15].add_(row[15])
                continue
            with torch.enable_grad():
                factors = tuple(
                    v[:, :, start:stop].detach().contiguous().requires_grad_() for v in values[2:9]
                )
                q, p, r = expand_factors(*factors)
            local = (
                tuple(bounds[2 * block : 2 * block + 2])
                + (q.detach(), p.detach(), r.detach())
                + tuple(v[:, :, start:stop].contiguous() for v in values[9:15])
                + (values[15],)
            )
            row = backward_chunk(
                ctx.epsilon, local, (gy[:, :, start:stop].contiguous(), gm, gh), ctx.tile
            )
            gm, gh = row[:2]
            with torch.enable_grad():
                gf = torch.autograd.grad((q, p, r), factors, row[2:5])
            for i, g in enumerate(gf, 2):
                grads[i][:, :, start:stop] = g
            for i in range(9, 15):
                grads[i][:, :, start:stop] = row[i - 4]
            grads[15].add_(row[11])
        grads[0] = gm
        grads[1] = gh
        return (None, None, None) + tuple(grads)


def compact_recurrent(epsilon, *values, chunk_size, tile):
    content, history, address, binding = values[:4]
    if (
        USE_NATIVE_CUDA
        and content.shape[-1] == 64
        and address.shape[-1] == binding.shape[-1] == 8
        and binding.shape[-2] <= 128
    ):
        if torch.is_grad_enabled():
            return _ReversibleCompact.apply(epsilon, *values)
        batch, heads, time, channels, _ = binding.shape
        if any(v.dtype != torch.float32 or v.device != content.device for v in values):
            raise ValueError("Native inference expects FP32 tensors on the same CUDA device")
        if (
            content.shape != (batch, heads, channels, 64)
            or history.shape != (*content.shape, 2)
            or time < 1
        ):
            raise ValueError("Invalid native inference state shape")
        if values[5].ndim == 4 and values[5].shape != (batch, heads, channels, 8):
            raise ValueError("Invalid native inference previous-code seed")
        lanes = 32 if batch * heads * channels <= 128 else None
        return forward_compact_chunk(
            epsilon, values, tile, inline_editor=time == 1, lanes_override=lanes
        )

    steps = address.shape[2]
    if (
        address.shape[-1].bit_count() == 1
        and binding.shape[-1].bit_count() == 1
        and steps > chunk_size
        and steps % chunk_size == 0
    ):
        return _PackedCompact.apply(epsilon, chunk_size, tile, *values)
    return _Compact.apply(epsilon, chunk_size, tile, *values)


def reversible_forward(epsilon, values):
    from .native_cuda import forward

    values = tuple(v.contiguous() for v in values)
    m, h = values[:2]
    b, heads, t, c, _ = values[3].shape
    if not m.is_cuda or any(v.dtype != torch.float32 or v.device != m.device for v in values):
        raise ValueError("Reversible recurrent inputs must be FP32 tensors on the same CUDA device")
    if m.shape != (b, heads, c, 64) or h.shape != (*m.shape, 2) or t < 1:
        raise ValueError("Invalid reversible two-slot RayBind state shape")
    if values[5].ndim == 4 and values[5].shape != (b, heads, c, 8):
        raise ValueError("Implicit previous-code seed must have shape [batch,head,channel,8]")
    interval = REPLAY_INTERVAL
    count = triton.cdiv(t, interval)
    sm = m.new_empty(b, heads, count + 1, c, 64)
    sh = m.new_empty(b, heads, count + 1, c, 64, 2)
    cache = m.new_empty(b, heads, t, c, 8)
    flags = m.new_empty(b, heads, count, c)
    y = m.new_empty(b, heads, t, c)
    mf = torch.empty_like(m)
    hf = torch.empty_like(h)
    prepared = _prepare_editor(values)
    if prepared is None:
        raise ValueError("Native replay requires eight rays and eight binding coordinates")
    forward(
        values,
        (y, mf, hf),
        (sm, sh),
        epsilon,
        2,
        prepared,
        (cache, flags, interval),
    )
    return (y, mf, hf), (values, sm, sh, cache, flags, interval)


class _ReversibleCompact(torch.autograd.Function):
    @staticmethod
    def forward(ctx, epsilon, *values):
        outputs, (values, sm, sh, cache, flags, interval) = reversible_forward(epsilon, values)
        ctx.save_for_backward(*values, sm, sh, cache, flags)
        ctx.epsilon = epsilon
        ctx.interval = interval
        return outputs

    @staticmethod
    def backward(ctx, gy, gm, gh):
        saved = ctx.saved_tensors
        values = saved[:16]
        sm, sh, cache, flags = saved[16:]
        grads = _reversible_backward(
            ctx.epsilon, ctx.interval, values, sm, sh, cache, flags, gy, gm, gh
        )
        return (None, *grads)


def _reversible_backward(epsilon, interval, values, sm, sh, cache, flags, gy, gm, gh):
    from .native_cuda import backward

    m, h = values[:2]
    b, heads, t, c, binding = values[3].shape
    if gy is None:
        gy = m.new_zeros(b, heads, t, c)
    if gm is None:
        gm = torch.zeros_like(m)
    if gh is None:
        gh = torch.zeros_like(h)
    prepared = _prepare_editor(values)
    grads = _grad_buffers(values, (2, 4, 6, 9, 10, 12, 13, 14, 15))
    graw = m.new_empty(b, heads, t, c, 64)
    backward(
        values,
        (sm, sh),
        tuple(v.contiguous() for v in (gy, gm, gh)),
        grads,
        graw,
        epsilon,
        prepared,
        (cache, flags, interval),
    )
    factor_backward_kernel[(b * heads * t,)](
        graw,
        values[3],
        values[8],
        grads[3],
        grads[8],
        c,
        64,
        binding,
        triton.next_power_of_2(max(32, c)),
        64,
        16,
        "ieee",
        num_warps=4,
        enable_fp_fusion=False,
    )
    return grads


def _pack(value, chunk):
    b, h, t, *tail = value.shape
    split = value.reshape(b, h, t // chunk, chunk, *tail)
    return split.permute(2, 0, 1, 3, *range(4, split.ndim)).contiguous()


def _unpack(value):
    k, b, h, t, *tail = value.shape
    return value.permute(1, 2, 0, 3, *range(4, value.ndim)).reshape(b, h, k * t, *tail)


class _PackedCompact(torch.autograd.Function):
    """Pack time blocks once per input and pass state gradients between blocks."""

    @staticmethod
    def forward(ctx, epsilon, chunk, tile, *values):
        M, H = values[:2]
        gain = values[15]
        packed = tuple(_pack(v, chunk) for v in values[2:15])
        outputs = []
        bounds = []
        for block in range(packed[0].shape[0]):
            bounds.extend((M, H))
            y, M, H = forward_compact_chunk(
                epsilon, (M, H) + tuple(v[block] for v in packed) + (gain,), tile
            )
            outputs.append(y)
        ctx.save_for_backward(values[0], values[1], gain, *packed, *bounds)
        ctx.epsilon = epsilon
        ctx.chunk = chunk
        ctx.tile = tile
        return torch.cat(outputs, 2), M, H

    @staticmethod
    def backward(ctx, gy, gm, gh):
        saved = ctx.saved_tensors
        M, H, gain = saved[:3]
        packed = saved[3:16]
        bounds = saved[16:]
        if gy is None:
            k, b, h, t, c, _ = packed[1].shape
            gy = M.new_zeros(b, h, k * t, c)
        if gm is None:
            gm = torch.zeros_like(M)
        if gh is None:
            gh = torch.zeros_like(H)
        grad_y = _pack(gy, ctx.chunk)
        gradients = [[] for _ in packed]
        ggain = torch.zeros_like(gain)
        for block in range(packed[0].shape[0] - 1, -1, -1):
            local = (
                tuple(bounds[2 * block : 2 * block + 2]) + tuple(v[block] for v in packed) + (gain,)
            )
            row = backward_compact_chunk(ctx.epsilon, local, (grad_y[block], gm, gh), ctx.tile)
            gm, gh = row[:2]
            for bucket, part in zip(gradients, row[2:15]):
                bucket.append(part)
            ggain.add_(row[15])
        gradients = tuple(_unpack(torch.stack(tuple(reversed(parts)))) for parts in gradients)
        return (None, None, None, gm, gh, *gradients, ggain)
