"""Persistent RayBind forward and analytic reverse-mode CUDA kernels via Triton."""

import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as lib


@triton.jit
def _phi_scalar(x):
    small = tl.abs(x) < (0.25 if x.dtype == tl.float32 else 1.0e-3)
    safe = tl.where(small, 1.0, x)
    ex = lib.exp(safe)
    direct = lib.expm1(safe) / safe
    derivative = (ex - direct) / safe
    series = 1.0 + x * (
        0.5 + x * (1.0 / 6 + x * (1.0 / 24 + x * (1.0 / 120 + x * (1.0 / 720 + x / 5040))))
    )
    ds = 0.5 + x * (1.0 / 3 + x * (1.0 / 8 + x * (1.0 / 30 + x * (1.0 / 144 + x / 840))))
    return tl.where(small, series, direct), tl.where(small, ds, derivative)


@triton.jit
def _moments_reference(mu):
    # I_j(mu) = integral_0^1 s^j exp(mu*s) ds. Stable Taylor evaluation near 0;
    # recurrence is well-conditioned for the remaining dissipative mu <= 0.
    near = tl.abs(mu) < 2.0
    x = tl.where(near, mu, 0.0)
    term = tl.full(mu.shape, 1.0, mu.dtype)
    i0 = term
    i1 = term * 0.5
    i2 = term / 3.0
    i3 = term * 0.25
    i4 = term * 0.2
    i5 = term / 6.0
    i6 = term / 7.0
    i7 = term * 0.125
    for j in tl.static_range(1, 16 if mu.dtype == tl.float32 else 24):
        term = term * x / j
        i0 += term / (j + 1)
        i1 += term / (j + 2)
        i2 += term / (j + 3)
        i3 += term / (j + 4)
        i4 += term / (j + 5)
        i5 += term / (j + 6)
        i6 += term / (j + 7)
        i7 += term / (j + 8)
    safe = tl.where(near, -2.0, mu)
    em = lib.exp(safe)
    r0 = lib.expm1(safe) / safe
    r1 = (em - r0) / safe
    r2 = (em - 2.0 * r1) / safe
    r3 = (em - 3.0 * r2) / safe
    r4 = (em - 4.0 * r3) / safe
    r5 = (em - 5.0 * r4) / safe
    r6 = (em - 6.0 * r5) / safe
    r7 = (em - 7.0 * r6) / safe
    return (
        tl.where(near, i0, r0),
        tl.where(near, i1, r1),
        tl.where(near, i2, r2),
        tl.where(near, i3, r3),
        tl.where(near, i4, r4),
        tl.where(near, i5, r5),
        tl.where(near, i6, r6),
        tl.where(near, i7, r7),
    )


@triton.jit
def _moments_horner(mu, K: tl.constexpr):
    inv: tl.constexpr = (
        1.0,
        1.0,
        0.5,
        1.0 / 6,
        1.0 / 24,
        1.0 / 120,
        1.0 / 720,
        1.0 / 5040,
        1.0 / 40320,
        1.0 / 362880,
        1.0 / 3628800,
        1.0 / 39916800,
        1.0 / 479001600,
        1.0 / 6227020800,
        1.0 / 87178291200,
        1.0 / 1307674368000,
    )
    i0 = tl.full(mu.shape, 0.0, tl.float32)
    i1 = tl.full(mu.shape, 0.0, tl.float32)
    i2 = tl.full(mu.shape, 0.0, tl.float32)
    i3 = tl.full(mu.shape, 0.0, tl.float32)
    i4 = tl.full(mu.shape, 0.0, tl.float32)
    i5 = tl.full(mu.shape, 0.0, tl.float32)
    i6 = tl.full(mu.shape, 0.0, tl.float32)
    i7 = tl.full(mu.shape, 0.0, tl.float32)
    for n in tl.static_range(K - 1, -1, -1):
        i0 = tl.fma(mu, i0, inv[n] / (n + 1))
        i1 = tl.fma(mu, i1, inv[n] / (n + 2))
        i2 = tl.fma(mu, i2, inv[n] / (n + 3))
        i3 = tl.fma(mu, i3, inv[n] / (n + 4))
        i4 = tl.fma(mu, i4, inv[n] / (n + 5))
        i5 = tl.fma(mu, i5, inv[n] / (n + 6))
        i6 = tl.fma(mu, i6, inv[n] / (n + 7))
        i7 = tl.fma(mu, i7, inv[n] / (n + 8))
    return i0, i1, i2, i3, i4, i5, i6, i7


@triton.jit
def _moments(mu):
    if mu.dtype == tl.float32:
        if tl.max(tl.abs(mu), 0) < 0.25:
            i0, i1, i2, i3, i4, i5, i6, i7 = _moments_horner(mu, 8)
        else:
            i0, i1, i2, i3, i4, i5, i6, i7 = _moments_horner(mu, 16)
    else:
        i0, i1, i2, i3, i4, i5, i6, i7 = _moments_reference(mu)
    return i0, i1, i2, i3, i4, i5, i6, i7


@triton.jit
def _phi_real(mu, disc):
    root = lib.sqrt(tl.maximum(disc, 1.0e-12))
    fp, dp = _phi_scalar(mu + root)
    fm, dm = _phi_scalar(mu - root)
    ar = (fp + fm) * 0.5
    br = (fp - fm) / (2.0 * root)
    amr = (dp + dm) * 0.5
    bmr = (dp - dm) / (2.0 * root)
    return ar, br, amr, bmr


@triton.jit
def _phi_imag(mu, disc):
    omega = lib.sqrt(tl.maximum(-disc, 1.0e-12))
    sine = lib.sin(omega)
    cosine = lib.cos(omega)
    ex = lib.exp(mu)
    # exp(mu)*cos(omega)-1 without cancellation.
    difference = lib.expm1(mu) * cosine - 2.0 * lib.sin(0.5 * omega) * lib.sin(0.5 * omega)
    denominator = tl.maximum(mu * mu + omega * omega, 1.0e-24)
    ai = (mu * difference + omega * ex * sine) / denominator
    bi = (mu * ex * sine / omega - difference) / denominator
    ami = (mu * (ex * cosine - ai) + omega * (ex * sine - omega * bi)) / denominator
    bmi = (mu * (ex * sine / omega - bi) - (ex * cosine - ai)) / denominator
    return ai, bi, ami, bmi


@triton.jit
def phi_pair(mu0, disc0, DERIVATIVE: tl.constexpr, SCALAR_FP32: tl.constexpr):
    DTYPE: tl.constexpr = tl.float32 if SCALAR_FP32 else tl.float64
    mu = mu0.to(DTYPE)
    disc = disc0.to(DTYPE)
    repeated = tl.abs(disc) < (0.01 if SCALAR_FP32 else 1.0e-5)
    positive = disc >= 0.0
    a = tl.full(mu.shape, 0.0, DTYPE)
    b = tl.full(mu.shape, 0.0, DTYPE)
    am = tl.full(mu.shape, 0.0, DTYPE)
    bm = tl.full(mu.shape, 0.0, DTYPE)
    # Branch once for the whole channel tile. Unlike eager where/select, an
    # all-real tile executes no FP64 trigonometry; an all-imaginary tile executes
    # no real-root phi pair. A repeated-root tile skips both ordinary formulas.
    if tl.sum((positive & ~repeated).to(tl.int32), 0) > 0:
        a, b, am, bm = _phi_real(mu, disc)
    if tl.sum((~positive & ~repeated).to(tl.int32), 0) > 0:
        ai, bi, ami, bmi = _phi_imag(mu, disc)
        a = tl.where(positive, a, ai)
        b = tl.where(positive, b, bi)
        am = tl.where(positive, am, ami)
        bm = tl.where(positive, bm, bmi)
    ad = 0.5 * bm
    bd = (am - b) / (2.0 * tl.where(repeated, 1.0, disc))
    if tl.sum(repeated.to(tl.int32), 0) > 0:
        i0, i1, i2, i3, i4, i5, i6, i7 = _moments(mu)
        ds = disc * disc
        az = i0 + disc * i2 * 0.5 + ds * i4 / 24.0 + ds * disc * i6 / 720.0
        bz = i1 + disc * i3 / 6.0 + ds * i5 / 120.0 + ds * disc * i7 / 5040.0
        amz = i1 + disc * i3 * 0.5 + ds * i5 / 24.0 + ds * disc * i7 / 720.0
        bmz = i2 + disc * i4 / 6.0 + ds * i6 / 120.0
        adz = i2 * 0.5 + disc * i4 / 12.0 + ds * i6 / 240.0
        bdz = i3 / 6.0 + disc * i5 / 60.0 + ds * i7 / 1680.0
        a = tl.where(repeated, az, a)
        b = tl.where(repeated, bz, b)
        am = tl.where(repeated, amz, am)
        bm = tl.where(repeated, bmz, bm)
        ad = tl.where(repeated, adz, ad)
        bd = tl.where(repeated, bdz, bd)
    return a, b, am, bm, ad, bd


@triton.jit
def _rotation(det):
    x = tl.maximum(det, 1.0e-24)
    small = x < 1.0e-3
    safe = tl.where(small, 1.0, x)
    omega = tl.sqrt(safe)
    first = tl.sin(omega) / omega
    half = tl.sin(omega * 0.5) / (omega * 0.5)
    second = 0.5 * half * half
    df = (tl.cos(omega) - first) / (2.0 * safe)
    ds = (0.5 * first - second) / safe
    fs = 1.0 + x * (-1.0 / 6 + x * (1.0 / 120 + x * (-1.0 / 5040 + x / 362880)))
    ss = 0.5 + x * (-1.0 / 24 + x * (1.0 / 720 + x * (-1.0 / 40320 + x / 3628800)))
    dfs = -1.0 / 6 + x * (1.0 / 60 + x * (-1.0 / 1680 + x / 90720))
    dss = -1.0 / 24 + x * (1.0 / 360 + x * (-1.0 / 13440 + x / 907200))
    return (
        tl.where(small, fs, first),
        tl.where(small, ss, second),
        tl.where(small, dfs, df),
        tl.where(small, dss, ds),
    )


@triton.jit
def _geometry_vectors(q, p0, h0, h1, lq0, lq1, gain, theta, beta, EPS: tl.constexpr):
    signal = h0 * lq0 + h1 * lq1
    den = tl.sqrt(tl.sum(signal * signal, 1) + EPS * EPS)
    z = signal / den[:, None]
    raw = p0 + gain * z
    pn = tl.sqrt(tl.sum(raw * raw, 1))
    p = tl.where(pn[:, None] > 1.0e-7, raw / tl.maximum(pn[:, None], 1.0e-7), p0)
    w = theta * p
    ww = tl.sum(w * w, 1)
    wq = tl.sum(w * q, 1)
    qq = tl.sum(q * q, 1)
    k = -lib.log1p(-tl.minimum(beta, 1.0 - 1.1920928955078125e-7))
    mu = -0.5 * k * qq
    det = ww * qq - wq * wq
    disc = mu * mu - det
    first, second, _, _ = _rotation(det)
    return p, z, den, pn, w, ww, wq, qq, k, mu, disc, first, second


@triton.jit
def _source_scalar(
    ww, wq, qq, k, mu, disc, beta, gsw0, gsq0, BWD: tl.constexpr, FP32: tl.constexpr
):
    DTYPE: tl.constexpr = tl.float32 if FP32 else tl.float64
    a, b, am, bm, ad, bd = phi_pair(mu, disc, BWD, FP32)
    kd = k.to(DTYPE)
    qd = qq.to(DTYPE)
    wd = wq.to(DTYPE)
    local = wd - 0.5 * kd * qd
    sw = (-kd * b * qd).to(tl.float32)
    sq = (kd * (a + b * local)).to(tl.float32)
    if BWD:
        gsw = gsw0.to(DTYPE)
        gsq = gsq0.to(DTYPE)
        gk = -gsw * b * qd + gsq * (a + b * local)
        gbb = -gsw * kd * qd + gsq * kd * local
        gqq = -gsw * kd * b
        gaa = gsq * kd
        gwq = gsq * kd * b
        gmu = gwq + gaa * am + gbb * bm
        gd = gaa * ad + gbb * bd
        gmu += 2.0 * mu.to(DTYPE) * gd
        gww = -qd * gd
        gqq -= ww.to(DTYPE) * gd
        gwq += 2.0 * wd * gd
        gk -= 0.5 * qd * gmu
        gqq -= 0.5 * kd * gmu
        gb = (
            gk
            / tl.maximum(1.0 - beta.to(DTYPE), 1.1920928955078125e-7)
            * tl.cast(beta <= 1.0 - 1.1920928955078125e-7, DTYPE)
        ).to(tl.float32)
        gww = gww.to(tl.float32)
        gqq = gqq.to(tl.float32)
        gwq = gwq.to(tl.float32)
    else:
        gb = tl.full(qq.shape, 0.0, tl.float32)
        gww = tl.full(qq.shape, 0.0, tl.float32)
        gqq = tl.full(qq.shape, 0.0, tl.float32)
        gwq = tl.full(qq.shape, 0.0, tl.float32)
    return sw, sq, gb, gww, gqq, gwq


@triton.jit
def _source_dispatch(
    ww, wq, qq, k, mu, disc, beta, theta, gsw, gsq, BWD: tl.constexpr
):
    # Decide from the current token only, preserving numerical causality.
    safe = (beta < 0.95) & (beta >= 0.0) & (tl.abs(theta) < 8.0) & (tl.max(qq, 0) <= 1.01)
    if safe:
        sw, sq, gb, gww, gqq, gwq = _source_scalar(
            ww, wq, qq, k, mu, disc, beta, gsw, gsq, BWD, True
        )
    else:
        sw, sq, gb, gww, gqq, gwq = _source_scalar(
            ww, wq, qq, k, mu, disc, beta, gsw, gsq, BWD, False
        )
    return sw, sq, gb, gww, gqq, gwq


@triton.jit
def _forward_impl(
    M,
    H,
    Q,
    P,
    R,
    ALPHA,
    BETA,
    NU,
    THETA,
    LABEL,
    LQUERY,
    GAIN,
    Y,
    MF,
    HF,
    SM,
    SH,
    ADDRESS,
    CODE,
    PREV_ADDRESS,
    PREV_CODE,
    READ_ADDRESS,
    READ_CODE,
    TRANSFORM,
    T: tl.constexpr,
    C: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    BN: tl.constexpr,
    BC: tl.constexpr,
    EPS: tl.constexpr,
    STORE: tl.constexpr,
    IMPLICIT: tl.constexpr,
    RAYS: tl.constexpr,
    BINDING: tl.constexpr,
):
    bh = tl.program_id(0)
    d = tl.program_id(1) * BC + tl.arange(0, BC)
    n = tl.arange(0, BN)
    mask = (d[:, None] < C) & (n[None, :] < N)
    off = (bh * C + d[:, None]) * N + n[None, :]
    m = tl.load(M + off, mask, 0)
    h0 = tl.load(H + off * 2, mask, 0)
    h1 = tl.load(H + off * 2 + 1, mask, 0)
    gain = lib.tanh(tl.load(GAIN + bh % HEADS))
    for t in range(T):
        ti = bh * T + t
        seq = (ti * C + d[:, None]) * N + n[None, :]
        if STORE:
            tl.store(SM + seq, m, mask)
            tl.store(SH + seq * 2, h0, mask)
            tl.store(SH + seq * 2 + 1, h1, mask)
        if IMPLICIT:
            ray = n // BINDING
            binding = n % BINDING
            aa = tl.load(ADDRESS + ti * RAYS + ray, n < N, 0)
            cc = tl.load(CODE + (ti * C + d[:, None]) * BINDING + binding[None, :], mask, 0)
            q = aa[None, :] * cc
            paa = tl.load(PREV_ADDRESS + ti * RAYS + ray, n < N, 0)
            pcc = tl.load(PREV_CODE + (ti * C + d[:, None]) * BINDING + binding[None, :], mask, 0)
            previous = paa[None, :] * pcc
            transformed = tl.full((BC, BN), 0.0, tl.float32)
            for b in tl.static_range(BINDING):
                column = tl.load(TRANSFORM + (ti * N + n) * BINDING + b, n < N, 0)
                cb = tl.load(CODE + (ti * C + d) * BINDING + b, d < C, 0)
                transformed += cb[:, None] * column[None, :]
            raw0 = previous + transformed
            norm0 = tl.sqrt(tl.sum(raw0 * raw0, 1))
            p0 = tl.where(
                norm0[:, None] > 1.0e-7, raw0 / tl.maximum(norm0[:, None], 1.0e-7), previous
            )
            rr = tl.load(READ_ADDRESS + ti * RAYS + ray, n < N, 0)
            rc = tl.load(READ_CODE + (ti * C + d[:, None]) * BINDING + binding[None, :], mask, 0)
            r = rr[None, :] * rc
        else:
            q = tl.load(Q + seq, mask, 0)
            p0 = tl.load(P + seq, mask, 0)
            r = tl.load(R + seq, mask, 0)
        alpha = tl.load(ALPHA + ti)
        beta = tl.load(BETA + ti)
        nu = tl.load(NU + ti * C + d, d < C, 0)
        theta = tl.load(THETA + ti)
        l0 = tl.load(LABEL + ti * 2)
        l1 = tl.load(LABEL + ti * 2 + 1)
        lq0 = tl.load(LQUERY + ti * 2)
        lq1 = tl.load(LQUERY + ti * 2 + 1)
        p, z, den, pn, w, ww, wq, qq, k, mu, disc, first, second = _geometry_vectors(
            q, p0, h0, h1, lq0, lq1, gain, theta, beta, EPS
        )
        sw, sq, _, _, _, _ = _source_dispatch(
            ww, wq, qq, k, mu, disc, beta, theta, 0.0, 0.0, False
        )
        wm = tl.sum(w * m, 1)
        qm = tl.sum(q * m, 1)
        r0 = -second * qq * wm + (-first + second * wq) * qm
        r1 = (first + second * wq) * wm - second * ww * qm
        out = tl.sum(r * m, 1) + tl.sum(r * w, 1) * r0 + tl.sum(r * q, 1) * r1
        tl.store(Y + ti * C + d, out, d < C)
        xi = sw[:, None] * w + sq[:, None] * q
        m = alpha * m - alpha * beta * q * qm[:, None] + xi * nu[:, None]
        h0 = alpha * h0 + xi * l0
        h1 = alpha * h1 + xi * l1
    tl.store(MF + off, m, mask)
    tl.store(HF + off * 2, h0, mask)
    tl.store(HF + off * 2 + 1, h1, mask)


@triton.jit
def _backward_impl(
    SM,
    SH,
    Q,
    P,
    R,
    ALPHA,
    BETA,
    NU,
    THETA,
    LABEL,
    LQUERY,
    GAIN,
    GY,
    GM,
    GH,
    GQ,
    GP,
    GR,
    GA,
    GB,
    GN,
    GT,
    GL,
    GLQ,
    GG,
    GMI,
    GHI,
    ADDRESS,
    CODE,
    PREV_ADDRESS,
    PREV_CODE,
    READ_ADDRESS,
    READ_CODE,
    TRANSFORM,
    GADDRESS,
    GCODE,
    GPREV_ADDRESS,
    GPREV_CODE,
    GREAD_ADDRESS,
    GREAD_CODE,
    GTRANSFORM,
    GRAW,
    T: tl.constexpr,
    C: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    BN: tl.constexpr,
    BC: tl.constexpr,
    EPS: tl.constexpr,
    IMPLICIT: tl.constexpr,
    RAYS: tl.constexpr,
    BINDING: tl.constexpr,
    DEFER_FACTOR: tl.constexpr,
):
    bh = tl.program_id(0)
    d = tl.program_id(1) * BC + tl.arange(0, BC)
    n = tl.arange(0, BN)
    mask = (d[:, None] < C) & (n[None, :] < N)
    off = (bh * C + d[:, None]) * N + n[None, :]
    gm = tl.load(GM + off, mask, 0)
    gh0 = tl.load(GH + off * 2, mask, 0)
    gh1 = tl.load(GH + off * 2 + 1, mask, 0)
    gain = lib.tanh(tl.load(GAIN + bh % HEADS))
    gg_total = tl.full((BC,), 0, tl.float32)
    for rev in range(T):
        t = T - 1 - rev
        ti = bh * T + t
        seq = (ti * C + d[:, None]) * N + n[None, :]
        m = tl.load(SM + seq, mask, 0)
        h0 = tl.load(SH + seq * 2, mask, 0)
        h1 = tl.load(SH + seq * 2 + 1, mask, 0)
        if IMPLICIT:
            ray = n // BINDING
            binding = n % BINDING
            aa = tl.load(ADDRESS + ti * RAYS + ray, n < N, 0)
            cc = tl.load(CODE + (ti * C + d[:, None]) * BINDING + binding[None, :], mask, 0)
            q = aa[None, :] * cc
            paa = tl.load(PREV_ADDRESS + ti * RAYS + ray, n < N, 0)
            pcc = tl.load(PREV_CODE + (ti * C + d[:, None]) * BINDING + binding[None, :], mask, 0)
            previous = paa[None, :] * pcc
            transformed = tl.full((BC, BN), 0.0, tl.float32)
            for b in tl.static_range(BINDING):
                column = tl.load(TRANSFORM + (ti * N + n) * BINDING + b, n < N, 0)
                cb = tl.load(CODE + (ti * C + d) * BINDING + b, d < C, 0)
                transformed += cb[:, None] * column[None, :]
            raw0 = previous + transformed
            norm0 = tl.sqrt(tl.sum(raw0 * raw0, 1))
            p0 = tl.where(
                norm0[:, None] > 1.0e-7, raw0 / tl.maximum(norm0[:, None], 1.0e-7), previous
            )
            rr = tl.load(READ_ADDRESS + ti * RAYS + ray, n < N, 0)
            rc = tl.load(READ_CODE + (ti * C + d[:, None]) * BINDING + binding[None, :], mask, 0)
            r = rr[None, :] * rc
        else:
            q = tl.load(Q + seq, mask, 0)
            p0 = tl.load(P + seq, mask, 0)
            r = tl.load(R + seq, mask, 0)
        alpha = tl.load(ALPHA + ti)
        beta = tl.load(BETA + ti)
        nu = tl.load(NU + ti * C + d, d < C, 0)
        theta = tl.load(THETA + ti)
        l0 = tl.load(LABEL + ti * 2)
        l1 = tl.load(LABEL + ti * 2 + 1)
        lq0 = tl.load(LQUERY + ti * 2)
        lq1 = tl.load(LQUERY + ti * 2 + 1)
        go = tl.load(GY + ti * C + d, d < C, 0)
        p, z, den, pn, w, ww, wq, qq, k, mu, disc, first, second = _geometry_vectors(
            q, p0, h0, h1, lq0, lq1, gain, theta, beta, EPS
        )
        gxi = nu[:, None] * gm + l0 * gh0 + l1 * gh1
        gsw = tl.sum(gxi * w, 1)
        gsq = tl.sum(gxi * q, 1)
        sw, sq, gb_source, gww, gqq, gwq = _source_dispatch(
            ww, wq, qq, k, mu, disc, beta, theta, gsw, gsq, True
        )
        wm = tl.sum(w * m, 1)
        qm = tl.sum(q * m, 1)
        rq = tl.sum(r * q, 1)
        rw = tl.sum(r * w, 1)
        r0 = -second * qq * wm + (-first + second * wq) * qm
        r1 = (first + second * wq) * wm - second * ww * qm
        xi = sw[:, None] * w + sq[:, None] * q
        gmq = tl.sum(gm * q, 1)
        ga = tl.sum(gm * (m - beta * q * qm[:, None]), 1) + tl.sum(gh0 * h0 + gh1 * h1, 1)
        gb = -alpha * qm * gmq
        gn = tl.sum(gm * xi, 1)
        gqm = -alpha * beta * gmq
        gq = -alpha * beta * qm[:, None] * gm
        gl0 = tl.sum(gh0 * xi, 1)
        gl1 = tl.sum(gh1 * xi, 1)
        gm = alpha * gm
        gh0 = alpha * gh0
        gh1 = alpha * gh1
        gw = sw[:, None] * gxi
        gq += sq[:, None] * gxi
        gb += gb_source
        gr = go[:, None] * (m + w * r0[:, None] + q * r1[:, None])
        gm += go[:, None] * r
        gw += go[:, None] * r * r0[:, None]
        gq += go[:, None] * r * r1[:, None]
        gr0 = go * rw
        gr1 = go * rq
        gsecond = gr0 * (-qq * wm + wq * qm) + gr1 * (wq * wm - ww * qm)
        gfirst = -gr0 * qm + gr1 * wm
        gqq -= gr0 * second * wm
        gwm = -gr0 * second * qq + gr1 * (first + second * wq)
        gwq += gr0 * second * qm + gr1 * second * wm
        gqm += gr0 * (-first + second * wq) - gr1 * second * ww
        gww -= gr1 * second * qm
        det = ww * qq - wq * wq
        _, _, df, ds = _rotation(det)
        gdet = (gfirst * df + gsecond * ds) * tl.cast(det >= 1.0e-24, tl.float32)
        gww += qq * gdet
        gqq += ww * gdet
        gwq -= 2.0 * wq * gdet
        gm += gwm[:, None] * w + gqm[:, None] * q
        gw += gwm[:, None] * m + 2.0 * gww[:, None] * w + gwq[:, None] * q
        gq += gqm[:, None] * m + 2.0 * gqq[:, None] * q + gwq[:, None] * w
        gt = tl.sum(gw * p, 1)
        gp = theta * gw
        projected = (gp - p * tl.sum(gp * p, 1)[:, None]) / tl.maximum(pn[:, None], 1.0e-7)
        gu = tl.where(pn[:, None] > 1.0e-7, projected, 0.0)
        gp0 = gu + tl.where(pn[:, None] > 1.0e-7, 0.0, gp)
        gg_total += tl.sum(gu * z, 1) * (1.0 - gain * gain)
        gz = gain * gu
        gs = (gz - z * tl.sum(gz * z, 1)[:, None]) / den[:, None]
        glq0 = tl.sum(gs * h0, 1)
        glq1 = tl.sum(gs * h1, 1)
        gh0 += gs * lq0
        gh1 += gs * lq1
        if IMPLICIT:
            # Reverse the factored identity construction inside this same kernel.
            # The shared-address/P gradients reduce over channels; no expanded
            # q/p/read gradient tensors are written to device memory.
            pr = (gp0 - p0 * tl.sum(gp0 * p0, 1)[:, None]) / tl.maximum(norm0[:, None], 1.0e-7)
            graw0 = tl.where(norm0[:, None] > 1.0e-7, pr, 0.0)
            gprevious = graw0 + tl.where(norm0[:, None] > 1.0e-7, 0.0, gp0)
            gca = tl.sum(tl.reshape(gq * aa[None, :], (BC, RAYS, BINDING)), 1)
            gpc = tl.sum(tl.reshape(gprevious * paa[None, :], (BC, RAYS, BINDING)), 1)
            gcq = tl.sum(tl.reshape(gr * rr[None, :], (BC, RAYS, BINDING)), 1)
            gaa = tl.sum(tl.sum(tl.reshape(gq * cc, (BC, RAYS, BINDING)), 2), 0)
            gpa = tl.sum(tl.sum(tl.reshape(gprevious * pcc, (BC, RAYS, BINDING)), 2), 0)
            gra = tl.sum(tl.sum(tl.reshape(gr * rc, (BC, RAYS, BINDING)), 2), 0)
            rays = tl.arange(0, RAYS)
            binds = tl.arange(0, BINDING)
            tl.atomic_add(GADDRESS + ti * RAYS + rays, gaa, sem="relaxed")
            tl.atomic_add(GPREV_ADDRESS + ti * RAYS + rays, gpa, sem="relaxed")
            tl.atomic_add(GREAD_ADDRESS + ti * RAYS + rays, gra, sem="relaxed")
            tl.store(
                GPREV_CODE + (ti * C + d[:, None]) * BINDING + binds[None, :], gpc, d[:, None] < C
            )
            tl.store(
                GREAD_CODE + (ti * C + d[:, None]) * BINDING + binds[None, :], gcq, d[:, None] < C
            )
            if DEFER_FACTOR:
                tl.store(GRAW + seq, graw0, mask)
                tl.store(
                    GCODE + (ti * C + d[:, None]) * BINDING + binds[None, :], gca, d[:, None] < C
                )
            else:
                for b in tl.static_range(BINDING):
                    column = tl.load(TRANSFORM + (ti * N + n) * BINDING + b, n < N, 0)
                    cb = tl.load(CODE + (ti * C + d) * BINDING + b, d < C, 0)
                    gc_b = tl.sum(tl.where(binds[None, :] == b, gca, 0.0), 1) + tl.sum(
                        graw0 * column[None, :], 1
                    )
                    tl.store(GCODE + (ti * C + d) * BINDING + b, gc_b, d < C)
                    tl.atomic_add(
                        GTRANSFORM + (ti * N + n) * BINDING + b,
                        tl.sum(graw0 * cb[:, None], 0),
                        n < N,
                        sem="relaxed",
                    )
        else:
            tl.store(GQ + seq, gq, mask)
            tl.store(GP + seq, gp0, mask)
            tl.store(GR + seq, gr, mask)
        tl.store(GN + ti * C + d, gn, d < C)
        tl.atomic_add(GA + ti, tl.sum(tl.where(d < C, ga, 0.0), 0), sem="relaxed")
        tl.atomic_add(GB + ti, tl.sum(tl.where(d < C, gb, 0.0), 0), sem="relaxed")
        tl.atomic_add(GT + ti, tl.sum(tl.where(d < C, gt, 0.0), 0), sem="relaxed")
        tl.atomic_add(GL + ti * 2, tl.sum(tl.where(d < C, gl0, 0.0), 0), sem="relaxed")
        tl.atomic_add(GL + ti * 2 + 1, tl.sum(tl.where(d < C, gl1, 0.0), 0), sem="relaxed")
        tl.atomic_add(GLQ + ti * 2, tl.sum(tl.where(d < C, glq0, 0.0), 0), sem="relaxed")
        tl.atomic_add(GLQ + ti * 2 + 1, tl.sum(tl.where(d < C, glq1, 0.0), 0), sem="relaxed")
    tl.atomic_add(GG + bh % HEADS, tl.sum(tl.where(d < C, gg_total, 0.0), 0), sem="relaxed")
    tl.store(GMI + off, gm, mask)
    tl.store(GHI + off * 2, gh0, mask)
    tl.store(GHI + off * 2 + 1, gh1, mask)


@triton.jit
def factor_backward_kernel(
    GRAW,
    CODE,
    P,
    GCODE,
    GP,
    C: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    MC: tl.constexpr,
    MN: tl.constexpr,
    MB: tl.constexpr,
    PRECISION: tl.constexpr,
):
    # The recurrent reverse needs only g_raw for its state/control adjoint. The
    # two shared factor gradients are independent across tokens and can be
    # contracted afterwards: dP = g_raw^T C, dC += g_raw P. This replaces C/tile
    # atomic writers per P coordinate with one ordinary matrix-product writer.
    token = tl.program_id(0)
    c = tl.arange(0, MC)
    n = tl.arange(0, MN)
    b = tl.arange(0, MB)
    g = tl.load(
        GRAW + token * C * N + c[:, None] * N + n[None, :], (c[:, None] < C) & (n[None, :] < N), 0
    )
    code = tl.load(
        CODE + token * C * B + c[:, None] * B + b[None, :], (c[:, None] < C) & (b[None, :] < B), 0
    )
    p = tl.load(
        P + token * N * B + n[:, None] * B + b[None, :], (n[:, None] < N) & (b[None, :] < B), 0
    )
    gp = tl.dot(tl.trans(g), code, input_precision=PRECISION)
    gc = tl.dot(g, p, input_precision=PRECISION)
    old = tl.load(
        GCODE + token * C * B + c[:, None] * B + b[None, :], (c[:, None] < C) & (b[None, :] < B), 0
    )
    tl.store(
        GP + token * N * B + n[:, None] * B + b[None, :], gp, (n[:, None] < N) & (b[None, :] < B)
    )
    tl.store(
        GCODE + token * C * B + c[:, None] * B + b[None, :],
        old + gc,
        (c[:, None] < C) & (b[None, :] < B),
    )


@triton.jit
def prepare_editor_kernel(
    CODE,
    PREV_ADDRESS,
    PREV_CODE,
    P,
    EDITOR,
    NORM,
    BETA,
    KAPPA,
    C: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    MC: tl.constexpr,
    MN: tl.constexpr,
    MB: tl.constexpr,
    PRECISION: tl.constexpr,
    T: tl.constexpr,
    SHIFT_CODE: tl.constexpr,
):
    token = tl.program_id(0)
    c = tl.arange(0, MC)
    n = tl.arange(0, MN)
    b = tl.arange(0, MB)
    code = tl.load(
        CODE + (token * C + c[:, None]) * B + b[None, :], (c[:, None] < C) & (b[None, :] < B), 0
    )
    p = tl.load(
        P + (token * N + n[:, None]) * B + b[None, :], (n[:, None] < N) & (b[None, :] < B), 0
    )
    raw = tl.dot(code, tl.trans(p), input_precision=PRECISION)
    address = tl.load(PREV_ADDRESS + token * R + n // B, n < N, 0)
    if SHIFT_CODE:
        previous_code = tl.load(
            PREV_CODE + (token // T * C + c[:, None]) * B + (n % B)[None, :],
            (c[:, None] < C) & (n[None, :] < N) & (token % T == 0),
            0.0,
        )
        previous_code += tl.load(
            CODE + ((token - 1) * C + c[:, None]) * B + (n % B)[None, :],
            (c[:, None] < C) & (n[None, :] < N) & (token % T != 0),
            0.0,
        )
    else:
        previous_code = tl.load(
            PREV_CODE + (token * C + c[:, None]) * B + (n % B)[None, :],
            (c[:, None] < C) & (n[None, :] < N),
            0,
        )
    previous = address[None, :] * previous_code
    raw += previous
    norm = tl.sqrt(tl.sum(raw * raw, 1))
    editor = tl.where(norm[:, None] > 1e-7, raw / tl.maximum(norm[:, None], 1e-7), previous)
    tl.store(
        EDITOR + (token * C + c[:, None]) * N + n[None, :],
        editor,
        (c[:, None] < C) & (n[None, :] < N),
    )
    tl.store(NORM + token * C + c, norm, c < C)
    beta = tl.load(BETA + token)
    tl.store(KAPPA + token, -lib.log1p(-tl.minimum(beta, 1.0 - 1.1920928955078125e-7)))


@triton.jit
def head_gradient_reduce(
    TEMP,
    GA,
    GPA,
    GRA,
    GAL,
    GB,
    GT,
    GL,
    GLQ,
    C: tl.constexpr,
    MC: tl.constexpr,
):
    token = tl.program_id(0)
    c = tl.arange(0, MC)
    k = tl.arange(0, 32)
    values = tl.load(
        TEMP + (token * C + c[:, None]) * 32 + k[None, :],
        (c[:, None] < C) & (k[None, :] < 31),
        0.0,
    )
    total = tl.sum(values, 0)
    tl.store(GA + token * 8 + k, total, k < 8)
    tl.store(GPA + token * 8 + k - 8, total, (k >= 8) & (k < 16))
    tl.store(GRA + token * 8 + k - 16, total, (k >= 16) & (k < 24))
    same = tl.full((32,), 0, tl.int32)
    tl.store(GAL + token + same, total, k == 24)
    tl.store(GB + token + same, total, k == 25)
    tl.store(GT + token + same, total, k == 26)
    tl.store(GL + token * 2 + k - 27, total, (k >= 27) & (k < 29))
    tl.store(GLQ + token * 2 + k - 29, total, (k >= 29) & (k < 31))


@triton.jit
def forward_kernel(
    M,
    H,
    Q,
    P,
    R,
    ALPHA,
    BETA,
    NU,
    THETA,
    LABEL,
    LQUERY,
    GAIN,
    Y,
    MF,
    HF,
    SM,
    SH,
    ADDRESS,
    CODE,
    PREV_ADDRESS,
    PREV_CODE,
    READ_ADDRESS,
    READ_CODE,
    TRANSFORM,
    T: tl.constexpr,
    C: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    BN: tl.constexpr,
    BC: tl.constexpr,
    EPS: tl.constexpr,
    STORE: tl.constexpr,
    IMPLICIT: tl.constexpr,
    RAYS: tl.constexpr,
    BINDING: tl.constexpr,
    BT: tl.constexpr,
):
    _forward_impl(
        M,
        H,
        Q,
        P,
        R,
        ALPHA,
        BETA,
        NU,
        THETA,
        LABEL,
        LQUERY,
        GAIN,
        Y,
        MF,
        HF,
        SM,
        SH,
        ADDRESS,
        CODE,
        PREV_ADDRESS,
        PREV_CODE,
        READ_ADDRESS,
        READ_CODE,
        TRANSFORM,
        T,
        C,
        N,
        HEADS,
        BN,
        BC,
        EPS,
        STORE,
        IMPLICIT,
        RAYS,
        BINDING,
    )


@triton.jit
def backward_kernel(
    SM,
    SH,
    Q,
    P,
    R,
    ALPHA,
    BETA,
    NU,
    THETA,
    LABEL,
    LQUERY,
    GAIN,
    GY,
    GM,
    GH,
    GQ,
    GP,
    GR,
    GA,
    GB,
    GN,
    GT,
    GL,
    GLQ,
    GG,
    GMI,
    GHI,
    ADDRESS,
    CODE,
    PREV_ADDRESS,
    PREV_CODE,
    READ_ADDRESS,
    READ_CODE,
    TRANSFORM,
    GADDRESS,
    GCODE,
    GPREV_ADDRESS,
    GPREV_CODE,
    GREAD_ADDRESS,
    GREAD_CODE,
    GTRANSFORM,
    GRAW,
    T: tl.constexpr,
    C: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    BN: tl.constexpr,
    BC: tl.constexpr,
    EPS: tl.constexpr,
    IMPLICIT: tl.constexpr,
    RAYS: tl.constexpr,
    BINDING: tl.constexpr,
    DEFER_FACTOR: tl.constexpr,
    BT: tl.constexpr,
):
    _backward_impl(
        SM,
        SH,
        Q,
        P,
        R,
        ALPHA,
        BETA,
        NU,
        THETA,
        LABEL,
        LQUERY,
        GAIN,
        GY,
        GM,
        GH,
        GQ,
        GP,
        GR,
        GA,
        GB,
        GN,
        GT,
        GL,
        GLQ,
        GG,
        GMI,
        GHI,
        ADDRESS,
        CODE,
        PREV_ADDRESS,
        PREV_CODE,
        READ_ADDRESS,
        READ_CODE,
        TRANSFORM,
        GADDRESS,
        GCODE,
        GPREV_ADDRESS,
        GPREV_CODE,
        GREAD_ADDRESS,
        GREAD_CODE,
        GTRANSFORM,
        GRAW,
        T,
        C,
        N,
        HEADS,
        BN,
        BC,
        EPS,
        IMPLICIT,
        RAYS,
        BINDING,
        DEFER_FACTOR,
    )
