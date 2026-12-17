import torch


def recurrent_gated_delta(q, k, v, g, beta, state=None):
    batch, heads, steps, key_dim = k.shape
    val_dim = v.shape[-1]
    if state is None:
        state = k.new_zeros(batch, heads, key_dim, val_dim)
    else:
        state = state.clone()

    decay = g.exp()
    outputs = []
    for t in range(steps):
        state = state * decay[:, :, t, None, None]
        k_t = k[:, :, t]
        v_t = v[:, :, t]
        pred = torch.einsum("bhkv,bhk->bhv", state, k_t)
        err = beta[:, :, t, None] * (v_t - pred)
        state = state + torch.einsum("bhk,bhv->bhkv", k_t, err)
        outputs.append(torch.einsum("bhkv,bhk->bhv", state, q[:, :, t]))
    return torch.stack(outputs, dim=2), state


def chunk_gated_delta(q, k, v, g, beta, chunk=64, state=None):
    batch, heads, steps, key_dim = k.shape
    val_dim = v.shape[-1]
    if state is None:
        state = k.new_zeros(batch, heads, key_dim, val_dim)

    outputs = []
    for start in range(0, steps, chunk):
        end = min(start + chunk, steps)
        q_c = q[:, :, start:end]
        k_c = k[:, :, start:end]
        v_c = v[:, :, start:end]
        g_c = g[:, :, start:end]
        b_c = beta[:, :, start:end]
        n = end - start

        g_cum = g_c.cumsum(dim=-1)
        g_diff = g_cum[..., :, None] - g_cum[..., None, :]
        tril = torch.tril(torch.ones(n, n, device=k.device, dtype=torch.bool))
        strict_tril = torch.tril(torch.ones(n, n, device=k.device, dtype=torch.bool), diagonal=-1)
        decay_mat = torch.where(tril, g_diff.clamp(max=0.0).exp(), torch.zeros_like(g_diff))

        kk = torch.einsum("bhik,bhjk->bhij", k_c, k_c)
        eye = torch.eye(n, device=k.device, dtype=k.dtype)
        lower = torch.where(strict_tril, b_c[..., None] * decay_mat * kk, torch.zeros_like(kk))
        inv = torch.linalg.solve_triangular(eye + lower, eye.expand_as(lower), upper=False)

        k_beta = k_c * b_c[..., None]
        v_beta = v_c * b_c[..., None]
        g_exp = g_cum.exp()
        w_wy = torch.einsum("bhij,bhjk->bhik", inv, k_beta * g_exp[..., None])
        u_wy = torch.einsum("bhij,bhjv->bhiv", inv, v_beta)

        v_new = u_wy - torch.einsum("bhik,bhkv->bhiv", w_wy, state)
        qk = torch.einsum("bhik,bhjk->bhij", q_c, k_c) * decay_mat
        intra = torch.einsum("bhij,bhjv->bhiv", qk, v_new)
        inter = torch.einsum("bhik,bhkv->bhiv", q_c * g_exp[..., None], state)
        outputs.append(inter + intra)

        g_last = g_cum[..., -1:]
        tail = (g_last - g_cum).clamp(max=0.0).exp()
        state = state * g_last.exp()[..., None] + torch.einsum(
            "bhik,bhiv->bhkv", k_c * tail[..., None], v_new
        )

    return torch.cat(outputs, dim=2), state


def per_channel_gated_delta(write, read, v, g, beta, mode="chunk", chunk=64):
    batch, heads, steps, channels, key_dim = write.shape

    def flatten_channels(x):
        return x.permute(0, 1, 3, 2, 4).reshape(batch, heads * channels, steps, -1)

    scan = recurrent_gated_delta if mode == "recurrent" else chunk_gated_delta
    g_flat = g.repeat_interleave(channels, dim=1)
    beta_flat = beta.repeat_interleave(channels, dim=1)
    if mode == "recurrent":
        out, _ = scan(
            flatten_channels(read), flatten_channels(write), flatten_channels(v[..., None]), g_flat, beta_flat
        )
    else:
        out, _ = scan(
            flatten_channels(read),
            flatten_channels(write),
            flatten_channels(v[..., None]),
            g_flat,
            beta_flat,
            chunk=chunk,
        )
    return out.reshape(batch, heads, channels, steps).transpose(2, 3)


def expand_multiwrite_steps(q, keys, values, g, betas):
    n = len(keys)
    reads = q.unsqueeze(3).expand(*q.shape[:3], n, q.shape[-1]).flatten(2, 3)
    k_all = torch.stack(keys, dim=3).flatten(2, 3)
    v_all = torch.stack(values, dim=3).flatten(2, 3)
    b_all = torch.stack(betas, dim=3).flatten(2, 3)
    g_all = torch.stack([g] + [torch.zeros_like(g)] * (n - 1), dim=3).flatten(2, 3)
    return reads, k_all, v_all, g_all, b_all


def multiwrite_gated_delta(q, keys, values, g, betas, state=None):
    n = len(keys)
    reads, k_all, v_all, g_all, b_all = expand_multiwrite_steps(q, keys, values, g, betas)
    out, final = chunk_gated_delta(reads, k_all, v_all, g_all, b_all, state=state)
    return out[:, :, n - 1 :: n], final


def key_gated_delta(write, read, v, g, beta):
    batch, heads, steps, channels, key_dim = write.shape
    state = write.new_zeros(batch, heads, channels, key_dim)
    decay = g.exp()
    outputs = []
    for t in range(steps):
        state = state * decay[:, :, t]
        w_t = write[:, :, t]
        pred = (state * w_t).sum(dim=-1)
        err = beta[:, :, t] * (v[:, :, t] - pred)
        state = state + err[..., None] * w_t
        outputs.append((state * read[:, :, t]).sum(dim=-1))
    return torch.stack(outputs, dim=2)


def recurrent_retention(write, read, v, gamma):
    batch, heads, steps, channels = v.shape
    state = v.new_zeros(batch, heads, channels, write.shape[-1])
    g = gamma.to(v)[None, :, None, None]
    outputs = []
    for t in range(steps):
        state = g * state + v[:, :, t, :, None] * write[:, :, t]
        outputs.append((state * read[:, :, t]).sum(dim=-1))
    return torch.stack(outputs, dim=2)


def chunk_retention(write, read, v, gamma, chunk=64):
    batch, heads, steps, channels = v.shape
    shared = write.shape[3] == 1
    state = v.new_zeros(batch, heads, channels, write.shape[-1])
    g = gamma.to(v)
    outputs = []

    for start in range(0, steps, chunk):
        end = min(start + chunk, steps)
        w = write[:, :, start:end]
        r = read[:, :, start:end]
        x = v[:, :, start:end]
        n = end - start

        idx = torch.arange(n, device=v.device, dtype=v.dtype)
        gap = idx[:, None] - idx[None, :]
        decay = torch.where(
            gap >= 0, g[:, None, None] ** gap.clamp_min(0), torch.zeros((), device=v.device, dtype=v.dtype)
        )
        inner = g[:, None] ** (idx + 1)
        tail = g[:, None] ** (n - 1 - idx)

        if shared:
            scores = torch.einsum("bhtk,bhsk->bhts", r[:, :, :, 0], w[:, :, :, 0]) * decay
            out = torch.einsum("bhts,bhsc->bhtc", scores, x)
            out = out + inner[None, :, :, None] * torch.einsum("bhtk,bhck->bhtc", r[:, :, :, 0], state)
            update = torch.einsum("bhs,bhsc,bhsk->bhck", tail[None].expand(batch, -1, -1), x, w[:, :, :, 0])
        else:
            scores = torch.einsum("bhtck,bhsck->bhcts", r, w) * decay[None, :, None]
            out = torch.einsum("bhcts,bhsc->bhtc", scores, x)
            out = out + inner[None, :, :, None] * torch.einsum("bhtck,bhck->bhtc", r, state)
            update = torch.einsum("bhs,bhsc,bhsck->bhck", tail[None].expand(batch, -1, -1), x, w)

        state = (g**n)[None, :, None, None] * state + update
        outputs.append(out)

    return torch.cat(outputs, dim=2)


def adjoint_readout_weights(write, read, g, beta, positions):
    heads, steps, channels, key_dim = write.shape
    lam = write.new_zeros(len(positions), heads, channels, key_dim)
    weights = write.new_zeros(len(positions), heads, channels, steps)
    decay = g.exp()

    by_pos = {}
    for idx, p in enumerate(positions):
        by_pos.setdefault(int(p), []).append(idx)

    for t in range(int(max(positions)), -1, -1):
        for idx in by_pos.get(t, ()):
            lam[idx] = read[:, t]
        w_t = write[:, t]
        dot = torch.einsum("nhck,hck->nhc", lam, w_t)
        weights[..., t] = beta[:, t][None, :, None] * dot
        step = (beta[:, t][None, :, None] * dot)[..., None] * w_t[None]
        lam = decay[:, t][None, :, None, None] * (lam - step)

    return weights


def channel_mean_readout(write, read, v, g, beta):
    heads, steps, channels, key_dim = write.shape
    state = write.new_zeros(heads, channels, key_dim, channels)
    decay = g.exp()
    outputs = []
    for t in range(steps):
        state = state * decay[:, t, None, None, None]
        w_t = write[:, t]
        pred = torch.einsum("hckv,hck->hcv", state, w_t)
        err = beta[:, t, None, None] * (v[:, t, None, :] - pred)
        state = state + torch.einsum("hck,hcv->hckv", w_t, err)
        read_all = torch.einsum("hckv,hck->hcv", state, read[:, t])
        outputs.append(read_all.mean(dim=1))
    return torch.stack(outputs, dim=1)
