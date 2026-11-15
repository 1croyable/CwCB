import math

import torch

# Gauss–Legendre rule on [0, 1] for the write integral near repeated eigenvalues.
# Each pair is a fixed integration node and its weight.
GAUSS_LEGENDRE = (
    (0.005299532504175031, 0.013576229705877019),
    (0.0277124884633837, 0.031126761969323853),
    (0.06718439880608412, 0.047579255841246296),
    (0.1222977958224985, 0.062314485627767015),
    (0.19106187779867811, 0.07479799440828838),
    (0.2709916111713863, 0.08457825969750131),
    (0.35919822461037054, 0.0913017075224618),
    (0.4524937450811813, 0.09472530522753429),
    (0.5475062549188188, 0.09472530522753429),
    (0.6408017753896295, 0.0913017075224618),
    (0.7290083888286136, 0.08457825969750131),
    (0.8089381222013219, 0.07479799440828838),
    (0.8777022041775016, 0.062314485627767015),
    (0.9328156011939159, 0.047579255841246296),
    (0.9722875115366163, 0.031126761969323853),
    (0.994700467495825, 0.013576229705877019),
)


def unit_or(vector, fallback):
    norm = vector.norm(dim=-1, keepdim=True)
    return torch.where(norm > 1e-7, vector / norm.clamp_min(1e-7), fallback)


def exponential_integral(value):
    """Evaluate (exp(value) - 1) / value, including the limit at zero."""
    near_zero = value.abs() < 1e-4
    safe = torch.where(near_zero, torch.ones_like(value), value)
    series = 1 + value * (
        0.5 + value * (1 / 6 + value * (1 / 24 + value * (1 / 120 + value / 720)))
    )
    return torch.where(near_zero, series, safe.expm1() / safe)


def integral_coefficients(center, discriminant, nodes, weights):
    """Return the two coefficients of the integral of a 2 by 2 exponential."""
    center, discriminant = center.double(), discriminant.double()
    root = discriminant.clamp_min(1e-24).sqrt()
    plus = exponential_integral(center + root)
    minus = exponential_integral(center - root)
    average_real = (plus + minus) * 0.5
    divided_real = (plus - minus) / (2 * root)

    omega = (-discriminant).clamp_min(1e-24).sqrt()
    exponential = center.exp()
    difference = center.expm1() * omega.cos() - 2 * (omega * 0.5).sin().square()
    denominator = (center.square() + omega.square()).clamp_min(1e-24)
    average_complex = (center * difference + omega * exponential * omega.sin()) / denominator
    divided_complex = (
        center * exponential * torch.sinc(omega / math.pi) - difference
    ) / denominator
    average = torch.where(discriminant >= 0, average_real, average_complex)
    divided = torch.where(discriminant >= 0, divided_real, divided_complex)

    # Near a repeated eigenvalue, evaluate the four integrals of
    # s**j * exp(center * s) for j = 0, 1, 2, 3.
    exponential_at_nodes = (center.unsqueeze(-1) * nodes).exp()
    moments = exponential_at_nodes @ weights.T
    repeated = discriminant.abs() < 1e-8
    average = torch.where(repeated, moments[..., 0] + discriminant * 0.5 * moments[..., 2], average)
    divided = torch.where(repeated, moments[..., 1] + discriminant / 6 * moments[..., 3], divided)
    return average, divided


def memory_step(content, history, q, p, read, controls, gain, nodes, weights):
    alpha, beta, value, angle, label, query_label = controls
    # Combine the two history columns using the current read address.
    signal = (history * query_label[:, :, None, None, :]).sum(dim=-1)
    signal = signal / (signal.square().sum(dim=-1, keepdim=True) + 0.05**2).sqrt()
    editor = unit_or(p + gain.tanh()[None, :, None, None] * signal, p)
    beta = beta[:, :, None]
    w = angle[:, :, None, None] * editor
    ww = w.square().sum(dim=-1)
    wq = (w * q).sum(dim=-1)
    qq = q.square().sum(dim=-1)
    # Integrate the new write in the span of the write and editing directions.
    rate = -torch.log1p(-beta.clamp(max=1 - torch.finfo(beta.dtype).eps))
    center = -0.5 * rate * qq
    determinant = ww * qq - wq.square()
    average, divided = integral_coefficients(center, center.square() - determinant, nodes, weights)
    along_w = (-rate.double() * divided * qq.double()).to(q.dtype)
    along_q = (
        rate.double() * (average + divided * (wq.double() - 0.5 * rate.double() * qq.double()))
    ).to(q.dtype)
    source = along_w[..., None] * w + along_q[..., None] * q

    # Rotate only the view used for the read.
    frequency = determinant.clamp_min(1e-24).sqrt()
    first = torch.sinc(frequency / math.pi)
    second = 0.5 * torch.sinc(frequency / (2 * math.pi)).square()
    wm = (w * content).sum(dim=-1)
    qm = (q * content).sum(dim=-1)
    rotation_w = -second * qq * wm + (-first + second * wq) * qm
    rotation_q = (first + second * wq) * wm - second * ww * qm
    rotated = content + w * rotation_w[..., None] + q * rotation_q[..., None]
    output = (read * rotated).sum(dim=-1)

    # Keep the gated old content, then add the integrated write.
    retained = content * alpha[:, :, None, None]
    content = (
        retained
        - beta[..., None] * q * (q * retained).sum(dim=-1, keepdim=True)
        + source * value[..., None]
    )
    history = history * alpha[:, :, None, None, None] + source[..., None] * label[:, :, None, None]
    return output, content, history


def reference_scan(content, history, factors):
    address, binding, prev_address, prev_binding, read_address, read_binding = factors[:6]
    edit, alpha, beta, value, angle, label, query_label, gain = factors[6:]
    q = expand_identity(address, binding)
    p = expand_identity(prev_address, prev_binding)
    read = expand_identity(read_address, read_binding)
    edit_direction = torch.einsum("bhtnk,bhtck->bhtcn", edit, binding)
    p = unit_or(p + edit_direction, p)
    rule = torch.tensor(GAUSS_LEGENDRE, device=content.device, dtype=torch.float64)
    nodes, base_weights = rule.unbind(dim=1)
    squared = nodes.square()
    weights = torch.stack(
        (
            base_weights,
            base_weights * nodes,
            base_weights * squared,
            base_weights * (squared * nodes),
        )
    )
    outputs = []
    for t in range(q.shape[2]):
        controls = tuple(x[:, :, t] for x in (alpha, beta, value, angle, label, query_label))
        output, content, history = memory_step(
            content,
            history,
            q[:, :, t],
            p[:, :, t],
            read[:, :, t],
            controls,
            gain,
            nodes,
            weights,
        )
        outputs.append(output)
    return torch.stack(outputs, dim=2), content, history


def expand_identity(address, binding):
    blocks = address[..., None, None] * binding.transpose(-1, -2).unsqueeze(-3)
    return blocks.flatten(-3, -2).transpose(-1, -2)
