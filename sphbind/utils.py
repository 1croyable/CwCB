import torch


def expand_identity(address, binding):
    return (address[..., None, :, None] * binding[..., :, None, :]).flatten(-2)


def reference_delta_scan(content, write, read, alpha, beta, target):
    outputs = []
    for step in range(target.size(2)):
        outputs.append((read[:, :, step] * content).sum(dim=-1))

        retained = alpha[:, :, step, None, None] * content
        direction = write[:, :, step]
        error = target[:, :, step] - (direction * retained).sum(dim=-1)
        correction = beta[:, :, step, None] * error
        content = retained + correction.unsqueeze(-1) * direction

    return torch.stack(outputs, dim=2), content
