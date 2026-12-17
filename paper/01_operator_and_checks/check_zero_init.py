from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

PAPER_DIR = Path(__file__).resolve().parents[1]
for path in (str(PAPER_DIR.parent), str(PAPER_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from cwcb import circular_bind
from common.gdn import GatedDeltaNet
from common.scans import per_channel_gated_delta, recurrent_gated_delta


def relative_error(y, ref):
    return float((y - ref).abs().max() / ref.abs().max())


def check_scan(batch=2, heads=2, steps=50, width=64, channels=16, rank=8):
    k = F.normalize(torch.randn(batch, heads, steps, width), dim=-1)
    q = F.normalize(torch.randn(batch, heads, steps, width), dim=-1)
    v = torch.randn(batch, heads, steps, channels)
    g = -torch.rand(batch, heads, steps) * 0.1
    beta = torch.rand(batch, heads, steps)
    z = torch.randn(batch, heads, steps, rank)
    code = torch.zeros(heads, channels, rank, width)
    write = circular_bind(k, z, code, normalize=True, backend="torch")
    read = circular_bind(q, z, code, normalize=True, backend="torch") * width**-0.5
    out = per_channel_gated_delta(write, read, v, g, beta, mode="chunk")
    ref, _ = recurrent_gated_delta(q * width**-0.5, k, v, g, beta)
    return relative_error(out, ref)


def check_insertion(width=128, heads=2):
    model = nn.Sequential(GatedDeltaNet(width, heads), nn.GELU(), GatedDeltaNet(width, heads))
    x = torch.randn(2, 40, width)
    with torch.no_grad():
        ref = model(x)
        for i in (0, 2):
            new = GatedDeltaNet(width, heads, variant="gdn_cwcb")
            new.load_state_dict(model[i].state_dict(), strict=False)
            new.code.zero_()
            model[i] = new
        return relative_error(model(x), ref)


if __name__ == "__main__":
    torch.manual_seed(0)
    print(f"zero kernel basis, chunked CwCB vs recurrent GDN: {check_scan():.2e}")
    print(f"two-layer GDN before and after insertion: {check_insertion():.2e}")
