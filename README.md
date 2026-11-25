# SphBind

[中文说明](Docs/README-CN.md)

SphBind is a recurrent sequence model for PyTorch. It stores past values in a memory whose size stays fixed as the sequence grows. The model asks whether channels can share an address and still retrieve different information from that memory.

Each layer projects the input to queries, keys, and values and applies a causal convolution of width four. A linear map and softmax give each head a shared base address. Each value channel combines that address with its own spherical binding vector. The query reads the old memory, and the key and value update it with a gated delta rule. The memory readout and the SwiGLU feed-forward output each have a residual connection.

## Install and use

From the repository root, run `pip install .`. For CUDA acceleration, install a CUDA-enabled build of PyTorch.

```python
import torch
from sphbind import SphBindModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SphBindModel(64, heads=4, layers=2, ffn_dim=128).to(device)
features = model(torch.randn(8, 12, 64, device=device))
```

The model accepts `[batch, time, width]` sequences and `[batch, width]` single-step inputs. Add a task head to turn the output features into predictions. For streaming, pass the state returned by `model.forward_with_state(segment, state)` into the next segment. On supported GPU configurations, SphBind selects its CUDA kernels automatically. The recurrent memory uses FP32 by default.

The two address dimensions are configurable with `address_dim` and `binding_dim`. Use `SphericalBinding(heads, head_dim, binding_dim)` to generate spherical codes only, or `SphBind(d_model, heads=heads)` to attach the complete stateful layer to your model. Both are available from `sphbind`. On supported GPUs the native CUDA scan specializes to the configured dimensions. Otherwise the scan uses PyTorch on the input device.

## Use SphBind as a PyTorch layer

The standalone layer takes dimensions directly and returns a tensor of the same shape. Each ordinary call starts with empty memory.

```python
import torch
from torch import nn
from sphbind import SphBind

model = nn.Sequential(
    nn.Linear(128, 64),
    SphBind(64, heads=4, address_dim=8, binding_dim=8),
    nn.LayerNorm(64),
    nn.Linear(64, 10),
)
outputs = model(torch.randn(8, 12, 128))
```

For streaming, pass the state explicitly. CUDA dispatch is automatic when the layer and inputs are on a supported CUDA device.

```python
import torch
from sphbind import SphBind

layer = SphBind(64, heads=4)
first_segment = torch.randn(8, 6, 64)
next_segment = torch.randn(8, 6, 64)
first_output, state = layer.forward_with_state(first_segment)
next_output, state = layer.forward_with_state(next_segment, state)
```
