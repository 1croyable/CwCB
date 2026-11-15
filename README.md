# RayBind

[中文说明](Docs/README-CN.md)

RayBind is a recurrent sequence model for PyTorch. It stores past values in a memory whose size stays fixed as the sequence grows. The model asks whether channels can share an address and still retrieve different information from that memory.

Within each head, a key or query assigns weights to learned reference directions called rays. All value channels in the head share these weights. Each channel pairs the address with its own unit binding vector, giving it a distinct way to read and write at the same address. Each layer reads the existing memory, uses the readout to update the token through a residual connection, and then updates the memory for the next token.

## Install and use

From the repository root, run `pip install .`. For CUDA acceleration, install CUDA-enabled PyTorch first, then run `pip install ".[cuda]"`.

```python
import torch
from raybind import RayBind, RayBindConfig

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = RayBindConfig(d_model=64, heads=4, layers=2, ffn_dim=128)
model = RayBind(config).to(device)
features = model(torch.randn(8, 12, 64, device=device))
```

The model accepts `[batch, time, width]` sequences and `[batch, width]` single-step inputs. Add a task head to turn the output features into predictions. For streaming, pass the state returned by `model.forward_with_state(segment, state)` into the next segment. On supported GPU configurations, RayBind selects its CUDA kernels automatically. The recurrent memory uses FP32 by default.

## MNIST example

Install a `torchvision` build matching your PyTorch installation, then run:

```sh
python examples/mnist/train.py
```

The example feeds each flattened image directly into a four-layer RayBind model and adds a linear classifier. It reached **98.34%** on the full MNIST test set after eight epochs on an RTX 3060. The figure shows one test image per digit, with the input on the top row and the four block outputs below. Each image is one step starting from empty memory, so the visible changes come from the feedforward residual updates. The script saves its figure to `_runs/mnist/layer_outputs.png`.

![MNIST inputs and the outputs of four RayBind blocks](Docs/Imgs/mnist_layers.png)

## Reproduce the paper

The full suite targets Linux with a BF16-capable GPU, PyTorch 2.12, and CUDA 13.

```sh
pip install ".[cuda]" -r examples/paper/requirements.txt
python examples/paper/reproduce.py
```

To run one experiment, use `python examples/paper/reproduce.py --experiment pg19`, replacing `pg19` with an entry below.

| Experiment | What it runs |
| --- | --- |
| `wikitext` | Main WikiText-103 training, identity comparisons, and streaming evaluations |
| `context64` | Context-64 WikiText-103 comparisons, including the Gated Delta baseline |
| `small-generation` | First-token and generation latency for small models |
| `recall` | Associative recall, capacity, delay, overwrite, and training-shape checks |
| `binding` | Shared versus channel-specific binding and static versus geometric readout |
| `injection` | Content-injection rotation ablation |
| `two-key` | Two-key retrieval and WikiText-103 comparisons |
| `pg19` | Four 0.3B models, matched-suffix extrapolation, and generation timing |

The runner unpacks the experiment code and writes results to `_runs/`. The [reported results](examples/paper/reported/) are available separately as tables and CSVs.
