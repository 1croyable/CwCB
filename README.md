# Channel-wise Circular Binding (CwCB)

In linear attention, all value channels in a head typically share one key and one query per token. As a result, every channel writes along the same key direction and reads along the same query direction.

CwCB gives each value channel its own write and read addresses by convolving the shared key and query with learned, token-dependent circular kernels. Channels can then retrieve different mixtures of past tokens without increasing the size of the memory state.

## Installation

From the repository root, with Python 3.10+ and PyTorch 2.4+:

```bash
pip install .
```

## Usage

- **CwCB** (`CircularBinding`) can change both magnitude and phase in the frequency domain and normalizes each address by default.
- **uCwCB** (`UnitaryCircularBinding`) changes only phase. Use it to preserve the original norms of keys and queries. The key width must be even and at least 4.

```python
from cwcb import CircularBinding, UnitaryCircularBinding

bind = CircularBinding(heads=2, channels=8, key_width=16, rank=4)
w = bind(k, z_k)
r = bind(q, z_q)
```

For uCwCB, use `UnitaryCircularBinding` with the same arguments.

Create the module once in `__init__`. In `forward`, project the token features to `z_k` and `z_q` with separate linear layers and reuse the same binding module for both calls.

| Tensor | Shape |
| --- | --- |
| Keys `k` and queries `q` | `[B, 2, T, 16]` |
| Coefficients `z_k` and `z_q` | `[B, 2, T, 4]` |
| Write addresses `w` and read addresses `r` | `[B, 2, T, 8, 16]` |

For a simple additive memory, use values `v` of shape `[B, 2, T, 8]` and a state of shape `[B, 2, 8, 16]`. At step `t`:

```python
state = state + v[:, :, t, :, None] * w[:, :, t]
out = (state * r[:, :, t]).sum(dim=-1)
```

## Paper experiments

The scripts and reference results of the paper are in [`paper/`](paper/README.md).
