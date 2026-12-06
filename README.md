# CwCB

Channel-wise circular binding for PyTorch. Maps shared addresses to channel-specific addresses with a learned low-rank code.

```bash
pip install .
```

```python
from cwcb import CircularBinding, circular_bind

binding = CircularBinding(heads=12, channels=128, key_width=64, rank=8).cuda()
addresses = binding(keys, coordinates)
```

Inputs use shapes `keys [B,H,T,K]` and `coordinates [B,H,T,rank]`.
Output has shape `[B,H,T,C,K]`. The code parameter has shape `[H,C,rank,K]`.
The functional form is `circular_bind(keys, coordinates, code)`.

Output addresses are normalized by default. Set `normalize=False` to preserve their magnitude.
Zero-initialized codes reproduce each input address across channels, followed by the chosen normalization.
The host supplies token coordinates and consumes the addresses in its own update and readout.

`backend="auto"` selects CUDA for widths 16, 32, 64 or 128 and ranks 1–32.
Other shapes use PyTorch. `backend="torch"` selects the reference explicitly.
CUDA uses FP32 arithmetic and supports first-order gradients. Use the reference for higher-order gradients.
The kernel compiles for the current GPU using NVRTC bundled with a CUDA-enabled PyTorch installation.
Returned addresses occupy B × H × T × C × K elements.
