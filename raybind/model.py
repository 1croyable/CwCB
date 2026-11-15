import math

from torch import nn
from torch.nn import functional as F

from .memory import RayMemory


class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.value = nn.Linear(width, hidden, bias=False)
        self.output = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.output(F.silu(self.gate(x)) * self.value(x))


class RayBindBlock(nn.Module):
    def __init__(self, config, scan):
        super().__init__()
        width = config.d_model
        residual_scale = 1 / math.sqrt(2 * config.layers)
        self.memory = RayMemory(config, scan)
        self.memory_norm = nn.LayerNorm(width)
        self.memory_output = nn.Linear(width, width, bias=False)
        self.memory_gate = nn.Parameter(self.memory_output.weight.new_tensor(residual_scale))
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = SwiGLU(width, config.ffn_dim)
        self.ffn_gate = nn.Parameter(self.ffn.output.weight.new_tensor(residual_scale))

    def forward(self, x, state):
        read, state = self.memory(self.memory_norm(x), state)
        read = self.memory_output(read)
        x = x + self.memory_gate.to(read.dtype) * read
        update = self.ffn(self.ffn_norm(x))
        return x + self.ffn_gate.to(update.dtype) * update, state


class RayBind(nn.Module):
    """Causal feature model for one item or a sequence of items."""

    def __init__(self, config, *, scan=None):
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList(RayBindBlock(config, scan) for _ in range(config.layers))
        self.final_norm = nn.LayerNorm(config.d_model)

    def forward_with_state(self, x, states=None):
        """Process [batch, time, width] and return the state for the next segment."""
        if x.ndim != 3 or x.shape[1] == 0 or x.shape[-1] != self.config.d_model:
            raise ValueError("Expected [batch, time, d_model] with nonempty time.")
        if states is None:
            states = (None,) * len(self.blocks)
        if len(states) != len(self.blocks):
            raise ValueError("Expected one recurrent state per layer.")
        next_states = []
        for block, state in zip(self.blocks, states):
            x, next_state = block(x, state)
            next_states.append(next_state)
        return self.final_norm(x), tuple(next_states)

    def forward(self, x):
        single = x.ndim == 2
        if single:
            x = x.unsqueeze(1)
        output, _ = self.forward_with_state(x)
        return output.squeeze(1) if single else output
