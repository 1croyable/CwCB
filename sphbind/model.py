import math

from torch import nn
from torch.nn import functional as F

from .linear_memory import SphBind


class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.value = nn.Linear(width, hidden, bias=False)
        self.output = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.output(F.silu(self.gate(x)) * self.value(x))


class SphBindBlock(nn.Module):
    def __init__(self, width, layers, ffn_dim, heads, address_dim, binding_dim):
        super().__init__()
        residual_scale = 1 / math.sqrt(2 * layers)
        self.memory = SphBind(width, heads=heads, address_dim=address_dim, binding_dim=binding_dim)
        self.memory_norm = nn.LayerNorm(width)
        self.memory_output = nn.Linear(width, width, bias=False)
        self.memory_gate = nn.Parameter(self.memory_output.weight.new_tensor(residual_scale))

        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = SwiGLU(width, ffn_dim)
        self.ffn_gate = nn.Parameter(self.ffn.output.weight.new_tensor(residual_scale))

    def forward(self, x, state):
        memory_readout, next_state = self.memory.forward_with_state(self.memory_norm(x), state)
        memory_output = self.memory_output(memory_readout)
        x = x + self.memory_gate.to(memory_output.dtype) * memory_output

        ffn_output = self.ffn(self.ffn_norm(x))
        x = x + self.ffn_gate.to(ffn_output.dtype) * ffn_output
        
        return x, next_state


class SphBindModel(nn.Module):
    """Causal model with short Q/K/V convolution and spherical Delta memory."""

    def __init__(self, d_model, *, heads, layers, ffn_dim, address_dim=8, binding_dim=8):
        super().__init__()
        if min(layers, ffn_dim) < 1:
            raise ValueError("Layer count and FFN width must be positive.")
        self.d_model = d_model
        blocks = (SphBindBlock(d_model, layers, ffn_dim, heads, address_dim, binding_dim) for _ in range(layers))
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = nn.LayerNorm(d_model)

    def forward_with_state(self, x, states=None):
        """Process [batch, time, width] and return the state for the next segment."""
        if x.ndim != 3 or x.shape[1] == 0 or x.shape[-1] != self.d_model:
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
