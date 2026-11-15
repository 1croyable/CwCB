from dataclasses import dataclass


@dataclass(frozen=True)
class RayBindConfig:
    d_model: int
    heads: int
    layers: int
    ffn_dim: int
    rays: int = 8
    binding_dim: int = 8

    def __post_init__(self):
        if min(self.d_model, self.heads, self.layers, self.ffn_dim, self.rays) < 1:
            raise ValueError("Model dimensions and layer count must be positive.")
        if self.d_model % self.heads:
            raise ValueError("d_model must be divisible by heads.")
        if not 2 <= self.binding_dim <= self.head_dim + 1:
            raise ValueError("binding_dim must be between 2 and head_dim + 1.")
        if self.rays < 2:
            raise ValueError("The two-coordinate history projection needs at least two rays.")

    @property
    def head_dim(self):
        return self.d_model // self.heads
