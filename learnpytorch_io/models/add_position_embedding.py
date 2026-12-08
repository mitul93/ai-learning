import torch
from torch import nn
from torch.nn.modules.lazy import LazyModuleMixin
from torch.nn.parameter import UninitializedParameter


class AddPositionEmbedding(nn.Module):
    def __init__(self, num_patch, embed_dim):
        super().__init__()

        # [1, N+1, D]
        self.pos_embed = nn.Parameter(
            torch.ones(1, num_patch + 1, embed_dim),
            requires_grad=True,
        )  # make sure it's learnable

    def forward(self, x):
        # [1, N+1, D]
        return x + self.pos_embed


class AddPositionEmbeddingLazy(LazyModuleMixin, nn.Module):
    def __init__(self):
        super().__init__()
        # shape is unknown until the first input arrives
        self.pos_embed = UninitializedParameter()

    def initialize_parameters(self, x):
        # called automatically (via a pre-forward hook) on the first call
        if self.has_uninitialized_params():
            with torch.no_grad():
                # x: [B, N+1, D] -> pos_embed: [1, N+1, D]
                self.pos_embed.materialize((1, x.shape[1], x.shape[2]))
                nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        return x + self.pos_embed
