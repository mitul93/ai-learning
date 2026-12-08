import torch
from torch import nn


class AddClassEmbedding(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()

        # Single learnable class token: [1, 1, D]
        # Registered here, so it's trained, saved, and moved with .to(device)
        self.class_token = nn.Parameter(torch.ones(1, 1, embed_dim))

        # TODO : Initialize the values of learable parameters

    def forward(self, x):
        B = x.shape[0]

        # [1, 1, D] -> [B, 1, D] (expand shares memory, no copy)
        class_token = self.class_token.expand(B, -1, -1)

        # [B, N+1, D]
        return torch.cat((class_token, x), dim=1)
