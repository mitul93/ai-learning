from torch import nn

from learnpytorch_io.models.add_class_embedding import AddClassEmbedding
from learnpytorch_io.models.add_position_embedding import AddPositionEmbeddingLazy
from learnpytorch_io.models.patch_embedding import PatchEmbeddingLazy


class ImageEmbedding(nn.Module):
    def __init__(self, patch_size, embed_dim):
        super().__init__()

        # convert image to patch embeddings
        self.patch_embedding_lazy = PatchEmbeddingLazy(
            patch_size=patch_size, embed_dim=embed_dim
        )

        # add class embeddings
        self.add_class_embedding = AddClassEmbedding(embed_dim=embed_dim)
        # add position embeddings
        self.add_position_embedding = AddPositionEmbeddingLazy()

        self.image_embedding = nn.Sequential(
            self.patch_embedding_lazy,
            self.add_class_embedding,
            self.add_position_embedding,
        )

    def forward(self, x):
        return self.image_embedding(x)
