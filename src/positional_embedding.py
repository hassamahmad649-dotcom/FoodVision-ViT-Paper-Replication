
import torch
import torch.nn as nn


class AddPositionEmbedding(nn.Module):
    def __init__(self, num_patches=196, embedding_dim=192):
        super().__init__()

        # Learnable CLS token
        self.cls_token = nn.Parameter(
            torch.randn(1, 1, embedding_dim)
        )

        # Learnable positional embeddings
        self.position_embedding = nn.Parameter(
            torch.randn(1, num_patches + 1, embedding_dim)
        )

    def forward(self, x):
        batch_size = x.shape[0]

        # Expand CLS token for each image
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)

        # Add CLS token to patch sequence
        x = torch.cat((cls_tokens, x), dim=1)

        # Add positional embeddings
        x = x + self.position_embedding

        return x


if __name__ == "__main__":

    dummy_patches = torch.randn(8, 196, 192)

    position_layer = AddPositionEmbedding()

    output = position_layer(dummy_patches)

    print("Patch input shape:", dummy_patches.shape)
    print("Output shape:", output.shape)
    print("CLS token shape:", position_layer.cls_token.shape)
    print("Position embedding shape:",
          position_layer.position_embedding.shape)
