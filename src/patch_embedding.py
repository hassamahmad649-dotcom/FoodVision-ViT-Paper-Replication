
import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    def __init__(
        self,
        image_size=224,
        patch_size=16,
        in_channels=3,
        embedding_dim=192
    ):
        super().__init__()

        self.image_size = image_size
        self.patch_size = patch_size

        self.num_patches = (image_size // patch_size) ** 2

        # Convert image patches into embedding vectors
        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embedding_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        # Input: [batch, channels, height, width]

        x = self.projection(x)

        # Flatten spatial dimensions
        x = x.flatten(2)

        # Change shape to [batch, patches, embedding_dim]
        x = x.transpose(1, 2)

        return x


if __name__ == "__main__":

    # Test Patch Embedding
    dummy_images = torch.randn(8, 3, 224, 224)

    patch_embedding = PatchEmbedding()

    output = patch_embedding(dummy_images)

    print("Input shape:", dummy_images.shape)
    print("Output shape:", output.shape)
    print("Number of patches:", patch_embedding.num_patches)
    print("Embedding dimension:", output.shape[-1])
