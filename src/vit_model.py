
import torch
import torch.nn as nn

from patch_embedding import PatchEmbedding
from positional_embedding import AddPositionEmbedding
from transformer_encoder import TransformerEncoderBlock


class VisionTransformer(nn.Module):
    def __init__(
        self,
        image_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=3,
        embedding_dim=192,
        num_heads=3,
        mlp_size=768,
        num_layers=4,
        dropout=0.1
    ):
        super().__init__()

        # Patch Embedding
        self.patch_embedding = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embedding_dim=embedding_dim
        )

        # CLS Token and Positional Embedding
        self.position_embedding = AddPositionEmbedding(
            num_patches=self.patch_embedding.num_patches,
            embedding_dim=embedding_dim
        )

        # Transformer Encoder Layers
        self.transformer_blocks = nn.Sequential(
            *[
                TransformerEncoderBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_size=mlp_size,
                    dropout=dropout
                )
                for _ in range(num_layers)
            ]
        )

        # Final Layer Normalization
        self.norm = nn.LayerNorm(embedding_dim)

        # Classification Head
        self.classifier = nn.Linear(
            embedding_dim,
            num_classes
        )

    def forward(self, x):

        x = self.patch_embedding(x)

        x = self.position_embedding(x)

        x = self.transformer_blocks(x)

        # Extract CLS token
        x = self.norm(x[:, 0])

        # Classification
        x = self.classifier(x)

        return x


if __name__ == "__main__":

    model = VisionTransformer()

    dummy_images = torch.randn(8, 3, 224, 224)

    outputs = model(dummy_images)

    print("Input shape:", dummy_images.shape)
    print("Output shape:", outputs.shape)

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("Model test successful!")
