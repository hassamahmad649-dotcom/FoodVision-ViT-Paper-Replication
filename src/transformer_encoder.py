
import torch
import torch.nn as nn


class TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        embedding_dim=192,
        num_heads=3,
        mlp_size=768,
        dropout=0.1
    ):
        super().__init__()

        # Layer Normalization before Attention
        self.norm1 = nn.LayerNorm(embedding_dim)

        # Multi-Head Self Attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Layer Normalization before MLP
        self.norm2 = nn.LayerNorm(embedding_dim)

        # MLP block
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, mlp_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_size, embedding_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):

        # Self Attention + Residual Connection
        normalized_x = self.norm1(x)

        attention_output, _ = self.attention(
            normalized_x,
            normalized_x,
            normalized_x
        )

        x = x + attention_output

        # MLP + Residual Connection
        x = x + self.mlp(self.norm2(x))

        return x


if __name__ == "__main__":

    dummy_input = torch.randn(8, 197, 192)

    encoder = TransformerEncoderBlock()

    output = encoder(dummy_input)

    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Number of attention heads:", 3)
    print("Embedding dimension:", 192)
