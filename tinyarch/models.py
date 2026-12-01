"""Bước 3 · các kiến trúc khác để thử thay CNN: RNN/LSTM/GRU (đọc ảnh từng hàng), CNN + attention, ViT, Mamba.
Cùng cỡ ~13-25k tham số. raw_mlp và cnn ở tinyarch/raw.py, tinyarch/conv.py.

Image models read x as 1x28x28. Sequence models read the image row by row: 28 steps x 28 pixels
("đọc từng hàng, trả lời ở hàng cuối"), so they must carry what they saw in a state.
"""
import torch
import torch.nn as nn
from .attention import TransformerBlock
from .mamba import MambaBlock
from .raw import RawMLP
from .conv import CNN


def conv_stem(c1=16, c2=32):
    """28x28 -> 7x7 feature map with c2 channels."""
    return nn.Sequential(
        nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))


class CNNAttention(nn.Module):
    """Same conv stem, then ONE self-attention block over the 7x7 = 49 positions."""
    def __init__(self, c=32):
        super().__init__()
        self.stem = conv_stem(16, c)
        self.pos = nn.Parameter(torch.zeros(1, 49, c))
        self.block = TransformerBlock(c, heads=2)
        self.norm = nn.LayerNorm(c)
        self.head = nn.Linear(c, 10)

    def forward(self, x):
        t = self.stem(x).flatten(2).transpose(1, 2) + self.pos    # (B, 49, c)
        return self.head(self.norm(self.block(t)).mean(1))


class TinyViT(nn.Module):
    """Patches 4x4 -> 49 tokens, no convolution after the patch embedding."""
    def __init__(self, dim=32, depth=2, patch=4):
        super().__init__()
        self.embed = nn.Conv2d(1, dim, patch, stride=patch)       # = linear projection of each patch
        n = (28 // patch) ** 2
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02)
        self.blocks = nn.Sequential(*[TransformerBlock(dim, heads=2) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        return self.head(self.norm(self.blocks(t)).mean(1))


def rows(x):
    """1x28x28 image -> sequence of 28 rows, each a 28-vector."""
    return x.squeeze(1)


class RowRNN(nn.Module):
    def __init__(self, cell="lstm", hidden=64):
        super().__init__()
        rnn = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(28, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 10)

    def forward(self, x):
        out, _ = self.rnn(rows(x))
        return self.head(out[:, -1])                              # answer after the last row


class RowMamba(nn.Module):
    def __init__(self, dim=32, depth=2, d_state=8):
        super().__init__()
        self.inp = nn.Linear(28, dim)
        self.blocks = nn.ModuleList([MambaBlock(dim, d_state) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        h = self.inp(rows(x))
        for n, b in zip(self.norms, self.blocks):
            h = h + b(n(h))                                       # residual, pre-norm
        return self.head(h[:, -1])


class RowTransformer(nn.Module):
    """Rows as tokens with a causal mask would be fairer; this one sees all rows at once."""
    def __init__(self, dim=32, depth=2):
        super().__init__()
        self.inp = nn.Linear(28, dim)
        self.pos = nn.Parameter(torch.randn(1, 28, dim) * 0.02)
        self.blocks = nn.Sequential(*[TransformerBlock(dim, heads=2) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        return self.head(self.norm(self.blocks(self.inp(rows(x)) + self.pos)).mean(1))


MODELS = {
    "raw_mlp": lambda **k: RawMLP(),
    "cnn": lambda **k: CNN(**k),
    "cnn_attn": lambda **k: CNNAttention(),
    "vit": lambda **k: TinyViT(),
    "rnn": lambda **k: RowRNN("rnn", 96),
    "lstm": lambda **k: RowRNN("lstm", 64),
    "gru": lambda **k: RowRNN("gru", 72),
    "mamba": lambda **k: RowMamba(),
    "row_tf": lambda **k: RowTransformer(),
}

FAMILY = {"raw_mlp": "MLP", "cnn": "CNN", "cnn_attn": "CNN+attention", "vit": "Transformer",
          "rnn": "recurrence", "lstm": "recurrence", "gru": "recurrence", "mamba": "state-space",
          "row_tf": "Transformer"}


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
