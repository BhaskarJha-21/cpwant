"""Forward surrogates: layout -> complex S11(f).

Two architectures (compared in the paper):
* ``CNNSurrogate``  - residual CNN on the structured design image
* ``TokenTransformerSurrogate`` - transformer encoder over the half-grid
  tokens with 2-D positional embeddings (exploits the same token
  representation the generator uses)

Both end in a *passive* complex head: |S11| < 1 by construction, so the
surrogate can never predict a non-physical reflection gain.
An ensemble of independently seeded models gives epistemic uncertainty for
active learning and for candidate ranking.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PassiveHead(nn.Module):
    """Maps features to complex S11 with |S11| = tanh(|z|) < 1."""

    def __init__(self, d_in: int, n_freq: int, hidden: int = 512):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 2 * n_freq))
        self.n_freq = n_freq

    def forward(self, h):
        z = self.mlp(h).view(-1, self.n_freq, 2)
        mag = torch.linalg.vector_norm(z, dim=-1, keepdim=True).clamp_min(1e-6)
        return z * torch.tanh(mag) / mag          # (B, F, 2) real/imag


def to_db(s: torch.Tensor, floor: float = -40.0) -> torch.Tensor:
    mag2 = (s ** 2).sum(-1).clamp_min(10 ** (floor / 10))
    return 10 * torch.log10(mag2)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1); self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1); self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        return F.gelu(x + self.b2(self.c2(F.gelu(self.b1(self.c1(x))))))


class CNNSurrogate(nn.Module):
    def __init__(self, img_hw: tuple[int, int], n_freq: int, width: int = 64, blocks: int = 4):
        super().__init__()
        H, W = img_hw
        # 3 input channels: metal, normalised row, normalised column
        self.register_buffer("coords", torch.stack(torch.meshgrid(
            torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")))
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, padding=1), nn.GELU())
        self.body = nn.Sequential(*[ResBlock(width) for _ in range(blocks)])
        self.reduce = nn.Conv2d(width, 16, 1)
        self.head = PassiveHead(16 * H * W, n_freq)

    def forward(self, img):  # img (B, H, W)
        x = torch.cat([img[:, None], self.coords.expand(img.shape[0], -1, -1, -1)], 1)
        x = self.reduce(self.body(self.stem(x)))
        return self.head(x.flatten(1))


class TokenTransformerSurrogate(nn.Module):
    def __init__(self, ds, n_freq: int, d: int = 128, layers: int = 4, heads: int = 4):
        super().__init__()
        from .positions import token_positions
        pos = token_positions(ds)                       # (T, 3): region,row,col
        self.register_buffer("pos", torch.as_tensor(pos, dtype=torch.long))
        self.tok = nn.Embedding(2, d)
        self.reg = nn.Embedding(2, d); self.row = nn.Embedding(32, d); self.col = nn.Embedding(32, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = PassiveHead(d, n_freq)

    def forward(self, tokens):  # (B, T) int
        p = self.pos
        x = self.tok(tokens) + self.reg(p[:, 0]) + self.row(p[:, 1]) + self.col(p[:, 2])
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1)
        return self.head(self.enc(x)[:, 0])


def surrogate_loss(pred, s11_ri, s11_db, w_db: float = 0.02):
    """Complex MSE + small dB term (dB emphasises resonance depth/position)."""
    return F.mse_loss(pred, s11_ri) + w_db * F.mse_loss(to_db(pred), s11_db)
