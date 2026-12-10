"""SinBasis Networks baseline (arXiv:2505.06275v3 reproduction).

Supervised network with weights reparameterized as W~ = sin(W); trained on
fixed 128x128 synthetic streaking spectrograms in a purely supervised fashion
(no physics forward model). Implemented as both CNN and ViT variants for
ablation A1. Honest audit of its out-of-distribution behavior under delay
axis rescaling s > 1.
"""
import torch
import torch.nn as nn
import math


class SinLinear(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim) * 0.5)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        return torch.nn.functional.linear(x, torch.sin(self.weight), self.bias)


class SinConv2d(nn.Module):
    def __init__(self, cin, cout, k=3, padding=1):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(cout, cin, k, k) * 0.5)
        self.bias = nn.Parameter(torch.zeros(cout))

    def forward(self, x):
        return torch.nn.functional.conv2d(x, torch.sin(self.weight), self.bias, padding=1)


class SinBasisCNN(nn.Module):
    """Supervised CNN with sin-reparameterized weights: 128x128 spectrogram ->
    amplitude/phase of output frequency-domain field (n_out)."""

    def __init__(self, n_out=128, ch=32):
        super().__init__()
        self.c1 = SinConv2d(1, ch)
        self.c2 = SinConv2d(ch, 2 * ch)
        self.c3 = SinConv2d(2 * ch, 4 * ch)
        self.pool = nn.AvgPool2d(2)
        self.head = nn.Sequential(
            SinLinear(4 * ch * 16 * 16, 512), nn.GELU(),
            SinLinear(512, 2 * n_out))
        self.n_out = n_out

    def forward(self, S):
        """S: (B, 1, 128, 128) normalized spectrogram."""
        x = self.pool(torch.relu(self.c1(S)))   # 64
        x = self.pool(torch.relu(self.c2(x)))   # 32
        x = self.pool(torch.relu(self.c3(x)))   # 16 -> but input 128/8=16
        x = x.flatten(1)
        out = self.head(x).reshape(-1, 2, self.n_out)
        amp = torch.nn.functional.softplus(out[:, 0])
        phase = out[:, 1] * math.pi
        return dict(amp=amp, phase=phase)


class SinBasisViT(nn.Module):
    """ViT-style variant with sin-reparameterized linear maps, 16x16 patches."""

    def __init__(self, n_out=128, dim=192, depth=4, heads=4, patch=16, img=128):
        super().__init__()
        self.patch = patch
        n_patches = (img // patch) ** 2
        self.embed = SinLinear(patch * patch, dim)
        self.pos = nn.Parameter(torch.randn(1, n_patches, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, batch_first=True, dropout=0.0)
        self.tr = nn.TransformerEncoder(layer, depth)
        self.head = nn.Sequential(SinLinear(dim, dim), nn.GELU(), SinLinear(dim, 2 * n_out))
        self.n_out = n_out

    def forward(self, S):
        B = S.shape[0]
        p = self.patch
        x = S.squeeze(1).unfold(1, p, p).unfold(2, p, p)  # (B, nh, nw, p, p)
        x = x.permute(0, 1, 2, 3, 4).reshape(B, -1, p * p)
        x = self.embed(x) + self.pos
        x = self.tr(x).mean(1)
        out = self.head(x).reshape(-1, 2, self.n_out)
        return dict(amp=torch.nn.functional.softplus(out[:, 0]),
                    phase=out[:, 1] * math.pi)
