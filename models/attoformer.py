"""AttoFormer: continuous-coordinate spectral-temporal cross-attention network.

Architecture (spec section 4.1):
  - input: set of observed points {(x_i, y_i, S_i)} for arbitrary-resolution,
    non-uniform, missing-data spectrograms (no fixed-grid resize).
  - dual-scale 2D random Fourier features coordinate encoding
    gamma(x,y) = [sin(2pi B [x,y]), cos(2pi B [x,y])], optional SinBasis
    reparameterized frontend (W~ = sin(W)) as ablation.
  - N=128 learnable latent tokens (dim D=192) cross-attend to observed points;
    L=6 pre-LN self-attention layers; modality-conditioned decoder outputs
    spectral amplitude/phase of the target complex field.

Model size target 3M-8M params, float32 only.
"""
import torch
import torch.nn as nn
import math


class RFFEncoder(nn.Module):
    """Multi-scale 2D random Fourier features for continuous coordinates."""

    def __init__(self, n_freqs=32, scales=(0.5, 1.0, 2.0, 4.0), out_dim=192, sinbasis=False):
        super().__init__()
        self.n_freqs = n_freqs
        self.scales = scales
        B = torch.randn(len(scales) * n_freqs, 2)
        for i, s in enumerate(scales):
            B[i * n_freqs:(i + 1) * n_freqs] *= s
        self.register_buffer("B", B)
        in_dim = 2 * len(scales) * n_freqs + 1  # +1 for signal value
        if sinbasis:
            self.proj = SinLinear(in_dim, out_dim)
        else:
            self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, coords, values):
        """coords: (B, Npts, 2) normalized to [-1,1]; values: (B, Npts, 1)."""
        x = 2 * math.pi * coords @ self.B.t()  # (B, Npts, nf)
        feat = torch.cat([torch.sin(x), torch.cos(x), values], dim=-1)
        return self.proj(feat)


class SinLinear(nn.Module):
    """Linear layer with sin-reparameterized weights W~ = sin(W) (SinBasis)."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim) * 0.5)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        return torch.nn.functional.linear(x, torch.sin(self.weight), self.bias)


class CrossAttention(nn.Module):
    def __init__(self, dim, heads=4, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, latents, points, mask=None):
        B, N, D = latents.shape
        q = self.q(self.norm_q(latents)).reshape(B, N, self.heads, D // self.heads).transpose(1, 2)
        kv = self.kv(self.norm_kv(points)).reshape(B, -1, 2, self.heads, D // self.heads)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            att = att + mask.unsqueeze(1).unsqueeze(1) * (-1e9)
        att = self.drop(att.softmax(-1))
        x = (att @ v).transpose(1, 2).reshape(B, N, D)
        return latents + self.out(x)


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim, heads=4, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x):
        h = self.norm(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x


class AttoFormer(nn.Module):
    """Continuous-coordinate physics-amortized inversion network.

    forward(coords, values) -> dict with frequency-domain complex field
    prediction (amp, phase on a fixed internal frequency axis) plus optional
    auxiliary outputs (gate coefficients, IRF width, dipole coefficients).
    """

    def __init__(self, dim=192, n_latents=128, n_layers=6, heads=4,
                 n_freqs=32, scales=(0.5, 1.0, 2.0, 4.0), sinbasis=False,
                 n_out_freq=128, modalities=("sfa", "aofrog", "angular")):
        super().__init__()
        self.enc = RFFEncoder(n_freqs, scales, dim, sinbasis)
        self.latents = nn.Parameter(torch.randn(1, n_latents, dim) * 0.02)
        self.cross = CrossAttention(dim, heads)
        self.blocks = nn.ModuleList([SelfAttentionBlock(dim, heads) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(dim)
        self.mod_embed = nn.Embedding(len(modalities), dim)
        self.modalities = list(modalities)
        self.n_out_freq = n_out_freq
        # decoder: latents -> amp/phase on output frequency grid
        self.head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2 * n_out_freq))
        # aux heads: gate coefficients (low-order), irf, dipole
        self.gate_head = nn.Linear(dim, 2 * 3 * n_out_freq // 4)
        self.irf_head = nn.Linear(dim, 1)
        self.dip_head = nn.Linear(dim, 6)

    def forward(self, coords, values, modality="sfa", mask=None):
        """coords (B,Npts,2) in [-1,1]; values (B,Npts,1); mask (B,Npts) True=valid."""
        B = coords.shape[0]
        pts = self.enc(coords, values)
        lat = self.latents.expand(B, -1, -1)
        midx = torch.tensor([self.modalities.index(modality)], device=coords.device)
        lat = lat + self.mod_embed(midx).unsqueeze(0)
        key_mask = None
        if mask is not None:
            key_mask = (~mask).float()  # additive -inf positions
        x = self.cross(lat, pts, key_mask)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_out(x)
        pooled = x.mean(1)
        out = self.head(pooled).reshape(B, 2, self.n_out_freq)
        if modality == "aofrog_ri":
            # real/imag output head: smooth parameterization without phase
            # wrapping or amp/phase singularity (kernel-B inverse map).
            return dict(re=out[:, 0], im=out[:, 1], amp=out[:, 0].abs() + 1e-9,
                        phase=torch.zeros_like(out[:, 1]),
                        gate=self.gate_head(pooled), irf=self.irf_head(pooled),
                        dip=self.dip_head(pooled), latents=x)
        amp = torch.nn.functional.softplus(out[:, 0])
        # unbounded phase: chirped pulses accumulate spectral phase over many
        # radians; tanh saturation would cap the representable chirp.
        phase = out[:, 1] * math.pi
        gate = self.gate_head(pooled)
        irf = self.irf_head(pooled)
        dip = self.dip_head(pooled)
        return dict(amp=amp, phase=phase, gate=gate, irf=irf, dip=dip, latents=x)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = AttoFormer()
    print("params:", count_params(m) / 1e6, "M")
    c = torch.rand(2, 512, 2) * 2 - 1
    v = torch.rand(2, 512, 1)
    out = m(c, v)
    print("amp", out["amp"].shape, "phase", out["phase"].shape)
