"""SSD baseline (Liu et al., Photonics 2026 reproduction).

Self-supervised implicit physics field: a random-Fourier-feature coordinate
MLP (7 layers, width 256) outputs the complex XUV field as a function of time
coordinate; per-example optimization against the exact no-CMA SFA forward
projection with L2 loss. Optionally with/without satellite "w/oT" variants.
Every test trace is optimized from scratch (minutes per trace), which is the
key cost this baseline incurs vs. amortized AttoFormer.
"""
import torch
import torch.nn as nn
import math


class RFFMLP(nn.Module):
    """7-layer 256-wide RFF coordinate MLP per SSD paper."""

    def __init__(self, n_freqs=64, width=256, depth=7, t_scale=1.0):
        super().__init__()
        B = torch.randn(n_freqs) * t_scale
        self.register_buffer("B", B)
        layers = [nn.Linear(2 * n_freqs, width), nn.GELU()]
        for _ in range(depth - 2):
            layers += [nn.Linear(width, width), nn.GELU()]
        layers += [nn.Linear(width, 2)]
        self.net = nn.Sequential(*layers)

    def forward(self, t):
        """t: (Nt,) normalized coordinate in [-1,1]. Returns complex field (Nt,)."""
        x = 2 * math.pi * t.unsqueeze(-1) * self.B
        feat = torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
        out = self.net(feat)
        return torch.complex(out[..., 0], out[..., 1])


def ssd_reconstruct(S_meas, t, p, tau, A_ir, Ip, E_axis=None, lr=3e-3,
                    n_steps=1500, seed=0, verbose=False, width=256, depth=7,
                    device="cpu", dtype=torch.float32):
    """Per-trace SSD reconstruction. Returns (field, loss_hist, walltime)."""
    import time
    torch.manual_seed(seed)
    cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
    t01 = 2 * (t - t.min()) / (t.max() - t.min()) - 1.0
    model = RFFMLP(width=width, depth=depth).to(device=device, dtype=dtype)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    from physics_kernels.sfa import sfa_streaking_trace
    Sm = S_meas.to(device=device, dtype=dtype)
    scale = Sm.max().clamp_min(1e-12)
    Smn = Sm / scale

    losses = []
    t0 = time.time()
    for step in range(n_steps):
        opt.zero_grad()
        E = model(t01.to(device))
        E = E / E.abs().max().clamp_min(1e-12)
        S_pred = sfa_streaking_trace(E.to(cdtype), t.to(device), p.to(device),
                                     tau.to(device), A_ir.to(device), Ip)
        S_pred = S_pred / S_pred.max().clamp_min(1e-12)
        loss = ((S_pred - Smn) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if verbose and step % 200 == 0:
            print(f"step {step} loss {loss.item():.3e}")
    walltime = time.time() - t0
    with torch.no_grad():
        E = model(t01.to(device))
    return E.detach().cpu(), losses, walltime
