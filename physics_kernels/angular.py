"""Kernel C: LCLS CookieBox 16-channel angular streaking forward kernel.

Reduced but physics-exact-in-structure model: single-photon XUV ionization
emits photoelectrons at rate I_xuv(t) into an angular distribution
P0(theta0) = 1 + beta cos^2(theta0 - theta_pol) (linearly polarized XUV) or
isotropic; a circularly polarized streaking field imposes a momentum kick
Delta p = A_circ(t_emit), rotating/shifting the final momentum. Final momentum

    p_f = p0(theta0, E0) + A(t_emit)

is deposited into (angle, energy) detector bins with differentiable soft
(linear) binning. The forward map is fully differentiable w.r.t. the XUV
emission rate, the streaking vector potential and the anisotropy.

Units: atomic units throughout; energies in Hartree, angles in rad.
"""
import torch


def soft_bin1d(x, centers, width):
    """Linear (triangular) soft-binning weights of positions x onto centers.

    x: (...,) positions; centers: (Nc,) bin centers; width scalar spacing.
    Returns weights (..., Nc) normalized so each x deposits total weight 1
    (edge bins may lose mass, which is physical: detector edges).
    """
    d = (x.unsqueeze(-1) - centers) / width  # (..., Nc)
    w = (1.0 - d.abs()).clamp_min(0.0)
    return w


def angular_streaking_trace(I_rate, t, A_vec, E0_centers, th0_centers, beta,
                            pol_angle, det_th, det_E):
    """Angular streaking spectrogram.

    I_rate: (Nt,) nonnegative XUV emission rate (proportional to envelope intensity).
    t:      (Nt,) time axis, a.u.
    A_vec:  (Nt, 2) real vector potential (Ax, Ay) of circular streaking field.
    E0_centers: (NE,) initial kinetic energies of photoelectrons (single-photon
                line plus bandwidth), a.u.
    th0_centers: (NTh0,) initial emission angles.
    beta:   scalar anisotropy parameter (0 = isotropic).
    pol_angle: scalar polarization direction of XUV.
    det_th: (N_th,) detector angle bin centers.
    det_E:  (N_E,) detector energy bin centers.
    Returns S: (N_th, N_E) nonnegative spectrogram.
    """
    dt = t[1] - t[0]
    # weights for initial distribution: (NE, NTh0)
    dth = th0_centers[1] - th0_centers[0] if th0_centers.numel() > 1 else 1.0
    angdist = 1.0 + beta * torch.cos(th0_centers - pol_angle) ** 2  # (NTh0,)
    angdist = angdist / angdist.sum()

    # mesh: for each (t, E0, th0): initial momentum
    p0mag = torch.sqrt(2.0 * E0_centers.clamp_min(1e-12))  # (NE,)
    cos0 = torch.cos(th0_centers)  # (NTh0,)
    sin0 = torch.sin(th0_centers)

    # p0 vectors: (NE, NTh0, 2)
    p0x = p0mag.unsqueeze(-1) * cos0.unsqueeze(0)
    p0y = p0mag.unsqueeze(-1) * sin0.unsqueeze(0)

    # final momentum: (Nt, NE, NTh0, 2)
    pfx = A_vec[:, 0].view(-1, 1, 1) + p0x.unsqueeze(0)
    pfy = A_vec[:, 1].view(-1, 1, 1) + p0y.unsqueeze(0)
    Ef = 0.5 * (pfx ** 2 + pfy ** 2)
    thf = torch.atan2(pfy, pfx)

    # emission weights: I_rate(t) * angdist(th0), uniform in E0 line shape
    w0 = I_rate.view(-1, 1, 1) * angdist.view(1, 1, -1) / E0_centers.numel()  # (Nt, NE, NTh0)

    # soft bin into detector angles/energies
    dthw = det_th[1] - det_th[0] if det_th.numel() > 1 else 1.0
    dEw = det_E[1] - det_E[0] if det_E.numel() > 1 else 1.0
    # wrap angle difference into [-pi, pi) handled by triangular weighting on
    # circular axis: compute min angular distance
    d = (thf.unsqueeze(-1) - det_th)  # (..., Nth)
    d = torch.atan2(torch.sin(d), torch.cos(d))
    wth = (1.0 - (d / dthw).abs()).clamp_min(0.0)  # (Nt, NE, NTh0, Nth)
    wE = soft_bin1d(Ef, det_E, dEw)                # (Nt, NE, NTh0, NEbins)

    # deposit: S[th, E] = sum w0 * wth * wE * dt
    S = torch.einsum("ijk,ijka,ijkb->ab", w0, wth, wE) * dt
    return S


def circular_streaking_A(t, A0, omega, phase0=0.0, envelope=None):
    """Circularly polarized streaking vector potential: counter-rotating components."""
    if envelope is None:
        envelope = torch.ones_like(t)
    Ax = A0 * envelope * torch.cos(omega * t + phase0)
    Ay = A0 * envelope * torch.sin(omega * t + phase0)
    return torch.stack([Ax, Ay], dim=-1)


class AngularKernel(torch.nn.Module):
    """Differentiable angular streaking forward model for 16ch x 128E CookieBox."""

    def __init__(self, device="cpu", dtype=torch.float32):
        super().__init__()
        self.beta = torch.nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))
        self.pol_angle = torch.nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))
        self.log_sigma_E = torch.nn.Parameter(torch.tensor(-2.0, device=device, dtype=dtype))
        self.background = torch.nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))

    def forward(self, I_rate, t, A_vec, E0_centers, th0_centers, det_th, det_E, mask=None):
        S = angular_streaking_trace(I_rate, t, A_vec, E0_centers, th0_centers,
                                    torch.nn.functional.softplus(self.beta),
                                    self.pol_angle, det_th, det_E)
        S = S + torch.nn.functional.softplus(self.background)
        if mask is not None:
            S = S * mask
        return S
