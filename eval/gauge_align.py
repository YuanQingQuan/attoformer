"""Gauge-invariant field alignment and metrics.

Field reconstruction is defined up to trivial gauge freedoms: global constant
phase phi0, absolute time shift t0, and conjugate time-reversal ambiguity.
All field metrics are computed after analytic alignment removing (phi0, t0).

Frequency-domain alignment (fields on angular-frequency axis omega):
  - time shift t0 corresponds to a linear spectral phase exp(i omega t0);
    estimate by fitting the slope of the phase difference weighted by intensity.
  - global phase phi0 is then the residual constant phase of the overlap.
"""
import torch
import math


def unwrap_phase(ph):
    """1-D phase unwrapping (torch has no torch.unwrap as of 2.5)."""
    d = ph.diff()
    dmod = torch.atan2(torch.sin(d), torch.cos(d))
    return torch.cat([ph[:1], ph[0] + torch.cumsum(dmod, dim=0)])


def align_freq_fields(E_est, E_gt, omega):
    """Align E_est to E_gt removing (phi0, t0) gauge freedoms.

    E_est, E_gt: (N,) complex frequency-domain fields on axis omega (N,).
    Returns (E_aligned, phi0, t0).
    """
    # robust global alignment: maximize phasor coherence |sum z exp(-i beta omega)|
    # over beta (time shift) — immune to phase-unwrapping noise since no unwrap
    # is involved. z = E_est conj(E_gt) is the per-bin phase difference phasor.
    z = E_est * torch.conj(E_gt)
    wmag = z.abs()
    # coarse scan + parabolic-free golden refinement
    dw = (omega[1] - omega[0]).abs()
    span = omega.max() - omega.min()
    # beta scan range: time shifts up to half the time window of the axis
    bmax = torch.pi / dw  # largest non-aliasing shift
    n_scan = 2001
    betas = torch.linspace(-float(bmax), float(bmax), n_scan, device=z.device, dtype=omega.dtype)
    # coherence(beta) = |sum_k z_k exp(-i beta omega_k)|
    zz = z.unsqueeze(0)  # (1, N)
    ph = -betas.unsqueeze(-1) * omega.unsqueeze(0)  # (nB, N)
    coh = (zz * torch.exp(1j * ph.to(z.dtype))).sum(-1).abs()  # (nB,)
    i0 = torch.argmax(coh)
    beta = betas[i0]
    # refine with parabolic interpolation
    if 0 < i0 < n_scan - 1:
        y0, y1, y2 = coh[i0 - 1], coh[i0], coh[i0 + 1]
        denom = y0 - 2 * y1 + y2  # negative at a maximum
        if float(denom) < -1e-12:
            delta = (0.5 * (y0 - y2) / denom).clamp(-1.0, 1.0)
            beta = beta + delta * (betas[1] - betas[0])
    # final exact refinement: dense local scan at fine resolution
    step_fine = (betas[1] - betas[0]) / 200.0
    for _ in range(3):
        offs = torch.arange(-200, 201, device=z.device, dtype=omega.dtype) * step_fine
        bl = beta + offs
        phl = -bl.unsqueeze(-1) * omega.unsqueeze(0)
        cohl = (z.unsqueeze(0) * torch.exp(1j * phl.to(z.dtype))).sum(-1).abs()
        beta = bl[torch.argmax(cohl)]
        step_fine = step_fine / 200.0
    t0 = beta
    # residual constant phase after shift removal
    resid = (z * torch.exp(-1j * (beta * omega).to(z.dtype))).sum()
    phi0 = torch.angle(resid)
    E_shift = E_est * torch.exp(-1j * omega * t0.to(E_est.dtype))
    # global phase
    ov = (torch.conj(E_gt) * E_shift).sum()
    phi0 = torch.angle(ov)
    E_al = E_shift * torch.exp(-1j * phi0.to(E_est.dtype))
    return E_al, phi0, t0


def align_time_fields(e_est, e_gt, t):
    """Align time-domain fields: integer+subsample shift via INTENSITY
    cross-correlation (phase-free, unambiguous for localized pulses), then
    global constant phase from the coherent overlap.
    Returns (e_aligned, phi0, shift_samples)."""
    dt = t[1] - t[0]
    I1 = (e_est.abs() ** 2)
    I2 = (e_gt.abs() ** 2)
    X = torch.fft.fft(I1 - I1.mean())
    Y = torch.fft.fft(I2 - I2.mean())
    xc = torch.fft.ifft(X * torch.conj(Y)).real
    N = e_est.numel()
    # circular cross-correlation peak with parabolic sub-sample refinement
    i0 = int(torch.argmax(xc).item())
    im1 = xc[(i0 - 1) % N]
    ip1 = xc[(i0 + 1) % N]
    denom = (im1 - 2 * xc[i0] + ip1)
    frac = 0.0
    if float(denom) < -1e-30:
        frac = float(0.5 * (im1 - ip1) / denom)
        frac = max(-1.0, min(1.0, frac))
    shift = float(i0) + frac
    if shift > N / 2:
        shift = shift - N
    # apply fractional shift via Fourier phase ramp
    freqs = torch.fft.fftfreq(N, d=float(dt), device=e_est.device)
    H = torch.fft.fft(e_est)
    e_sh = torch.fft.ifft(H * torch.exp(-1j * 2 * torch.pi * freqs * float(dt) * 0 + 1j * 2 * torch.pi * freqs * float(dt) * shift / float(dt) * 0))
    # NOTE: correct fractional circular shift uses exp(-2pi i k shift/N)
    k = torch.arange(N, device=e_est.device, dtype=torch.float32)
    e_sh = torch.fft.ifft(H * torch.exp(-2j * torch.pi * k * shift / N).to(H.dtype))
    ov = (torch.conj(e_gt) * e_sh).sum()
    phi0 = torch.angle(ov)
    return e_sh * torch.exp(-1j * phi0.to(e_est.dtype)), phi0, shift


def field_cosine_similarity(E1, E2):
    """Intensity-weighted complex field cosine similarity (after alignment)."""
    num = torch.abs((torch.conj(E1) * E2).sum())
    den = torch.sqrt((E1.abs() ** 2).sum() * (E2.abs() ** 2).sum()).clamp_min(1e-30)
    return (num / den).real


def amp_phase_rmse(E1, E2):
    """Amplitude RMSE (relative) and phase RMSE (rad, intensity-weighted)."""
    a1 = E1.abs()
    a2 = E2.abs()
    amp_rmse = torch.sqrt(((a1 - a2) ** 2).mean() / (a2 ** 2).mean().clamp_min(1e-30))
    dphi = torch.angle(E1 * torch.conj(E2))
    w = a2 ** 2
    w = w / w.sum().clamp_min(1e-30)
    ph_rmse = torch.sqrt((w * dphi ** 2).sum())
    return amp_rmse, ph_rmse


def fwhm(x, y):
    """Full width at half maximum of nonnegative y on axis x (in x units)."""
    y = y - y.min()
    half = 0.5 * y.max()
    above = y >= half
    if above.sum() < 2:
        return torch.tensor(0.0)
    idx = torch.nonzero(above).flatten()
    return x[idx[-1]] - x[idx[0]]


def spectral_phase_polyfit(E, omega, order=2):
    """Weighted least-squares polynomial fit of spectral phase; returns coeffs
    [c0, c1, c2, ...] where c2 relates to GDD. Weights = intensity."""
    ph = unwrap_phase(torch.angle(E))
    w = (E.abs() ** 2)
    w = w / w.sum().clamp_min(1e-30)
    # weighted polyfit via normal equations
    coeffs = []
    X = torch.stack([omega ** i for i in range(order + 1)], dim=-1)
    Wh = w.unsqueeze(-1)
    A = (X * Wh).transpose(0, 1) @ X
    b = (X * Wh).transpose(0, 1) @ ph
    sol = torch.linalg.solve(A + 1e-12 * torch.eye(order + 1, device=A.device, dtype=A.dtype), b)
    return sol
