"""Kernel A: exact strong-field-approximation (SFA) attosecond streaking kernel.

No central-momentum approximation (CMA). Implements

    S(p, tau) = | -i ∫ dt E_xuv(t - tau) d_eff(p + A_ir(t))
                     exp(-i Phi_V(p, t) + i Ip t) |^2
    Phi_V(p, t) = -∫_t^inf dt' (1/2) [p + A_ir(t')]^2

plus differentiable instrument response (IRF) energy convolution, additive
background, and a low-order Legendre dipole correction. All operations are
pure PyTorch and differentiable w.r.t. the field parameters, the IRF width
and the dipole coefficients. Dtype-agnostic: run in float32/complex64 in
production, float64/complex128 for gradcheck.
"""
import torch


def cumulative_trapezoid_right(y, x):
    """Reversed cumulative trapezoidal integral: out[i] = ∫_{x[i]}^{x[-1]} y dx.

    y, x: (..., Nt) with x ascending. Pure torch, differentiable.
    """
    dx = x[..., 1:] - x[..., :-1]
    trap = 0.5 * (y[..., 1:] + y[..., :-1]) * dx
    # integral from the right: out[i] = sum_{j>=i} trap[j]
    rev = torch.flip(torch.cumsum(torch.flip(trap, dims=[-1]), dim=-1), dims=[-1])
    # pad a zero at the right end so out has the same length as x
    zero = torch.zeros_like(rev[..., :1])
    return torch.cat([rev, zero], dim=-1)


def volkov_phase(p, t, A):
    """Volkov phase Phi_V(p, t) = -∫_t^inf (1/2)(p + A(t'))^2 dt'.

    p: (Np,) real; t: (Nt,) ascending real; A: (Nt,) real vector potential.
    Returns Phi of shape (Np, Nt). Undefined constant absorbed; the linear
    free-electron term (physical) is retained by integrating to the window end.
    """
    # integrand Q[p, t'] = 0.5 (p + A)^2, shape (Np, Nt)
    Q = 0.5 * (p.unsqueeze(-1) + A.unsqueeze(0)) ** 2
    integ = cumulative_trapezoid_right(Q, t.expand_as(Q) if t.dim() == 1 and Q.dim() == 2 else t)
    return -integ


def xuv_field_time(E_freq, t, omega0):
    """Inverse-Fourier a complex frequency-domain field to the time domain.

    E_freq: (..., Nf) complex spectrum on angular-frequency axis centered at
    omega0 with spacing domega. Time representation is the analytic envelope
    around carrier omega0: E(t) = IFFT(E_freq) exp(-i omega0 t) convention is
    handled by the caller; here we return the envelope only.
    """
    # torch.ifft uses exp(+i omega t) convention for the inverse transform.
    return torch.fft.ifft(torch.fft.ifftshift(E_freq, dim=-1), dim=-1)


def hydrogenic_dipole(k):
    """Hydrogenic 1s photoionization dipole magnitude shape (up to constants).

    d0(k) = k / (1 + k^2)^3  — a standard hydrogenic form capturing the
    low-energy rise and high-energy power-law decay.
    """
    return k / (1.0 + k ** 2) ** 3


def dipole_correction(k, kref, coeffs_re, coeffs_im):
    """Low-order Legendre dipole correction.

    d_eff(k) = d0(k) exp( sum_n c_n P_n(ktilde) + i sum_n phi_n P_n(ktilde) )
    ktilde = k/kref mapped to [-1, 1] via tanh-free linear clamp scaling.
    coeffs_re, coeffs_im: (3,) coefficients for P1..P3.
    """
    x = (k / kref).clamp(-1.5, 1.5)
    P1 = x
    P2 = 0.5 * (3.0 * x ** 2 - 1.0)
    P3 = 0.5 * (5.0 * x ** 3 - 3.0 * x)
    basis = torch.stack([P1, P2, P3], dim=0)  # (3, ...) broadcastable
    cre = coeffs_re.reshape(3, *([1] * (x.dim())))
    cim = coeffs_im.reshape(3, *([1] * (x.dim())))
    mag = (basis * cre).sum(0)
    pha = (basis * cim).sum(0)
    return torch.exp(mag + 1j * pha)


def sfa_streaking_trace(E_env, t, p, tau, A_ir, Ip, d_eff_fn=None):
    """Exact no-CMA SFA streaking trace.

    Args:
        E_env: (Nt,) complex — XUV envelope in time domain on grid t (analytic
               signal envelope, carrier removed; Ip term accounts for carrier).
        t:     (Nt,) real ascending, a.u.
        p:     (Np,) real final momenta, a.u.
        tau:   (Ntau,) real delays, a.u.
        A_ir:  (Nt,) real IR vector potential on grid t.
        Ip:    scalar ionization potential, a.u.
        d_eff_fn: callable k -> complex dipole, default hydrogenic_dipole.
    Returns:
        S: (Np, Ntau) real nonnegative streaking spectrogram.
    """
    Nt = t.numel()
    dt = t[1] - t[0]
    cdtype = torch.complex64 if E_env.dtype in (torch.float32, torch.complex64) else torch.complex128

    # Volkov phase on (p, t) grid: (Np, Nt)
    Phi = volkov_phase(p, t, A_ir)
    kappa = p.unsqueeze(-1) + A_ir.unsqueeze(0)  # asymptotic momentum at emission (Np, Nt)
    if d_eff_fn is None:
        d_eff = hydrogenic_dipole(kappa.abs()).to(cdtype)
    else:
        d_eff = d_eff_fn(kappa.abs()).to(cdtype)

    # g[p, t] = d_eff(kappa) exp(-i Phi + i Ip t)
    phase = -Phi + Ip * t.unsqueeze(0)
    g = d_eff * torch.exp(1j * phase.to(cdtype))

    # amp(p, tau) = ∫ dt g(p, t) E(t - tau) — a cross-correlation, NOT a
    # convolution; implement as an exact finite-sum matmul with linearly
    # interpolated shifted field. Cost Np*Nt*Ntau complex MACs, trivial on GPU.
    # Build shifted field matrix Es[t, tau] = E(t - tau), zero outside window.
    shift = (t.unsqueeze(-1) - tau.unsqueeze(0) - t[0]) / dt  # (Nt, Ntau) float index
    idx0 = torch.floor(shift)
    frac = (shift - idx0).to(cdtype)
    i0 = idx0.long()
    i1 = i0 + 1
    valid0 = (i0 >= 0) & (i0 < Nt)
    valid1 = (i1 >= 0) & (i1 < Nt)
    i0c = i0.clamp(0, Nt - 1)
    i1c = i1.clamp(0, Nt - 1)
    E0 = torch.where(valid0, E_env[i0c], torch.zeros((), dtype=cdtype, device=E_env.device))
    E1 = torch.where(valid1, E_env[i1c], torch.zeros((), dtype=cdtype, device=E_env.device))
    Es = E0 * (1.0 - frac) + E1 * frac  # (Nt, Ntau)

    amp = torch.matmul(g, Es) * dt  # (Np, Ntau)
    return (amp.real ** 2 + amp.imag ** 2)


def gaussian_irf_kernel(dE, sigma_E):
    """Normalized Gaussian IRF kernel on energy-offset axis dE."""
    k = torch.exp(-0.5 * (dE / sigma_E) ** 2)
    return k / k.sum()


def convolve_irf_energy(S, dE_axis, sigma_E, background=0.0):
    """Convolve spectrogram along the energy axis (dim 0) with Gaussian IRF.

    S: (Ne, Ntau); sigma_E: positive scalar tensor. Circular padding avoided by
    using reflect padding.
    """
    Ne = S.shape[0]
    dk = torch.arange(-(Ne // 2), Ne // 2 + 1, device=S.device, dtype=S.dtype)
    dE = (dE_axis[1] - dE_axis[0]) * dk
    k1d = gaussian_irf_kernel(dE, sigma_E)
    if k1d.numel() % 2 == 0:
        k1d = k1d[:-1]
        k1d = k1d / k1d.sum()
    pad = k1d.numel() // 2
    x = S.transpose(0, 1).unsqueeze(1)  # (Ntau, 1, Ne)
    xp = torch.nn.functional.pad(x, (pad, pad), mode="reflect")
    w = k1d.reshape(1, 1, -1)
    y = torch.nn.functional.conv1d(xp, w)
    return y.squeeze(1).transpose(0, 1) + background


class SFAKernel(torch.nn.Module):
    """Differentiable exact-SFA streaking forward model with learnable
    instrument response and dipole correction.

    Forward inputs are the physical fields; parameters sigma_E (IRF width),
    background, and Legendre dipole coefficients are learnable.
    """

    def __init__(self, Ip, kref, device="cpu", dtype=torch.float32):
        super().__init__()
        self.Ip = Ip
        self.kref = kref
        self.log_sigma_E = torch.nn.Parameter(torch.tensor(-2.0, device=device, dtype=dtype))
        self.background = torch.nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))
        self.dip_re = torch.nn.Parameter(torch.zeros(3, device=device, dtype=dtype))
        self.dip_im = torch.nn.Parameter(torch.zeros(3, device=device, dtype=dtype))

    def sigma_E(self):
        return torch.nn.functional.softplus(self.log_sigma_E) + 1e-6

    def forward(self, E_env, t, p, tau, A_ir, E_axis):
        """E_env (Nt,) complex envelope -> observed spectrogram (Ne, Ntau)."""
        def d_eff_fn(k):
            base = hydrogenic_dipole(k)
            corr = dipole_correction(k, self.kref, self.dip_re, self.dip_im)
            return base * corr

        S = sfa_streaking_trace(E_env, t, p, tau, A_ir, self.Ip, d_eff_fn)
        # momentum grid p corresponds to energy E = p^2/2; if E_axis differs we
        # interpolate linearly along dim 0.
        Ekin = 0.5 * p ** 2
        if not torch.allclose(Ekin, E_axis):
            S = interp1d_rows(Ekin, S, E_axis)
        return convolve_irf_energy(S, E_axis, self.sigma_E(), torch.nn.functional.softplus(self.background))


def interp1d_rows(x, y, xq):
    """Linear interpolation along dim 0. x: (N,) ascending; y: (N, M); xq: (Nq,)."""
    idx = torch.searchsorted(x, xq).clamp(1, x.numel() - 1)
    x0 = x[idx - 1]
    x1 = x[idx]
    w = ((xq - x0) / (x1 - x0).clamp_min(1e-12)).clamp(0.0, 1.0)
    y0 = y[idx - 1]
    y1 = y[idx]
    return y0 + (y1 - y0) * w.unsqueeze(-1)


def sfa_streaking_trace_batch(E_env, t, p, tau, A_ir, Ip):
    """Batched exact SFA streaking. E_env: (B, Nt) complex; A_ir: (B, Nt);
    shared grids t (Nt,), p (Np,), tau (Ntau,). Returns (B, Np, Ntau)."""
    B = E_env.shape[0]
    Nt = t.numel()
    dt = t[1] - t[0]
    cdtype = E_env.dtype
    rtype = torch.float32 if cdtype == torch.complex64 else torch.float64
    # volkov phase per batch: (B, Np, Nt)
    Q = 0.5 * (p.view(1, -1, 1) + A_ir.view(B, 1, Nt)) ** 2
    Phi = -cumulative_trapezoid_right(Q, t.view(1, 1, -1).expand_as(Q) * 0 + t.view(1, 1, Nt).expand(B, p.numel(), Nt))
    kappa = p.view(1, -1, 1) + A_ir.view(B, 1, Nt)
    d_eff = hydrogenic_dipole(kappa.abs()).to(cdtype)
    phase = -Phi + Ip * t.view(1, 1, -1)
    g = d_eff * torch.exp(1j * phase.to(cdtype))  # (B, Np, Nt)

    shift = (t.unsqueeze(-1) - tau.unsqueeze(0) - t[0]) / dt
    idx0 = torch.floor(shift)
    frac = (shift - idx0).to(cdtype)
    i0 = idx0.long().clamp(0, Nt - 1)
    i1 = (idx0.long() + 1).clamp(0, Nt - 1)
    valid0 = (idx0.long() >= 0) & (idx0.long() < Nt)
    valid1 = ((idx0.long() + 1) >= 0) & ((idx0.long() + 1) < Nt)
    # Es: (B, Nt, Ntau)
    z = torch.zeros((), dtype=cdtype, device=E_env.device)
    E0 = torch.where(valid0.unsqueeze(0), E_env[:, i0], z)
    E1 = torch.where(valid1.unsqueeze(0), E_env[:, i1], z)
    Es = E0 * (1 - frac.unsqueeze(0)) + E1 * frac.unsqueeze(0)
    amp = torch.matmul(g, Es) * dt
    return (amp.real ** 2 + amp.imag ** 2)
