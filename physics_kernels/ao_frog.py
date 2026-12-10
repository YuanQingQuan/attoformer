"""Kernel B: ultra-broadband complex-gate AO-FROG forward kernel (100-180 eV IAP).

    S(omega, tau) = | ∫ dt E_xuv(t) G(t, tau) exp(-i omega t) |^2
    G(t, tau)     = [1 + alpha(t, tau)] exp(i sigma(t, tau))

where the weak perturbing IR field simultaneously induces amplitude (alpha) and
phase (sigma) modulation (Xia et al., Optics Express 2026). Pure torch,
dtype-agnostic, differentiable w.r.t. the field and gate coefficients.

The gate is parameterized by a low-dimensional Fourier/Chebyshev expansion in
the delay coordinate so inversion is well-posed:

    sigma(t, tau) = sum_m s_m(t) T_m(tau_norm)
    alpha(t, tau) = sum_m a_m(t) T_m(tau_norm)

In practice both are driven by the IR vector potential A_ir(t - tau); the
physically motivated generator form is provided in `gate_from_ir` and the
low-rank expansion used by the decoder in `gate_from_coeffs`.
"""
import torch


def gate_from_ir(t, tau, A_ir, streak_strength=1.0, amp_strength=0.1):
    """Physical complex gate induced by the weak IR streaking field.

    The transient bound-free coupling phase follows the instantaneous
    ponderomotive-ish phase sigma(t, tau) ~ gamma (p0 + A(t-tau))^2 / (2 omega)
    — here parameterized as a linear functional of the vector potential with a
    small amplitude modulation alpha proportional to the field envelope slope.
    This is the *generator* form used by the data synthesizer; inversion does
    not assume it (see gate_from_coeffs).

    A_ir: (Nt,) real vector potential on time grid t (a.u.).
    Returns alpha, sigma each of shape (Ntau, Nt).
    """
    dt = t[1] - t[0]
    Nt = t.numel()
    # sample A at (t - tau) with linear interpolation
    shift = (t.unsqueeze(0) - tau.unsqueeze(-1) - t[0]) / dt  # (Ntau, Nt)
    idx0 = torch.floor(shift).long()
    frac = shift - idx0.float()
    i0 = idx0.clamp(0, Nt - 1)
    i1 = (idx0 + 1).clamp(0, Nt - 1)
    valid = (idx0 >= 0) & (idx0 < Nt - 1)
    Ashift = torch.where(valid, A_ir[i0] * (1 - frac) + A_ir[i1] * frac, torch.zeros_like(shift))
    sigma = streak_strength * Ashift
    # amplitude modulation: small, follows negative gradient of A (absorption
    # strongest where the field slope drives wavepacket distortion)
    dA = (Ashift[:, 2:] - Ashift[:, :-2]) / (2.0 * dt)
    dA = torch.nn.functional.pad(dA, (1, 1), mode="replicate")
    alpha = amp_strength * dA
    return alpha, sigma


def chebyshev_basis(x, order):
    """Chebyshev polynomials T_0..T_order-1 of x in [-1, 1]. x: (...,) tensor."""
    x = x.clamp(-1.0, 1.0)
    T = [torch.ones_like(x), x]
    for _ in range(2, order):
        T.append(2 * x * T[-1] - T[-2])
    return torch.stack(T[:order], dim=0)  # (order, ...)


def gate_from_coeffs(coeffs_alpha, coeffs_sigma, t, tau):
    """Reconstruct gate modulations from low-order Chebyshev-in-delay coefficients.

    coeffs_alpha, coeffs_sigma: (M, Nt) real coefficient maps. tau_norm in [-1,1].
    Returns alpha, sigma of shape (Ntau, Nt).
    """
    tau_n = 2.0 * (tau - tau.min()) / (tau.max() - tau.min()).clamp_min(1e-12) - 1.0
    Ta = chebyshev_basis(tau_n, coeffs_alpha.shape[0])  # (M, Ntau)
    alpha = torch.einsum("mt,mn->nt", coeffs_alpha, Ta)
    sigma = torch.einsum("mt,mn->nt", coeffs_sigma, Ta)
    return alpha, sigma


def ao_frog_trace(E_env, t, omega, tau, alpha, sigma):
    """Complex-gate AO-FROG spectrogram.

    E_env: (Nt,) complex time-domain XUV field (analytic envelope).
    omega: (Nw,) angular frequency axis (relative to carrier), a.u.
    tau:   (Ntau,) delays, a.u.
    alpha, sigma: (Ntau, Nt) real gate modulation maps.
    Returns S: (Nw, Ntau) real nonnegative.
    """
    G = (1.0 + alpha) * torch.exp(1j * sigma)  # (Ntau, Nt)
    EG = E_env.unsqueeze(0) * G                # (Ntau, Nt) gated field
    # Fourier transform over t: F(omega) = sum_t EG(t) exp(-i omega t) dt
    dt = t[1] - t[0]
    # exponent matrix: (Ntau*Nt, Nw) too big as one shot; use einsum
    # phase[n, w] = -omega[w] * t[n]
    ph = -torch.outer(t, omega)  # (Nt, Nw)
    W = torch.exp(1j * ph.to(torch.complex64 if E_env.dtype == torch.complex64 or E_env.dtype == torch.float32 else torch.complex128))
    amp = torch.matmul(EG, W) * dt  # (Ntau, Nw)
    S = (amp.real ** 2 + amp.imag ** 2).transpose(0, 1)  # (Nw, Ntau)
    return S


class AOFrogKernel(torch.nn.Module):
    """Differentiable AO-FROG forward model with optional learnable IRF along
    the frequency axis and additive background."""

    def __init__(self, device="cpu", dtype=torch.float32):
        super().__init__()
        self.log_sigma_w = torch.nn.Parameter(torch.tensor(-2.0, device=device, dtype=dtype))
        self.background = torch.nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))

    def sigma_w(self):
        return torch.nn.functional.softplus(self.log_sigma_w) + 1e-8

    def forward(self, E_env, t, omega, tau, alpha, sigma):
        S = ao_frog_trace(E_env, t, omega, tau, alpha, sigma)
        # energy-axis IRF convolution (gaussian), reflect padded
        Nw = S.shape[0]
        dw = omega[1] - omega[0]
        krad = max(1, int(4 * float(self.sigma_w() / dw)) + 1)
        dk = torch.arange(-krad, krad + 1, device=S.device, dtype=S.dtype) * dw
        k1d = torch.exp(-0.5 * (dk / self.sigma_w()) ** 2)
        k1d = k1d / k1d.sum()
        x = S.transpose(0, 1).unsqueeze(1)
        xp = torch.nn.functional.pad(x, (krad, krad), mode="reflect")
        y = torch.nn.functional.conv1d(xp, k1d.reshape(1, 1, -1))
        return y.squeeze(1).transpose(0, 1) + torch.nn.functional.softplus(self.background)
