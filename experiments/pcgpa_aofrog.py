"""Generalized-projections AO-FROG inversion (PCGPA-style).

Standard FROG inversion: iterate the signal field Esig(tau, t) = E(t) G(tau, t),
projecting alternately onto (i) the measured spectral magnitudes and (ii) the
outer-product form constraint. With a parameterized gate we alternate:
  - field update: least-squares division by gate
  - gate update: a few Adam steps on the low-dim gate params
Noise robustness: measured magnitudes sqrt(max(S,0)).
"""
import sys, time
import numpy as np
import torch
sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import freq_to_time, time_to_freq
from physics_kernels.ao_frog import gate_from_ir
from physics_kernels.units import photon_energy_au_wl_nm

DEV = "cuda"; DTYPE = torch.float32; CDTYPE = torch.complex64

def _ft_t2w(Esig, t, omega):
    """(Ntau, Nt) -> (Ntau, Nw) forward Fourier over t (time_to_freq direction,
    exact inverse pair on the DFT-consistent grid)."""
    dt = t[1] - t[0]
    M = torch.exp(-1j * torch.outer(omega, t).to(CDTYPE)) * dt  # (Nw, Nt)
    return torch.matmul(Esig, M.t())

def _ft_w2t(Fsig, t, omega):
    """(Ntau, Nw) -> (Ntau, Nt) exact inverse of _ft_t2w on the DFT grid."""
    dw = omega[1] - omega[0]
    W = torch.exp(1j * torch.outer(t, omega).to(CDTYPE)) * dw / (2 * torch.pi)  # (Nt, Nw)
    return torch.matmul(Fsig, W.t())

def pcgpa_invert(S_obs, t, omega, tau, n_outer=150, gate_every=5, gate_steps=10,
                 init="noise", seed=0, E_init=None, verbose=False,
                 wl_nm=2260.0, complex_gate=True):
    """Invert complex-gate AO-FROG trace by generalized projections.

    S_obs: (Nw, Ntau) measured. Returns E_freq (Nw,), gate dict, history.
    """
    torch.manual_seed(seed)
    t = t.to(DEV); omega = omega.to(DEV); tau = tau.to(DEV); S_obs = S_obs.to(DEV)
    Smeas = S_obs / S_obs.max().clamp_min(1e-12)
    sqrtS = torch.sqrt(Smeas.clamp_min(0))
    Ntau, Nt = tau.numel(), t.numel()
    om_ir = photon_energy_au_wl_nm(wl_nm)
    Tcyc = 2 * torch.pi / om_ir
    # gate params
    cep = torch.tensor(1.0, dtype=DTYPE, device=DEV).requires_grad_(True)
    logA0 = torch.tensor(np.log(0.09), dtype=DTYPE, device=DEV).requires_grad_(True)
    ncyc = torch.tensor(4.0, dtype=DTYPE, device=DEV).requires_grad_(True)
    amps = torch.tensor(0.08, dtype=DTYPE, device=DEV).requires_grad_(True)

    def make_gate():
        env = torch.exp(-(t / ((torch.nn.functional.softplus(ncyc) + 0.5) * Tcyc / 1.7)) ** 2)
        A = torch.exp(logA0) * env * torch.cos(om_ir * t + cep)
        astr = torch.sigmoid(amps) * 0.2 if complex_gate else torch.zeros((), device=DEV)
        alpha, sigma = gate_from_ir(t, tau, A, streak_strength=1.0, amp_strength=astr)
        if not complex_gate:
            alpha = torch.zeros_like(alpha)
        return (1.0 + alpha) * torch.exp(1j * sigma), A

    if E_init is not None:
        E = E_init.to(CDTYPE).to(DEV).clone()
    else:
        # init from marginal: spectral amplitude ~ tau-averaged measured spectrum sqrt
        marg = sqrtS.mean(dim=1)
        g = torch.Generator(device="cpu").manual_seed(seed)
        phrand = torch.rand(omega.numel(), generator=g) * 2 * np.pi
        E = (marg / marg.max().clamp_min(1e-12)).to(CDTYPE) * torch.exp(1j * phrand.to(DEV).to(CDTYPE))
    hist = []
    dt = t[1] - t[0]
    dw = omega[1] - omega[0]
    for it in range(n_outer):
        with torch.no_grad():
            G, _ = make_gate()
        # time-domain field
        E_t = freq_to_time(E, omega, t)
        E_t = E_t / E_t.abs().max().clamp_min(1e-12)
        Esig = E_t.unsqueeze(0) * G  # (Ntau, Nt)
        Fsig = _ft_t2w(Esig, t, omega)  # (Ntau, Nw)
        # magnitude projection (measured S is (Nw, Ntau) -> transpose)
        mag = Fsig.abs().clamp_min(1e-12)
        Fsig_p = Fsig / mag * sqrtS.T
        Esig_p = _ft_w2t(Fsig_p, t, omega)
        # field update: least squares E(t) = sum_tau Esig conj(G) / sum |G|^2
        num = (Esig_p * G.conj()).sum(0)
        den = (G.abs() ** 2).sum(0).clamp_min(1e-9)
        E_t_new = num / den
        E = time_to_freq(E_t_new, omega, t)
        # gate param refinement by gradient on full forward model
        if complex_gate and it % gate_every == 0 and it > 5:
            for _ in range(gate_steps):
                Gd, _ = make_gate()
                Es = E_t_new.unsqueeze(0) * Gd
                Fs = _ft_t2w(Es, t, omega)
                Spred = (Fs.abs() ** 2).T  # (Nw, Ntau)
                Spred = Spred / Spred.max().clamp_min(1e-12)
                loss = ((Spred - Smeas) ** 2).mean()
                opt_g = torch.optim.Adam([cep, logA0, ncyc, amps], lr=0.03)
                opt_g.zero_grad(); loss.backward(); opt_g.step()
        if verbose and it % 20 == 0:
            with torch.no_grad():
                Gd, _ = make_gate()
                Es = E_t_new.unsqueeze(0) * Gd
                Fs = _ft_t2w(Es, t, omega)
                Spred = (Fs.abs() ** 2).T
                Spred = Spred / Spred.max().clamp_min(1e-12)
                rms = ((Spred - Smeas) ** 2).mean().sqrt().item()
                hist.append(rms)
                print(f"  it{it} rms {rms:.4f}", flush=True)
    with torch.no_grad():
        Gd, A = make_gate()
        gmeta = dict(cep=float(cep), A0=float(torch.exp(logA0)),
                     ncyc=float(torch.nn.functional.softplus(ncyc) + 0.5),
                     amp_strength=float(torch.sigmoid(amps) * 0.2) if complex_gate else 0.0)
    return E.detach(), gmeta, hist
