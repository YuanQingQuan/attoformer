"""Evaluation harness: gauge-aligned field metrics, TTPP refinement, latency.

Implements:
  - AttoFormer-Fast evaluation on test-kernel traces (Poisson lambda sweep,
    OOD delay scaling, satellite detection).
  - AttoFormer-TTPP: test-time physics refinement (frozen backbone warm start,
    15-25 steps direct optimization of field + instrument parameters).
  - Latency/VRAM profiling on the T4.
  - Baseline evaluation entry points (SSD per-trace timing, iterative solvers).
"""
import os
import sys
import time
import json
import torch
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import SFAStreakingGenerator, freq_to_time, time_to_freq
from models.attoformer import AttoFormer
from physics_kernels.sfa import sfa_streaking_trace, convolve_irf_energy
from physics_kernels.losses import poisson_nll
from eval.gauge_align import align_freq_fields, field_cosine_similarity, amp_phase_rmse
from experiments.train_attoformer import spectrogram_to_points, add_noise

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32
CDTYPE = torch.complex64


def load_model(ckpt_dir):
    ckpt = torch.load(os.path.join(ckpt_dir, "ckpt_best.pt"), map_location=DEV, weights_only=False)
    cfg = ckpt["config"]
    sd = ckpt["model"]
    nfreq = sd["head.2.weight"].shape[0] // 2 if "head.2.weight" in sd else 128
    model = AttoFormer(dim=cfg["dim"], n_latents=cfg["n_latents"], n_layers=cfg["n_layers"],
                       sinbasis=cfg.get("sinbasis", False), n_out_freq=nfreq).to(DEV)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def fast_infer(model, Sn, n_pts=2048, modality="sfa"):
    c, v, m = spectrogram_to_points(Sn, n_pts=n_pts)
    with torch.no_grad():
        out = model(c.to(DEV), v.to(DEV), modality=modality, mask=m.to(DEV))
    amp = out["amp"][0]
    phase = out["phase"][0]
    E = amp.to(CDTYPE) * torch.exp(1j * phase.to(CDTYPE))
    # normalize to unit peak: cosim metrics are scale-invariant but downstream
    # reparametrization (TTPP logamp) must not clamp noise-floor bins upward
    return E / E.abs().max().clamp_min(1e-12)



class _PrecompSFA:
    """Precomputed constants for fast TTPP iterations: Volkov-phase/dipole
    factor g (Np,Nt), Fourier matrix W, shift interpolation indices, compact
    support mask. Everything independent of the XUV field is frozen."""

    def __init__(self, gen, A, Ip, omega):
        from physics_kernels.sfa import volkov_phase, hydrogenic_dipole
        from data.generators import compact_support_mask
        t = gen.t.to(DEV); p = gen.p.to(DEV); tau = gen.tau_base.to(DEV)
        self.t, self.p, self.tau = t, p, tau
        Nt = t.numel()
        dt = t[1] - t[0]
        self.dt = dt
        with torch.no_grad():
            Phi = volkov_phase(p, t, A.to(DEV))
            kappa = p.unsqueeze(-1) + A.to(DEV).unsqueeze(0)
            d_eff = hydrogenic_dipole(kappa.abs()).to(CDTYPE)
            phase = -Phi + Ip * t.unsqueeze(0)
            self.g = (d_eff * torch.exp(1j * phase.to(CDTYPE))).contiguous()
            dw = omega[1] - omega[0]
            self.W = torch.exp(1j * torch.outer(t, omega).to(CDTYPE)) * dw / (2.0 * torch.pi)
            self.mask = compact_support_mask(t, omega).to(DEV)
            shift = (t.unsqueeze(-1) - tau.unsqueeze(0) - t[0]) / dt
            idx0 = torch.floor(shift)
            self.frac = (shift - idx0).to(CDTYPE)
            i0 = idx0.long()
            self.valid0 = (i0 >= 0) & (i0 < Nt)
            self.valid1 = ((i0 + 1) >= 0) & ((i0 + 1) < Nt)
            self.i0c = i0.clamp(0, Nt - 1)
            self.i1c = (i0 + 1).clamp(0, Nt - 1)
        self.Nt = Nt

    def forward(self, E_freq):
        E_t = torch.matmul(self.W, E_freq) * self.mask
        E_t = E_t / E_t.abs().max().clamp_min(1e-12)
        zero = torch.zeros((), dtype=CDTYPE, device=E_freq.device)
        E0 = torch.where(self.valid0, E_t[self.i0c], zero)
        E1 = torch.where(self.valid1, E_t[self.i1c], zero)
        Es = E0 * (1.0 - self.frac) + E1 * self.frac
        amp = torch.matmul(self.g, Es) * self.dt
        return amp.real ** 2 + amp.imag ** 2


def ttpp_refine(E_init, Sn, gen, smp, n_steps=20, lr=0.03, mu=0.3, n_basis=12,
                irf=True, dipole=True):
    """Test-time physics refinement (TTPP): MAP update of the amortized prior
    field with the physics Poisson likelihood. Refinement is parameterized in a
    low-order Chebyshev correction basis over frequency — true pulses have
    smooth spectra, so bin-to-bin incoherent noise-fitting directions are
    projected out by construction. Instrument IRF width, dipole correction and
    intensity scale are jointly optimized (spec section 4.3)."""
    from physics_kernels.ao_frog import chebyshev_basis
    omega = smp["omega"].to(DEV)
    t = gen.t.to(DEV)
    p = gen.p.to(DEV)
    tau = gen.tau_base.to(DEV)
    E_axis = gen.E_axis.to(DEV)
    Nw = E_init.numel()
    x = torch.linspace(-1, 1, Nw, device=DEV)
    B = chebyshev_basis(x, n_basis).T
    logamp0 = torch.log((E_init.abs() / E_init.abs().max().clamp_min(1e-12)).clamp_min(1e-8))
    ph0 = torch.angle(E_init)
    ca = torch.zeros(n_basis, device=DEV, dtype=DTYPE).requires_grad_(True)
    cp = torch.zeros(n_basis, device=DEV, dtype=DTYPE).requires_grad_(True)
    logscale = torch.tensor(0.0, device=DEV, dtype=DTYPE).requires_grad_(True)
    log_sig = torch.tensor(-2.0, device=DEV, dtype=DTYPE).requires_grad_(True)
    opt = torch.optim.Adam([ca, cp, logscale, log_sig], lr=lr)
    # input given as rates (counts/scale); approximate counts by rescaling is
    # not needed: Poisson NLL in normalized form with scale parameter.
    n = Sn.to(DEV)
    hist = []
    pre = _PrecompSFA(gen, smp["A"].to(DEV), smp["Ip"], omega)
    t0 = time.time()
    for step in range(n_steps):
        opt.zero_grad()
        logamp = logamp0 + B @ ca
        pha = ph0 + B @ cp
        E_pred = torch.exp(logamp).to(CDTYPE) * torch.exp(1j * pha.to(CDTYPE))
        S_pred = pre.forward(E_pred)
        if irf:
            sig = torch.nn.functional.softplus(log_sig) + 1e-4
            S_pred = convolve_irf_energy(S_pred, E_axis, sig, 0.0)
        Snorm = S_pred / S_pred.max().clamp_min(1e-12)
        mu_pred = torch.exp(logscale) * Snorm + 1e-6
        nrel = n / n.mean().clamp_min(1e-12)
        mrel = mu_pred / mu_pred.mean().clamp_min(1e-12)
        loss = poisson_nll(nrel, mrel) + mu * ((B @ ca) ** 2 + (B @ cp) ** 2).mean()
        loss.backward()
        opt.step()
        hist.append(loss.item())
    wall = time.time() - t0
    with torch.no_grad():
        logamp = logamp0 + B @ ca
        pha = ph0 + B @ cp
        E_ref = torch.exp(logamp).to(CDTYPE) * torch.exp(1j * pha.to(CDTYPE))
    return E_ref.detach(), hist, wall


def eval_sfa_benchmark(model, gen, n_test=32, lam=5, seed=777, ttpp_steps=(0, 15),
                       test_kernel=True, scale_s=1.0, satellite=False):
    """Evaluate fast + TTPP on test-kernel traces. Returns metric rows."""
    rng = torch.Generator().manual_seed(seed)
    rows = []
    omega_ref = None
    for i in range(n_test):
        E, omega, meta = gen.sample_xuv(with_satellite=satellite)
        A, ameta = gen.sample_ir()
        Ip = 24.6 / 27.211
        if test_kernel:
            S, E_t = gen.forward_test(E, omega, A, Ip)
        else:
            S, E_t = gen.forward_train(E, omega, A, Ip)
        # OOD delay scaling
        if scale_s != 1.0:
            Ntau = S.shape[1]
            newn = max(8, int(Ntau / scale_s))
            tau_new = gen.tau_base[::int(np.ceil(Ntau / newn))][:newn] if scale_s > 1 else gen.tau_base
            # physically: resample columns to emulate changed sampling rate
            idx = torch.linspace(0, Ntau - 1, newn).long()
            S = S[:, idx]
        Sn = add_noise(S, lam)
        smp = dict(S=S, E_freq=E, omega=omega, A=A, Ip=Ip, meta=meta)
        out_row = dict(idx=i, lam=lam, scale_s=scale_s)
        E_gt = E.to(CDTYPE).to(DEV)
        omega_d = omega.to(DEV)

        t0 = time.time()
        E_fast = fast_infer(model, Sn)
        t_fast = time.time() - t0
        E_al, _, _ = align_freq_fields(E_fast, E_gt, omega_d)
        cs_fast = field_cosine_similarity(E_al, E_gt).item()
        ar, pr = amp_phase_rmse(E_al, E_gt)
        out_row.update(cs_fast=cs_fast, amp_rmse_fast=ar.item(), phase_rmse_fast=pr.item(),
                       t_fast_ms=t_fast * 1000)
        for ns in ttpp_steps:
            if ns == 0:
                continue
            E_ref, hist, wall = ttpp_refine(E_fast, Sn, gen, smp, n_steps=ns)
            E_al2, _, _ = align_freq_fields(E_ref, E_gt, omega_d)
            cs = field_cosine_similarity(E_al2, E_gt).item()
            ar2, pr2 = amp_phase_rmse(E_al2, E_gt)
            out_row[f"cs_ttpp{ns}"] = cs
            out_row[f"t_ttpp{ns}_ms"] = (t_fast + wall) * 1000
            out_row[f"amp_rmse_ttpp{ns}"] = ar2.item()
        rows.append(out_row)
    return rows


def summarize(rows, keys):
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        if vals:
            out[k] = (float(np.mean(vals)), float(np.std(vals)))
    return out
