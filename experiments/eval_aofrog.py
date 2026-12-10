"""Kernel-B eval: complex-gate AO-FROG inversion with joint field+gate refinement.

Compares: (1) AttoFormer fast init + joint TTPP; (2) pure-phase-gate assumption
(classical AO-FROG, alpha=0); (3) LSGPA-style iterative baseline.
Metrics: duration error %, chirp error %, gate-aware field cosim.
"""
import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import AOFrogGenerator, freq_to_time
from physics_kernels.ao_frog import ao_frog_trace, gate_from_ir, chebyshev_basis
from physics_kernels.losses import poisson_nll
from eval.gauge_align import align_freq_fields, field_cosine_similarity
from experiments.train_attoformer import spectrogram_to_points, add_noise
from experiments.evaluate import load_model, fast_infer

DEV = "cuda"; DTYPE = torch.float32; CDTYPE = torch.complex64

def pulse_metrics(E, omega, t):
    """Duration (as) from time-intensity FWHM + chirp (as^2) from spectral-phase c2."""
    from eval.gauge_align import fwhm, spectral_phase_polyfit
    E_t = freq_to_time(E, omega, t)
    inten = (E_t.abs() ** 2).detach().cpu()
    dur_au = float(fwhm(t.detach().cpu(), inten))
    dur_as = dur_au * 24.188843265857
    coeffs = spectral_phase_polyfit(E.detach(), omega, order=2)
    gdd_as2 = float(coeffs[2]) * 24.188843265857 ** 2
    return dur_as, gdd_as2

def joint_refine(S_obs, omega, t, tau, E_init, n_steps=300, n_basis=10, lr=0.02,
                 phase_only_gate=False, seed=0):
    """Joint MAP refinement of smooth field correction + gate params."""
    torch.manual_seed(seed)
    amp0 = E_init.abs().clamp_min(1e-9)
    ph0 = torch.angle(E_init)
    xn = (omega / omega.abs().max()).to(DEV)
    B = chebyshev_basis(xn, n_basis).T.contiguous().to(DEV)  # (nw, n_basis)
    ca = torch.zeros(n_basis, dtype=DTYPE, device=DEV).requires_grad_(True)
    cp = torch.zeros(n_basis, dtype=DTYPE, device=DEV).requires_grad_(True)
    # gate params: cep, logA0, ncyc, amp_strength
    cep = torch.tensor(0.5, dtype=DTYPE, device=DEV).requires_grad_(True)
    logA0 = torch.tensor(np.log(0.09), dtype=DTYPE, device=DEV).requires_grad_(True)
    ncyc = torch.tensor(4.0, dtype=DTYPE, device=DEV).requires_grad_(True)
    amps = torch.tensor(0.10, dtype=DTYPE, device=DEV).requires_grad_(True)
    logscale = torch.zeros((), dtype=DTYPE, device=DEV).requires_grad_(True)
    params = [ca, cp, cep, logA0, ncyc, logscale] + ([] if phase_only_gate else [amps])
    opt = torch.optim.Adam(params, lr=lr)
    from physics_kernels.units import photon_energy_au_wl_nm
    om_ir = photon_energy_au_wl_nm(2260.0)
    Tcyc = 2 * np.pi / om_ir
    So = S_obs / S_obs.mean().clamp_min(1e-12)
    from data.generators import compact_support_mask
    cmask = compact_support_mask(t, omega).to(DEV)
    for it in range(n_steps):
        amp = amp0 * torch.exp(B @ ca)
        ph = ph0 + B @ cp
        E = amp.to(CDTYPE) * torch.exp(1j * ph.to(CDTYPE))
        E_t = freq_to_time(E, omega, t) * cmask
        E_t = E_t / E_t.abs().max().clamp_min(1e-12)
        env = torch.exp(-(t / ((torch.nn.functional.softplus(ncyc) + 0.5) * Tcyc / 1.7)) ** 2)
        A = torch.exp(logA0) * env * torch.cos(om_ir * t + cep)
        astr = torch.sigmoid(amps) * 0.2 if not phase_only_gate else torch.zeros((), device=DEV)
        alpha, sigma = gate_from_ir(t, tau, A, streak_strength=1.0, amp_strength=astr)
        if phase_only_gate:
            alpha = torch.zeros_like(alpha)
        S = ao_frog_trace(E_t, t, omega, tau, alpha, sigma)
        Sp = S / S.mean().clamp_min(1e-12) * torch.exp(logscale)
        loss = poisson_nll(So, Sp + 1e-6) + 0.3 * ((B @ ca) ** 2 + (B @ cp) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        amp = amp0 * torch.exp(B @ ca); ph = ph0 + B @ cp
        E = amp.to(CDTYPE) * torch.exp(1j * ph.to(CDTYPE))
        meta_out = dict(cep=float(cep), A0=float(torch.exp(logA0)),
                        ncyc=float(torch.nn.functional.softplus(ncyc) + 0.5),
                        amp_strength=float(torch.sigmoid(amps) * 0.2) if not phase_only_gate else 0.0)
    return E.detach(), meta_out, float(loss.item())

def iterative_lsgpa(S_obs, omega, t, tau, n_steps=300, phase_only_gate=True, seed=0):
    """LSGPA-style baseline: random-init field, pure phase gate, no amortized prior."""
    torch.manual_seed(seed)
    E0 = torch.exp(-(omega / omega.abs().max() * 2) ** 2).to(CDTYPE)
    E0 = E0 / E0.abs().max()
    return joint_refine(S_obs, omega, t, tau, E0, n_steps=n_steps, lr=0.03,
                        phase_only_gate=phase_only_gate, seed=seed)

def run_eval(n_test=8, seed=0, ckpt=None, methods=("attofast_ttpp", "phaseonly_ttpp", "lsgpa_phaseonly", "lsgpa_complex")):
    gen = AOFrogGenerator(device=DEV, dtype=DTYPE, seed=seed * 331 + 7)
    t = gen.t.to(DEV); tau = gen.tau_base.to(DEV); omega = gen.omega.to(DEV)
    model = None
    if ckpt:
        model, cfg = load_model(ckpt)
    rows = []
    for i in range(n_test):
        E_gt, om, meta = gen.sample_xuv()
        alpha, sigma, gm = gen.sample_gate()
        S, E_t = gen.forward(E_gt, om, alpha, sigma)
        Sn = add_noise(S.to(DEV), 50)
        dur_t, chirp_t = pulse_metrics(E_gt.to(CDTYPE).to(DEV), omega, t)
        row = dict(idx=i, dur_true=dur_t, chirp_true=chirp_t)
        for meth in methods:
            t0 = time.time()
            if meth == "attofast_ttpp":
                E_fast = fast_infer(model, Sn, n_pts=2048)
                E_rec, gout, loss = joint_refine(Sn, omega, t, tau, E_fast, n_steps=300)
            elif meth == "phaseonly_ttpp":
                E_fast = fast_infer(model, Sn, n_pts=2048)
                E_rec, gout, loss = joint_refine(Sn, omega, t, tau, E_fast, n_steps=300, phase_only_gate=True)
            elif meth == "lsgpa_phaseonly":
                E_rec, gout, loss = iterative_lsgpa(Sn, omega, t, tau, n_steps=300, phase_only_gate=True)
            else:
                E_rec, gout, loss = iterative_lsgpa(Sn, omega, t, tau, n_steps=300, phase_only_gate=False)
            dt_ms = (time.time() - t0) * 1000
            E_al, _, _ = align_freq_fields(E_rec, E_gt.to(CDTYPE).to(DEV), omega)
            cs = field_cosine_similarity(E_al, E_gt.to(CDTYPE).to(DEV)).item()
            dur, gdd = pulse_metrics(E_al, omega, t)
            row[meth] = dict(cosim=float(cs), dur_as=float(dur), chirp_as2=float(gdd),
                             dur_err=abs(dur - dur_t) / max(dur_t, 1),
                             chirp_err=abs(gdd - chirp_t) / max(abs(chirp_t), 500),
                             ms=dt_ms)
            print(f"[{i}] {meth}: cosim {cs:.4f} dur {dur:.1f}as ({row[meth]['dur_err']*100:.1f}%) "
                  f"chirp {gdd:.0f}as2 ({row[meth]['chirp_err']*100:.1f}%) {dt_ms:.0f}ms", flush=True)
        rows.append(row)
    return rows

if __name__ == "__main__":
    ck = sys.argv[1] if len(sys.argv) > 1 else "runs/af_aofrog_s0b/ckpt_best.pt"
    rows = run_eval(n_test=int(os.environ.get("NTEST", "8")), ckpt=ck)
    json.dump(rows, open("runs/eval_aofrog.json", "w"), indent=2)
    # summary
    for meth in rows[0].keys() - {"idx", "dur_true", "chirp_true"}:
        cs = np.mean([r[meth]["cosim"] for r in rows])
        de = np.mean([r[meth]["dur_err"] for r in rows])
        ce = np.mean([r[meth]["chirp_err"] for r in rows])
        ms = np.mean([r[meth]["ms"] for r in rows])
        print(f"== {meth}: cosim {cs:.4f} dur_err {de*100:.2f}% chirp_err {ce*100:.2f}% {ms:.0f}ms")
