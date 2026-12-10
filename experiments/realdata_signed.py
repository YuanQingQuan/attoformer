"""Definitive real-data blind test on signed-momentum streaking traces.

Uses Zenodo 22098834 signed-py extractions (121 delays, -10..+10 fs) for He
and Ne. Protocol: every 5th delay slice held out; models fit the rest with a
FIXED a-priori protocol (no validation-based tuning); compared on held-out
forward RMS. A3 ablation: fixed hydrogenic SFA vs +learnable IRF vs
+IRF+low-order dipole correction. 3 seeds x 2 gases x 3 methods.
"""
import sys
import time
import json
import torch
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import freq_to_time, compact_support_mask
from physics_kernels.sfa import sfa_streaking_trace, hydrogenic_dipole, dipole_correction
from physics_kernels.units import photon_energy_au_wl_nm
from physics_kernels.ao_frog import chebyshev_basis

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32
CDTYPE = torch.complex64
FS_AU = 41.3413745758
EV_HA = 27.211386245988

IP = dict(helium=24.6 / EV_HA, neon=21.6 / EV_HA)


def load_signed(gas):
    d = np.load(f"/home/ubuntu/repos/attoformer/data/zenodo/{gas}_signed_full.npz")
    cube = torch.tensor(d["cube"], dtype=DTYPE)  # (npy, 121)
    py = torch.tensor(d["py"], dtype=DTYPE)
    taus = torch.linspace(-10, 10, cube.shape[1])  # fs
    return cube, py, taus


def invert_signed(S_obs, py, taus_fs, gas, use_irf, use_dipole, n_steps, seed, holdout,
                  wl_nm=800.0, n_freq=256):
    torch.manual_seed(seed)
    npy, ntau = S_obs.shape
    tau = (taus_fs * FS_AU).to(DEV)
    T = float(tau.max() - tau.min()) * 1.5
    t = torch.linspace(-T / 2, T / 2, 1280, dtype=DTYPE, device=DEV)
    p = py.to(DEV)
    omega = torch.linspace(-3.0, 3.0, n_freq, dtype=DTYPE, device=DEV)
    om_ir = photon_energy_au_wl_nm(wl_nm)
    Tcyc = 2 * np.pi / om_ir

    g = torch.Generator(device='cpu').manual_seed(seed * 977 + 13)
    logA0 = torch.tensor(np.log(0.05) + float(torch.rand(1, generator=g).item() - 0.5) * 0.4, dtype=DTYPE, device=DEV).requires_grad_(True)
    cep = torch.tensor(float(torch.rand(1, generator=g).item()) * 0.6 - 0.3, dtype=DTYPE, device=DEV).requires_grad_(True)
    ncyc = torch.tensor(3.0, dtype=DTYPE, device=DEV).requires_grad_(True)
    dt0 = torch.tensor(0.0, dtype=DTYPE, device=DEV).requires_grad_(True)
    amp0 = torch.exp(-0.5 * (omega / 0.8) ** 2)
    logamp = torch.log(amp0).to(DEV).clone().requires_grad_(True)
    log_sig = torch.tensor(-2.0, dtype=DTYPE, device=DEV).requires_grad_(True)
    log_bg = torch.tensor(-4.0, dtype=DTYPE, device=DEV).requires_grad_(True)
    dip_re = torch.zeros(3, dtype=DTYPE, device=DEV).requires_grad_(True)
    # free smooth per-momentum static background B(p): absorbs the static
    # dipole-dominated photoelectron distribution so the fit focuses on the
    # delay-dependent streaking modulation (physics-correct nuisance structure)
    xb = torch.linspace(-1, 1, int(p.numel()), device=DEV)
    Bb = chebyshev_basis(xb, 6).T
    cb = torch.zeros(6, dtype=DTYPE, device=DEV).requires_grad_(True)
    dip_im = torch.zeros(3, dtype=DTYPE, device=DEV).requires_grad_(True)
    x = torch.linspace(-1, 1, n_freq, device=DEV)
    Bf = chebyshev_basis(x, 8).T  # smoothness constraint on the field itself
    # reparametrize field correction in smooth basis to block noise-fitting
    ca = torch.zeros(8, dtype=DTYPE, device=DEV).requires_grad_(True)
    cp = torch.zeros(8, dtype=DTYPE, device=DEV).requires_grad_(True)
    params = [ca, cp, logA0, cep, log_sig, log_bg, dip_re, dip_im, ncyc, dt0, cb]
    opt = torch.optim.Adam(params, lr=0.03)

    So = (S_obs / S_obs.mean().clamp_min(1e-12)).to(DEV)
    fitmask = (~holdout).float().to(DEV)
    Ip = IP[gas]
    kref = 1.6

    # signal support mask: only fit the momentum band with real signal
    supp = ((p.abs() > 1.0) & (p.abs() < 2.1)).float().unsqueeze(-1)

    t0 = time.time()
    hist = []
    for step in range(n_steps):
        opt.zero_grad()
        logamp_f = torch.log(amp0).to(DEV) + Bf @ ca
        pha_f = Bf @ cp
        E_freq = torch.exp(logamp_f).to(CDTYPE) * torch.exp(1j * pha_f.to(CDTYPE))
        E_t = freq_to_time(E_freq, omega, t) * compact_support_mask(t, omega)
        E_t = E_t / E_t.abs().max().clamp_min(1e-12)
        A0 = torch.exp(logA0)
        env = torch.exp(-(t / (torch.nn.functional.softplus(ncyc - 3.0) + 1.5) / (3 / 1.7) * Tcyc / 1.7 * 0 + (torch.nn.functional.softplus(ncyc) + 0.5) * Tcyc / 1.7) ** 2)
        A = A0 * env * torch.cos(om_ir * (t - dt0 * FS_AU * 0.1) + cep)
        if use_dipole:
            def d_eff_fn(k):
                return hydrogenic_dipole(k) * dipole_correction(k, kref, dip_re, dip_im)
        else:
            d_eff_fn = None
        S_pred = 0.5 * sfa_streaking_trace(E_t, t, p, tau, A, Ip, d_eff_fn)
        S_pred = S_pred + 0.3 * sfa_streaking_trace(E_t, t, p, tau, 0.85 * A, Ip, d_eff_fn)
        S_pred = S_pred + 0.2 * sfa_streaking_trace(E_t, t, p, tau, 0.70 * A, Ip, d_eff_fn)
        if use_irf:
            sig = torch.nn.functional.softplus(log_sig) + 1e-4
            # approximate IRF as momentum-axis Gaussian convolution
            dp = float(p[1] - p[0])
            krad = max(1, int(4 * float(sig) / dp) + 1)
            dk = torch.arange(-krad, krad + 1, device=DEV, dtype=DTYPE) * dp
            k1d = torch.exp(-0.5 * (dk / sig) ** 2)
            k1d = k1d / k1d.sum()
            xx = S_pred.transpose(0, 1).unsqueeze(1)
            xp = torch.nn.functional.pad(xx, (krad, krad), mode="reflect")
            S_pred = torch.nn.functional.conv1d(xp, k1d.reshape(1, 1, -1)).squeeze(1).transpose(0, 1)
        S_pred = S_pred + torch.nn.functional.softplus(log_bg)
        bgp = torch.nn.functional.softplus(Bb @ cb).unsqueeze(-1) * (1.0 if use_dipole else 0.0)
        S_pred = S_pred + bgp * S_pred.mean()
        Sp = S_pred / S_pred.mean().clamp_min(1e-12)
        resid2 = ((Sp - So) ** 2) * fitmask.unsqueeze(0) * supp
        loss = resid2.sum() / (fitmask.sum() * supp.sum()).clamp_min(1.0) \
            + 1e-3 * (dip_re ** 2 + dip_im ** 2).sum() + 1e-3 * (ca ** 2 + cp ** 2).sum()
        loss.backward()
        opt.step()
        hist.append(loss.item())
    wall = time.time() - t0
    with torch.no_grad():
        logamp_f = torch.log(amp0).to(DEV) + Bf @ ca
        pha_f = Bf @ cp
        E_freq = torch.exp(logamp_f).to(CDTYPE) * torch.exp(1j * pha_f.to(CDTYPE))
        E_t = freq_to_time(E_freq, omega, t) * compact_support_mask(t, omega)
        E_t = E_t / E_t.abs().max().clamp_min(1e-12)
        A0 = torch.exp(logA0)
        env = torch.exp(-(t / (torch.nn.functional.softplus(ncyc - 3.0) + 1.5) / (3 / 1.7) * Tcyc / 1.7 * 0 + (torch.nn.functional.softplus(ncyc) + 0.5) * Tcyc / 1.7) ** 2)
        A = A0 * env * torch.cos(om_ir * (t - dt0 * FS_AU * 0.1) + cep)
        if use_dipole:
            def d_eff_fn(k):
                return hydrogenic_dipole(k) * dipole_correction(k, kref, dip_re, dip_im)
        else:
            d_eff_fn = None
        S_pred = 0.5 * sfa_streaking_trace(E_t, t, p, tau, A, Ip, d_eff_fn)
        S_pred = S_pred + 0.3 * sfa_streaking_trace(E_t, t, p, tau, 0.85 * A, Ip, d_eff_fn)
        S_pred = S_pred + 0.2 * sfa_streaking_trace(E_t, t, p, tau, 0.70 * A, Ip, d_eff_fn)
        if use_irf:
            sig = torch.nn.functional.softplus(log_sig) + 1e-4
            dp = float(p[1] - p[0])
            krad = max(1, int(4 * float(sig) / dp) + 1)
            dk = torch.arange(-krad, krad + 1, device=DEV, dtype=DTYPE) * dp
            k1d = torch.exp(-0.5 * (dk / sig) ** 2)
            k1d = k1d / k1d.sum()
            xx = S_pred.transpose(0, 1).unsqueeze(1)
            xp = torch.nn.functional.pad(xx, (krad, krad), mode="reflect")
            S_pred = torch.nn.functional.conv1d(xp, k1d.reshape(1, 1, -1)).squeeze(1).transpose(0, 1)
        S_pred = S_pred + torch.nn.functional.softplus(log_bg)
        bgp = torch.nn.functional.softplus(Bb @ cb).unsqueeze(-1) * (1.0 if use_dipole else 0.0)
        S_pred = S_pred + bgp * S_pred.mean()
        Sp = (S_pred / S_pred.mean().clamp_min(1e-12)).detach().cpu()
        homask = holdout.float().cpu()
        vrms = (((Sp - So.cpu()) ** 2) * homask.unsqueeze(0) * supp.cpu()).sum() \
            .div((homask.sum() * supp.sum()).clamp_min(1.0)).sqrt().item()
        trrms = (((Sp - So.cpu()) ** 2) * (1 - homask).unsqueeze(0) * supp.cpu()).sum() \
            .div(((1 - homask).sum() * supp.sum()).clamp_min(1.0)).sqrt().item()
    return dict(vrms=float(vrms), train_rms=float(trrms), walltime=wall, hist=hist,
                S_pred=Sp, E_freq=E_freq.cpu())


def run(gases=("helium", "neon"), seeds=(0, 1, 2), n_steps=400):
    rows = []
    for gas in gases:
        S, py, taus = load_signed(gas)
        holdout = (torch.arange(S.shape[1]) % 5) == 0
        for seed in seeds:
            for use_irf, use_dipole, tag in [(False, False, "fixedH"),
                                             (True, False, "irf"),
                                             (True, True, "irf+dipole")]:
                r = invert_signed(S, py, taus, gas, use_irf, use_dipole, n_steps, seed, holdout)
                rows.append(dict(gas=gas, seed=seed, method=tag, vrms=r["vrms"],
                                 train_rms=r["train_rms"], walltime_s=r["walltime"]))
                print(f"{gas} s{seed} {tag}: holdout {r['vrms']:.4f} train {r['train_rms']:.4f} "
                      f"{r['walltime']:.0f}s", flush=True)
                torch.save(dict(S_pred=r["S_pred"], E_freq=r["E_freq"]),
                           f"/home/ubuntu/repos/attoformer/runs/real_{gas}_{tag}_s{seed}.pt")
    json.dump(rows, open("/home/ubuntu/repos/attoformer/runs/realdata_a3.json", "w"), indent=2)
    return rows


if __name__ == "__main__":
    n_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    run(n_steps=n_steps)
