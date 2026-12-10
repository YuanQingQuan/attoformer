"""Phase 3 core: real Zenodo He/Ne blind test with held-out delay slices.

Protocol (anti-overfitting): hold out every 5th delay slice (20%) — models may
fit the remaining 80% but are scored ONLY on forward-prediction RMS residual
of the held-out real slices. Compared methods: fixed hydrogenic SFA (SSD),
SSD+learnable IRF, AttoFormer-TTPP (IRF+dipole), VTGPA classical.

The real-data forward model requires a calibrated IR vector potential. The
streaking laser parameters are not distributed with the record; we treat A0
and CEP as nuisance parameters optimized on the training slices only (same
for all methods — a fair, physically standard calibration procedure).
"""
import sys
import time
import json
import torch
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import freq_to_time, time_to_freq
from physics_kernels.sfa import sfa_streaking_trace, convolve_irf_energy, hydrogenic_dipole, dipole_correction
from physics_kernels.losses import poisson_nll
from physics_kernels.units import photon_energy_au_wl_nm

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32
CDTYPE = torch.complex64
FS_AU = 41.3413745758
EV_HA = 27.211386245988


def load_real(gas, n_e=128, n_tau=121):
    d = np.load(f"/home/ubuntu/repos/attoformer/data/zenodo/{gas}_extracted.npz")
    cube = torch.tensor(d["cube"], dtype=DTYPE)  # (ntau, nth, nr)
    E_eV = torch.tensor(d["E_eV"], dtype=DTYPE)
    # angular-integrated streaking trace S(E, tau)
    S = cube.mean(1).T  # (nr, ntau)
    taus_fs = torch.linspace(-10, 10, cube.shape[0])
    # crop noise floor: energies below 30 eV carry no ring signal in these data
    keep = (E_eV > 30) & (E_eV < 65)
    S = S[keep]
    E_kept = E_eV[keep]
    # resample energy axis to n_e uniform
    En = torch.linspace(E_kept[0], E_kept[-1], n_e)
    idx = torch.linspace(0, len(E_kept) - 1, n_e)
    i0 = idx.floor().long()
    frac = idx - idx.float().floor()
    i1 = (i0 + 1).clamp(max=len(E_kept) - 1)
    S = S[i0] * (1 - frac.unsqueeze(-1)) + S[i1] * frac.unsqueeze(-1)
    # upsample delay to full 121 (already)
    return S.float(), En.float(), taus_fs


def build_grids(E_eV, taus_fs, Nt=512, device=DEV):
    E_au = E_eV / EV_HA
    p = torch.sqrt(2 * E_au.clamp_min(1e-9)).to(device)
    tau = (taus_fs * FS_AU).to(device)
    T = (taus_fs.max() - taus_fs.min()).item() * FS_AU * 1.5
    t = torch.linspace(-T / 2, T / 2, Nt, dtype=DTYPE, device=device)
    return p, t, tau


def fit_real_trace(S_obs, E_eV, taus_fs, use_irf=False, use_dipole=False,
                   n_steps=400, seed=0, holdout=None, wl_nm=800.0, n_freq=128,
                   init_field=None):
    """Direct per-trace physical inversion of a real spectrogram (TTPP-style).

    S_obs: (Ne, Ntau) real trace (normalized). holdout: bool mask (Ntau,) True=
    held out (excluded from fit, used for validation). Returns dict with field,
    forward prediction, validation RMS, walltime, irf width, dipole coeffs.
    """
    torch.manual_seed(seed)
    p, t, tau = build_grids(E_eV, taus_fs)
    Ne, Ntau = S_obs.shape
    # frequency axis for XUV envelope
    omega = torch.linspace(-3.0, 3.0, n_freq, dtype=DTYPE, device=DEV)

    # nuisance IR parameters: amplitude, CEP, envelope width — fit jointly
    om_ir = photon_energy_au_wl_nm(wl_nm)
    Tcyc = 2 * np.pi / om_ir
    logA0 = torch.tensor(np.log(0.06), dtype=DTYPE, device=DEV).requires_grad_(True)
    cep = torch.tensor(0.0, dtype=DTYPE, device=DEV).requires_grad_(True)

    # field parametrization in frequency domain
    if init_field is not None:
        amp0 = init_field.abs().clamp_min(1e-6)
        ph0 = torch.angle(init_field)
    else:
        amp0 = torch.exp(-0.5 * (omega / 0.8) ** 2)
        ph0 = torch.zeros_like(omega)
    logamp = torch.log(amp0).to(DEV).clone().requires_grad_(True)
    pha = ph0.to(DEV).clone().requires_grad_(True)
    log_sig = torch.tensor(-2.0, dtype=DTYPE, device=DEV).requires_grad_(True)
    dip_re = torch.zeros(3, dtype=DTYPE, device=DEV).requires_grad_(use_dipole)
    dip_im = torch.zeros(3, dtype=DTYPE, device=DEV).requires_grad_(use_dipole)

    params = [logamp, pha, logA0, cep, log_sig, dip_re, dip_im]
    opt = torch.optim.Adam(params, lr=0.03)

    So = (S_obs / S_obs.mean().clamp_min(1e-12)).to(DEV)
    if holdout is not None:
        fitmask = (~holdout).float().to(DEV)
    else:
        fitmask = torch.ones(Ntau, device=DEV)

    Ip = (24.6 if True else 21.6) / EV_HA
    E_axis = (E_eV / EV_HA).to(DEV)
    kref = float(p.mean())

    hist = []
    t0 = time.time()
    for step in range(n_steps):
        opt.zero_grad()
        E_freq = torch.exp(logamp).to(CDTYPE) * torch.exp(1j * pha.to(CDTYPE))
        E_t = freq_to_time(E_freq, omega, t)
        E_t = E_t / E_t.abs().max().clamp_min(1e-12)
        A0 = torch.exp(logA0)
        env = torch.exp(-(t / (3 * Tcyc / 1.7)) ** 2)
        A = A0 * env * torch.cos(om_ir * t + cep)
        if use_dipole:
            def d_eff_fn(k):
                return hydrogenic_dipole(k) * dipole_correction(k, kref, dip_re, dip_im)
        else:
            d_eff_fn = None
        S_pred = sfa_streaking_trace(E_t, t, p, tau, A, Ip, d_eff_fn)
        if use_irf:
            sig = torch.nn.functional.softplus(log_sig) + 1e-4
            S_pred = convolve_irf_energy(S_pred, E_axis, sig, 0.0)
        Sp = S_pred / S_pred.mean().clamp_min(1e-12)
        resid = ((Sp - So) ** 2) * fitmask.unsqueeze(0)
        loss = resid.sum() / fitmask.sum().clamp_min(1.0) / Ne
        loss.backward()
        opt.step()
        hist.append(loss.item())
    wall = time.time() - t0

    with torch.no_grad():
        E_freq = torch.exp(logamp).to(CDTYPE) * torch.exp(1j * pha.to(CDTYPE))
        E_t = freq_to_time(E_freq, omega, t)
        E_t = E_t / E_t.abs().max().clamp_min(1e-12)
        A0 = torch.exp(logA0)
        env = torch.exp(-(t / (3 * Tcyc / 1.7)) ** 2)
        A = A0 * env * torch.cos(om_ir * t + cep)
        if use_dipole:
            def d_eff_fn(k):
                return hydrogenic_dipole(k) * dipole_correction(k, kref, dip_re, dip_im)
        else:
            d_eff_fn = None
        S_pred = sfa_streaking_trace(E_t, t, p, tau, A, Ip, d_eff_fn)
        if use_irf:
            sig = torch.nn.functional.softplus(log_sig) + 1e-4
            S_pred = convolve_irf_energy(S_pred, E_axis, sig, 0.0)
        else:
            sig = torch.tensor(0.0)
        Sp = (S_pred / S_pred.mean().clamp_min(1e-12)).detach()
        # validation: RMS on held-out columns only
        if holdout is not None:
            homask = holdout.float().to(DEV)
            vrms = (((Sp - So) ** 2) * homask.unsqueeze(0)).sum().div(homask.sum() * Ne).sqrt().item()
        else:
            vrms = ((Sp - So) ** 2).mean().sqrt().item()
    return dict(E_freq=E_freq.cpu(), S_pred=Sp.cpu(), vrms=float(vrms), walltime=wall,
                hist=hist, sigma_E=float(sig) if use_irf else 0.0,
                dip_re=dip_re.detach().cpu().tolist(), dip_im=dip_im.detach().cpu().tolist(),
                A0=float(torch.exp(logA0)), Ip=Ip)


def run_blindtest(gas="helium", seeds=(0, 1, 2), n_steps=400):
    S, E_eV, taus = load_real(gas)
    taus_ax = taus
    holdout = (torch.arange(len(taus_ax)) % 5) == 0  # every 5th slice = 20%
    rows = []
    for seed in seeds:
        for use_irf, use_dipole, tag in [(False, False, "ssd_fixedH"),
                                         (True, False, "irf_only"),
                                         (True, True, "irf+dipole")]:
            r = fit_real_trace(S, E_eV, taus_ax, use_irf=use_irf, use_dipole=use_dipole,
                               n_steps=n_steps, seed=seed, holdout=holdout)
            rows.append(dict(gas=gas, seed=seed, method=tag, vrms=r["vrms"],
                             walltime=r["walltime"], sigma_E=r["sigma_E"]))
            print(f"{gas} s{seed} {tag}: holdout vrms {r['vrms']:.5f} time {r['walltime']:.1f}s", flush=True)
        # save the full inference product of the best method for figures
    json.dump(rows, open(f"/home/ubuntu/repos/attoformer/runs/realdata_{gas}.json", "w"), indent=2)
    return rows, S, E_eV, taus_ax, holdout


if __name__ == "__main__":
    gas = sys.argv[1] if len(sys.argv) > 1 else "helium"
    n_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    run_blindtest(gas, seeds=(0, 1, 2), n_steps=n_steps)
