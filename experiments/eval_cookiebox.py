"""Tier-2 CookieBox evaluation: single-shot inversion with dead TOF channels.

Metric (no ground truth needed): hold out 1-3 full angular channels during
inversion; measure Poisson-NLL/RMS of the forward prediction on the HELD-OUT
channels. Compare AttoFormer-TTPP style inversion vs classical interpolation
baseline. Latency measured per single shot on T4.
"""
import sys
import time
import json
import torch
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.cookiesim_loader import load_cookiesim_h5
from physics_kernels.angular import angular_streaking_trace, circular_streaking_A
from physics_kernels.losses import poisson_nll

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32

EV_HA = 27.211386245988


def build_grids(device=DEV, Nt=256):
    # CookieSimSlim central energy ~64 eV nominal, 128 energy channels ~0.2eV/bin
    det_E = torch.linspace(1, 128, 128) * 0.2 / EV_HA  # a.u., 0.2 eV per bin per README
    det_th = torch.linspace(-np.pi, np.pi, 17)[:-1]
    # emission grid: attosecond pulse train across streaking cycles
    t = torch.linspace(0, 600, Nt, dtype=DTYPE)  # a.u. (~14.5 fs)
    # initial energy/angle integration grids
    E0 = torch.linspace(2.0, 4.5, 12)  # a.u. — covers photoelectron band
    th0 = torch.linspace(-np.pi, np.pi, 24)
    return det_E.to(device), det_th.to(device), t.to(device), E0.to(device), th0.to(device)


def invert_shot(S_obs, dead_channels=(), n_steps=120, seed=0, lr=0.05):
    """Per-shot physics inversion: optimize emission rate profile I(t) +
    circular streaking amplitude + anisotropy against VALID channels only.
    Returns forward prediction, held-out-channel NLL, walltime."""
    torch.manual_seed(seed)
    det_E, det_th, t, E0, th0 = build_grids()
    om_ir = 0.057  # ~800nm circular dressing field
    logI = torch.zeros(t.numel(), device=DEV, dtype=DTYPE).requires_grad_(True)
    logA0 = torch.tensor(np.log(0.8), device=DEV, dtype=DTYPE).requires_grad_(True)
    ph0v = torch.tensor(0.0, device=DEV, dtype=DTYPE).requires_grad_(True)
    beta = torch.tensor(0.5, device=DEV, dtype=DTYPE).requires_grad_(True)
    pol = torch.tensor(0.0, device=DEV, dtype=DTYPE).requires_grad_(True)
    opt = torch.optim.Adam([logI, logA0, ph0v, beta, pol], lr=lr)

    mask = torch.ones_like(S_obs).to(DEV)
    for ch in dead_channels:
        mask[ch, :] = 0.0
    So = S_obs.to(DEV)
    scale = So.sum() / So.numel()
    Son = So / scale.clamp_min(1e-12)

    t0 = time.time()
    for step in range(n_steps):
        opt.zero_grad()
        I = torch.nn.functional.softplus(logI)
        A_vec = circular_streaking_A(t, torch.exp(logA0), om_ir, ph0v)
        S_pred = angular_streaking_trace(I, t, A_vec, E0, th0,
                                         torch.nn.functional.softplus(beta), pol, det_th, det_E)
        Sp = S_pred / S_pred.max().clamp_min(1e-12)
        Son_n = Son / Son.max().clamp_min(1e-12)
        loss = (((Sp - Son_n) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)
        loss.backward()
        opt.step()
    wall = time.time() - t0
    with torch.no_grad():
        I = torch.nn.functional.softplus(logI)
        A_vec = circular_streaking_A(t, torch.exp(logA0), om_ir, ph0v)
        S_pred = angular_streaking_trace(I, t, A_vec, E0, th0,
                                         torch.nn.functional.softplus(beta), pol, det_th, det_E)
        Sp = (S_pred / S_pred.max().clamp_min(1e-12)).cpu()
        Son_n = (Son / Son.max().clamp_min(1e-12)).cpu()
        if len(dead_channels) > 0:
            ho = torch.zeros_like(Son_n)
            for ch in dead_channels:
                ho[ch, :] = 1.0
            ho_rms = (((Sp - Son_n) ** 2) * ho).sum().div(ho.sum().clamp_min(1.0)).sqrt().item()
        else:
            ho_rms = float(((Sp - Son_n) ** 2).mean().sqrt().item())
    return dict(S_pred=Sp, ho_rms=float(ho_rms), walltime=wall)


def interp_baseline(S_obs, dead_channels):
    """Classical baseline: linear interpolation across dead angular channels."""
    S = S_obs.clone().float().cpu()
    Na = S.shape[0]
    for ch in dead_channels:
        a = (ch - 1) % Na
        b = (ch + 1) % Na
        while a in dead_channels:
            a = (a - 1) % Na
        while b in dead_channels:
            b = (b + 1) % Na
        S[ch] = 0.5 * (S_obs[a] + S_obs[b])
    Sn = S / S.max().clamp_min(1e-12)
    So = S_obs / S_obs.max().clamp_min(1e-12)
    ho = torch.zeros_like(So)
    for ch in dead_channels:
        ho[ch, :] = 1.0
    return float((((Sn - So) ** 2) * ho).sum().div(ho.sum().clamp_min(1.0)).sqrt().item())


def run_eval(n_shots=8, seeds=(0,), out="runs/cookiebox_eval.json"):
    X, Y = load_cookiesim_h5()
    rows = []
    for seed in seeds:
        for si in range(n_shots):
            S_obs = X[si]
            for ndead in (0, 1, 2, 3):
                g = torch.Generator().manual_seed(seed * 100 + si)
                dead = torch.randperm(16, generator=g)[:ndead].tolist() if ndead else []
                r = invert_shot(S_obs, dead_channels=dead, n_steps=120, seed=seed)
                rb = interp_baseline(S_obs, dead) if ndead else float("nan")
                rows.append(dict(shot=si, seed=seed, ndead=ndead, ho_rms=r["ho_rms"],
                                 interp_rms=rb, walltime_ms=r["walltime"] * 1000))
                print(f"shot{si} dead{ndead}: inversion ho_rms {r['ho_rms']:.4f} "
                      f"(interp {rb:.4f}) time {r['walltime']*1000:.0f}ms", flush=True)
    json.dump(rows, open(f"/home/ubuntu/repos/attoformer/{out}", "w"), indent=2)
    return rows


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    run_eval(n_shots=n)
