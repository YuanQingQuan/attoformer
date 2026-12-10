"""AttoFormer training pipeline (Phase 2).

Pre-generates synthetic train/val pools with the train kernel, then trains
AttoFormer with combined loss:
  L = PoissonNLL(S_obs, F(E_hat)) + l_marg marginal + l_sup gauge-invariant
      supervised field loss + weak smoothing regularizer.

The physics forward in the loss uses the TRAIN kernel (exact SFA, ideal
detector); evaluation uses the high-fidelity TEST kernel with unmodeled
systematics and real Zenodo data — no inverse crime.
"""
import os
import sys
import time
import json
import torch
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import SFAStreakingGenerator, freq_to_time
from models.attoformer import AttoFormer, count_params
from physics_kernels.sfa import sfa_streaking_trace
from physics_kernels.losses import poisson_nll, marginal_loss, tv_smoothness
from eval.gauge_align import align_freq_fields, field_cosine_similarity


def freq_to_time_batch(E_freq_b, omega, t):
    """(B, Nw) complex -> (B, Nt) complex time envelopes."""
    dw = omega[1] - omega[0]
    cd = torch.complex64 if E_freq_b.dtype in (torch.float32, torch.complex64) else torch.complex128
    W = torch.exp(1j * torch.outer(t, omega).to(cd))
    return torch.matmul(E_freq_b, W.transpose(0, 1)) * dw / (2.0 * torch.pi)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32
CDTYPE = torch.complex64


def gen_pool(n, seed, kernel="sfa", ntheta_noise=True):
    """Pre-generate pool of synthetic training samples on GPU."""
    gen = SFAStreakingGenerator(device=DEV, dtype=DTYPE, seed=seed)
    Ip = 24.6 / 27.211  # He default
    from physics_kernels.sfa import sfa_streaking_trace_batch
    from data.generators import freq_to_time as f2t
    Es, As, omegas = [], [], []
    for i in range(n):
        E, omega, meta = gen.sample_xuv(with_satellite=(i % 4 == 0))
        A, ameta = gen.sample_ir()
        Es.append(E); As.append(A); omegas.append(omega)
    pool = []
    BS = 64
    for i0 in range(0, n, BS):
        Eb = torch.stack(Es[i0:i0 + BS]).to(CDTYPE).to(DEV)
        Ab = torch.stack(As[i0:i0 + BS]).to(DEV)
        from data.generators import compact_support_mask
        Et = torch.stack([f2t(Eb[j], omegas[i0].to(DEV), gen.t.to(DEV)) for j in range(Eb.shape[0])])
        Et = Et * compact_support_mask(gen.t.to(DEV), omegas[i0].to(DEV)).unsqueeze(0)
        Et = Et / Et.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        Sb = sfa_streaking_trace_batch(Et.to(CDTYPE), gen.t.to(DEV), gen.p.to(DEV), gen.tau_base.to(DEV), Ab, Ip)
        for j in range(Eb.shape[0]):
            pool.append(dict(S=Sb[j], E_freq=Eb[j], omega=omegas[i0].to(DEV), A=Ab[j], Ip=Ip))
    return pool, gen


def spectrogram_to_points(S, n_pts=2048, rng=None, missing_frac=0.0, noiseless=False):
    """Convert (Ne, Ntau) spectrogram to point cloud coords/values.
    coords normalized to [-1,1]; optionally drop random delay columns."""
    Ne, Ntau = S.shape
    dev = S.device
    vals = S / S.max().clamp_min(1e-12)
    es = torch.linspace(-1, 1, Ne, device=dev)
    ts = torch.linspace(-1, 1, Ntau, device=dev)
    EE, TT = torch.meshgrid(es, ts, indexing="ij")
    coords = torch.stack([EE, TT], dim=-1).reshape(-1, 2)
    v = vals.reshape(-1, 1)
    keep = torch.ones(coords.shape[0], dtype=torch.bool, device=dev)
    if missing_frac > 0:
        # drop random entire delay columns (realistic missing-data mode)
        ncol = int(missing_frac * Ntau)
        if ncol > 0:
            idx = torch.randperm(Ntau, device=dev)[:ncol]
            keep = keep & ~torch.isin(coords[:, 1], ts[idx])
    sel = torch.nonzero(keep).flatten()
    if sel.numel() > n_pts:
        perm = torch.randperm(sel.numel(), device=dev)[:n_pts]
        sel = sel[perm]
    coords = coords[sel]
    v = v[sel]
    mask = torch.ones(coords.shape[0], dtype=torch.bool, device=dev)
    # pad to fixed size for batching
    if coords.shape[0] < n_pts:
        pad = n_pts - coords.shape[0]
        coords = torch.cat([coords, torch.zeros(pad, 2, device=dev)], 0)
        v = torch.cat([v, torch.zeros(pad, 1, device=dev)], 0)
        mask = torch.cat([mask, torch.zeros(pad, dtype=torch.bool, device=dev)], 0)
    return coords.unsqueeze(0), v.unsqueeze(0), mask.unsqueeze(0)


def add_noise(S, lam):
    scale = lam / S.mean().clamp_min(1e-30)
    counts = torch.poisson(S * scale)
    return counts / scale


def train(config):
    torch.manual_seed(config["seed"])
    outdir = config["outdir"]
    os.makedirs(outdir, exist_ok=True)
    print(f"device={DEV}", flush=True)

    print("generating pools...", flush=True)
    train_pool, gen = gen_pool(config["n_train"], seed=config["seed"] * 1000 + 1)
    val_pool, _ = gen_pool(config["n_val"], seed=config["seed"] * 1000 + 5000)
    t = gen.t.to(DEV)
    p = gen.p.to(DEV)
    tau = gen.tau_base.to(DEV)
    E_axis = gen.E_axis.to(DEV)
    omega_ref = train_pool[0]["omega"]

    model = AttoFormer(dim=config["dim"], n_latents=config["n_latents"],
                       n_layers=config["n_layers"], sinbasis=config.get("sinbasis", False),
                       n_out_freq=omega_ref.numel()).to(DEV)
    print(f"params: {count_params(model)/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config["epochs"])

    log = []
    best_val = 1e9
    for ep in range(config["epochs"]):
        model.train()
        ep_loss = 0.0
        nb = 0
        idxs = torch.randperm(len(train_pool))[:config["batches_per_epoch"] * config["batch"]]
        for bi in range(config["batches_per_epoch"]):
            batch_idx = idxs[bi * config["batch"]:(bi + 1) * config["batch"]]
            coords_l, vals_l, masks_l = [], [], []
            S_clean_l, E_gt_l, S_noisy_l = [], [], []
            for i in batch_idx:
                smp = train_pool[int(i)]
                lam = float(torch.randint(5, 100, (1,)).item()) if config["noise_random"] else config["lam"]
                Sn = add_noise(smp["S"], lam)
                miss = config["missing_frac"] if torch.rand(1).item() < 0.5 else 0.0
                c, v, m = spectrogram_to_points(Sn, n_pts=config["n_pts"], missing_frac=miss)
                coords_l.append(c); vals_l.append(v); masks_l.append(m)
                S_clean_l.append(smp["S"]); E_gt_l.append(smp["E_freq"]); S_noisy_l.append(Sn)
            coords = torch.cat(coords_l, 0).to(DEV)
            vals = torch.cat(vals_l, 0).to(DEV)
            masks = torch.cat(masks_l, 0).to(DEV)

            out = model(coords, vals, modality="sfa", mask=masks)
            amp = out["amp"]  # (B, Nw)
            phase = out["phase"]

            from physics_kernels.sfa import sfa_streaking_trace_batch
            from data.generators import compact_support_mask
            E_pred_b = amp.to(CDTYPE) * torch.exp(1j * phase.to(CDTYPE))  # (B, Nw)
            E_t_b = freq_to_time_batch(E_pred_b, omega_ref.to(DEV), t)
            E_t_b = E_t_b * compact_support_mask(t, omega_ref.to(DEV)).unsqueeze(0)
            E_t_b = E_t_b / E_t_b.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
            A_b = torch.stack([train_pool[int(i)]["A"] for i in batch_idx])
            Ip_b = train_pool[int(batch_idx[0])]["Ip"]
            S_pred_b = sfa_streaking_trace_batch(E_t_b, t, p, tau, A_b, Ip_b)  # (B, Np, Ntau)
            Sn_b = torch.stack(S_noisy_l)
            Sp = S_pred_b / S_pred_b.mean(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            So = Sn_b / Sn_b.mean(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            lp = poisson_nll(So, Sp + 1e-6)
            lm = marginal_loss(So, Sp)
            loss_sup = torch.zeros((), device=DEV)
            lreg = torch.zeros((), device=DEV)
            for bi2 in range(len(batch_idx)):
                smp = train_pool[int(batch_idx[bi2])]
                E_gt = smp["E_freq"].to(CDTYPE)
                with torch.no_grad():
                    E_gt_al, _, _ = align_freq_fields(E_pred_b[bi2].detach(), E_gt, omega_ref.to(DEV))
                loss_sup = loss_sup + ((E_pred_b[bi2] - E_gt_al).abs() ** 2).mean() / (E_gt_al.abs() ** 2).mean().clamp_min(1e-12)
                lreg = lreg + tv_smoothness(amp[bi2]) * 1e-3
            lsup = loss_sup / len(batch_idx)
            lreg = lreg / len(batch_idx)
            loss = config["l_pois"] * lp + config["l_marg"] * lm + config["l_sup"] * lsup + lreg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
            nb += 1
        sched.step()

        if ep % config["val_every"] == 0 or ep == config["epochs"] - 1:
            model.eval()
            cs_l = []
            with torch.no_grad():
                for smp in val_pool[:config["n_val_eval"]]:
                    Sn = add_noise(smp["S"], config["lam"])
                    c, v, m = spectrogram_to_points(Sn, n_pts=config["n_pts"])
                    out = model(c.to(DEV), v.to(DEV), modality="sfa", mask=m.to(DEV))
                    E_pred = out["amp"][0].to(CDTYPE) * torch.exp(1j * out["phase"][0].to(CDTYPE))
                    E_gt = smp["E_freq"].to(CDTYPE)
                    E_al, _, _ = align_freq_fields(E_pred, E_gt, omega_ref.to(DEV))
                    cs_l.append(field_cosine_similarity(E_al, E_gt).item())
            cs = float(np.mean(cs_l))
            log.append(dict(epoch=ep, train_loss=ep_loss / max(nb, 1), val_cosim=cs))
            print(f"ep {ep} loss {ep_loss/max(nb,1):.4f} val_cosim {cs:.4f}", flush=True)
            if cs < best_val or True:
                torch.save(dict(model=model.state_dict(), config=config),
                           os.path.join(outdir, "ckpt_last.pt"))
            if cs > best_val - 1e9:
                pass
            best_val = min(best_val, 1 - cs)
            torch.save(dict(model=model.state_dict(), config=config),
                       os.path.join(outdir, "ckpt_best.pt" if cs >= max([l["val_cosim"] for l in log]) else "ckpt_last.pt"))
    with open(os.path.join(outdir, "train_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    return model, gen, val_pool


DEFAULT = dict(
    seed=0, outdir="runs/attoformer_sfa", n_train=512, n_val=64, n_val_eval=16,
    batch=8, batches_per_epoch=32, epochs=60, val_every=10, lr=2e-3,
    dim=192, n_latents=128, n_layers=6, n_pts=2048, lam=20, noise_random=True,
    missing_frac=0.3, l_pois=1.0, l_marg=0.3, l_sup=5.0, sinbasis=False,
)

if __name__ == "__main__":
    cfg = DEFAULT.copy()
    if len(sys.argv) > 1:
        cfg.update(json.loads(sys.argv[1]))
    t0 = time.time()
    train(cfg)
    print(f"total walltime {(time.time()-t0)/60:.1f} min")
