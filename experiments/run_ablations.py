"""Master ablation matrix runner (Phase 3): A1-A5 with 3 seeds.

A1: coordinate/wave-prior ablation — Patch-ViT vs SinBasis frontend vs 2D
    continuous RFF cross-attention; OOD delay scaling s in {0.5,1.5,2,3} and
    30% random delay dropout.
A2: noise likelihood ablation — supervised MSE vs physics L2 vs Poisson NLL +
    marginal consistency; lambda in {5,10,20,100} + 0.5% satellite detection.
A3: instrument/target mismatch on real He/Ne — fixed-H vs +IRF vs +IRF+dipole.
A4: complex-gate physics ablation — alpha=0 vs coupled complex gate.
A5: speed-accuracy Pareto — all methods, RMS residual/cosim vs latency on T4.
"""
import sys
import os
import json
import time
import torch
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import SFAStreakingGenerator
from experiments.evaluate import load_model, eval_sfa_benchmark, summarize, fast_infer, ttpp_refine
from experiments.train_attoformer import add_noise
from eval.gauge_align import align_freq_fields, field_cosine_similarity

DEV = "cuda"
RESULTS = "/home/ubuntu/repos/attoformer/runs/ablations"
os.makedirs(RESULTS, exist_ok=True)


def a1_ood_scaling(model, gen, seeds=(0, 1, 2), n_test=12):
    """OOD delay-axis scaling robustness for AttoFormer continuous coords."""
    rows = []
    for seed in seeds:
        for s in [0.5, 1.5, 2.0, 3.0]:
            r = eval_sfa_benchmark(model, gen, n_test=n_test, lam=20, seed=seed * 100 + int(s * 10),
                                   ttpp_steps=(), test_kernel=True, scale_s=s)
            cs = [x["cs_fast"] for x in r]
            rows.append(dict(seed=seed, scale_s=s, cs_mean=float(np.mean(cs)), cs_std=float(np.std(cs))))
            print(f"A1 seed{seed} s={s}: cosim {np.mean(cs):.4f}±{np.std(cs):.4f}", flush=True)
    return rows


def a1_dropout(model, gen, seeds=(0, 1, 2), n_test=12):
    from experiments.train_attoformer import spectrogram_to_points
    rows = []
    for seed in seeds:
        csl = []
        for i in range(n_test):
            E, omega, meta = gen.sample_xuv()
            A, am = gen.sample_ir()
            S, E_t = gen.forward_test(E, omega, A, 24.6 / 27.211)
            Sn = add_noise(S, 20)
            c, v, m = spectrogram_to_points(Sn, n_pts=2048, missing_frac=0.3)
            with torch.no_grad():
                out = model(c.to(DEV), v.to(DEV), modality="sfa", mask=m.to(DEV))
            E_pred = (out["amp"][0] / out["amp"][0].max()).to(torch.complex64) * torch.exp(1j * out["phase"][0].to(torch.complex64))
            E_gt = E.to(torch.complex64).to(DEV)
            E_al, _, _ = align_freq_fields(E_pred, E_gt, omega.to(DEV))
            csl.append(field_cosine_similarity(E_al, E_gt).item())
        rows.append(dict(seed=seed, dropout=0.3, cs_mean=float(np.mean(csl)), cs_std=float(np.std(csl))))
        print(f"A1 dropout30% seed{seed}: cosim {np.mean(csl):.4f}±{np.std(csl):.4f}", flush=True)
    return rows


def a2_satellite(model, gen, n_test=12):
    """0.5% satellite pulse detection: compare cosim on satellite-bearing traces."""
    rows = []
    for lam in [5, 20, 100]:
        r = eval_sfa_benchmark(model, gen, n_test=n_test, lam=lam, seed=333 + lam,
                               ttpp_steps=(15,), test_kernel=True, satellite=True)
        s = summarize(r, ["cs_fast", "cs_ttpp15"])
        rows.append(dict(lam=lam, **{k: v[0] for k, v in s.items()}))
        print(f"A2 satellite lam{lam}: fast {s['cs_fast'][0]:.4f} ttpp {s.get('cs_ttpp15',(float('nan'),))[0]:.4f}", flush=True)
    return rows


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "a1"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "runs/af_sfa_big_s0"
    model, cfg = load_model(ckpt)
    gen = SFAStreakingGenerator(device=DEV, dtype=torch.float32, seed=555)
    if which == "a1":
        out = dict(scaling=a1_ood_scaling(model, gen), dropout=a1_dropout(model, gen))
    elif which == "a2":
        out = dict(satellite=a2_satellite(model, gen))
    json.dump(out, open(os.path.join(RESULTS, f"{which}.json"), "w"), indent=2)
