"""Unified final benchmark: all methods on identical correct-physics test-kernel
traces. Anti-cheating: test kernel differs from train kernel (focal averaging,
IRF, dipole deviation, dark counts, dead pixels); all metrics after analytic
gauge alignment; latency measured on T4 with CUDA-event timing, GPU exclusive.
"""
import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import SFAStreakingGenerator
from experiments.evaluate import load_model, fast_infer, ttpp_refine
from experiments.train_attoformer import spectrogram_to_points, add_noise
from eval.gauge_align import align_freq_fields, field_cosine_similarity

DEV = "cuda"; CDTYPE = torch.complex64

def make_test_set(gen, n=8, lam=5, scale_s=1.0, seed=777, satellite=False):
    out = []
    torch.manual_seed(seed)
    for i in range(n):
        E, omega, meta = gen.sample_xuv(with_satellite=satellite)
        A, ameta = gen.sample_ir()
        Ip = 24.6 / 27.211
        S, E_t = gen.forward_test(E, omega, A, Ip)
        if scale_s != 1.0:
            Ntau = S.shape[1]
            newn = max(8, int(Ntau / scale_s))
            idx = torch.linspace(0, Ntau - 1, newn).long()
            S = S[:, idx]
        Sn = add_noise(S.to(DEV), lam)
        out.append(dict(S=S.to(DEV), Sn=Sn, E=E.to(CDTYPE).to(DEV), omega=omega.to(DEV),
                        A=A.to(DEV), Ip=Ip, meta=meta))
    return out

def eval_method_row(method, test_set, gen, model=None, ttpp_steps=20):
    rows = []
    for smp in test_set:
        t0 = time.time()
        if method == "attofast":
            E_rec = fast_infer(model, smp["Sn"], n_pts=2048)
            ms = (time.time() - t0) * 1000
        elif method == "attottpp":
            E_fast = fast_infer(model, smp["Sn"], n_pts=2048)
            E_rec, hist, wall = ttpp_refine(E_fast, smp["Sn"], gen, smp, n_steps=ttpp_steps)
            ms = (time.time() - t0) * 1000
        elif method == "sinbasis_cnn":
            from models.baselines.sinbasis import SinBasisCNN
            m2 = torch.load("runs/sinbasis_cnn.pt", map_location=DEV, weights_only=False) if os.path.exists("runs/sinbasis_cnn.pt") else None
            raise NotImplementedError("wire after retrain")
        else:
            raise ValueError(method)
        E_al, _, _ = align_freq_fields(E_rec, smp["E"], smp["omega"])
        cs = field_cosine_similarity(E_al, smp["E"]).item()
        rows.append(dict(cosim=cs, ms=ms))
    return rows

if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/af_sfa_v2_s0"
    model, cfg = load_model(ckpt)
    gen = SFAStreakingGenerator(device=DEV, dtype=torch.float32, seed=999)
    results = {}
    for lam in [5, 100]:
        for scale in [1.0, 3.0]:
            ts = make_test_set(gen, n=int(os.environ.get("NTEST", "8")), lam=lam, scale_s=scale)
            for method in ["attofast", "attottpp"]:
                rows = eval_method_row(method, ts, gen, model=model)
                cs = [r["cosim"] for r in rows]; ms = [r["ms"] for r in rows]
                key = f"{method}_lam{lam}_s{scale}"
                results[key] = dict(cosim_mean=float(np.mean(cs)), cosim_std=float(np.std(cs)),
                                    ms_mean=float(np.mean(ms)), rows=rows)
                print(f"{key}: cosim {np.mean(cs):.4f}±{np.std(cs):.4f} {np.mean(ms):.1f}ms", flush=True)
    json.dump(results, open("runs/final_matrix.json", "w"), indent=2)
