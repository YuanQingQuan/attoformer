"""SSD baseline: measure real per-trace convergence time and lambda=5 accuracy on T4."""
import sys, time, json, torch
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import SFAStreakingGenerator
from models.baselines.ssd import ssd_reconstruct
from experiments.train_attoformer import add_noise
from eval.gauge_align import align_freq_fields, field_cosine_similarity
from data.generators import freq_to_time, time_to_freq

DEV = "cuda"
torch.manual_seed(0)
gen = SFAStreakingGenerator(device=DEV, dtype=torch.float32, seed=42)
rows = []
n_test = int(sys.argv[1]) if len(sys.argv) > 1 else 4
n_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
lam = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
t = gen.t.to(DEV); p = gen.p.to(DEV); tau = gen.tau_base.to(DEV)
for i in range(n_test):
    E, omega, meta = gen.sample_xuv()
    A, am = gen.sample_ir()
    Ip = 24.6/27.211
    S, E_t = gen.forward_test(E, omega, A, Ip)
    Sn = add_noise(S, lam).to(DEV)
    E_rec, losses, wall = ssd_reconstruct(Sn, t, p, tau, A.to(DEV), Ip, n_steps=n_steps, device=DEV)
    # convert time-domain field to frequency for gauge comparison
    E_rec_f = time_to_freq(E_rec.to(torch.complex64).to(DEV), omega.to(DEV), t)
    E_gt = E.to(torch.complex64).to(DEV)
    E_al, _, _ = align_freq_fields(E_rec_f, E_gt, omega.to(DEV))
    cs = field_cosine_similarity(E_al, E_gt).item()
    rows.append(dict(idx=i, walltime_s=wall, final_loss=losses[-1], cs=cs, n_steps=n_steps, lam=lam))
    print(f"trace {i}: {wall:.1f}s loss {losses[-1]:.3e} cosim {cs:.4f}", flush=True)
out = dict(rows=rows, mean_time=float(np.mean([r['walltime_s'] for r in rows])),
           mean_cs=float(np.mean([r['cs'] for r in rows])))
json.dump(out, open('runs/ssd_baseline.json','w'), indent=2)
print("MEAN time", out['mean_time'], "cosim", out['mean_cs'])
