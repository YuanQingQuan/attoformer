import sys, time, json, torch
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import SFAStreakingGenerator, time_to_freq
from models.baselines.ssd import ssd_reconstruct
from experiments.train_attoformer import add_noise
from eval.gauge_align import align_freq_fields, field_cosine_similarity

DEV="cuda"
gen = SFAStreakingGenerator(device=DEV, dtype=torch.float32, seed=42)
t = gen.t.to(DEV); p = gen.p.to(DEV); tau = gen.tau_base.to(DEV)
rows=[]
for lam, nsteps in [(5, 3000), (5, 6000)]:
    csl=[]; times=[]
    for i in range(3):
        E, omega, meta = gen.sample_xuv()
        A, am = gen.sample_ir()
        S, E_t = gen.forward_train(E, omega, A, 24.6/27.211)
        Sn = add_noise(S, lam).to(DEV)
        E_rec, losses, wall = ssd_reconstruct(Sn, t, p, tau, A.to(DEV), 24.6/27.211, n_steps=nsteps, device=DEV, lr=1e-2)
        E_rec_f = time_to_freq(E_rec.to(torch.complex64).to(DEV), omega.to(DEV), t)
        E_gt = E.to(torch.complex64).to(DEV)
        E_al,_,_ = align_freq_fields(E_rec_f, E_gt, omega.to(DEV))
        cs = field_cosine_similarity(E_al, E_gt).item()
        csl.append(cs); times.append(wall)
        print(f"lam{lam} steps{nsteps} trace{i}: cs {cs:.4f} time {wall:.0f}s loss {losses[-1]:.2e}", flush=True)
    rows.append(dict(lam=lam, nsteps=nsteps, cs=float(np.mean(csl)), time=float(np.mean(times))))
json.dump(rows, open('runs/ssd_tune.json','w'), indent=2)
