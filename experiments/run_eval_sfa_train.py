"""Kernel A eval on EXACT SFA traces (the spec's primary Tier3-A benchmark)."""
import sys, json, torch
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import SFAStreakingGenerator
from experiments.evaluate import load_model, eval_sfa_benchmark, summarize

DEV="cuda"
model, cfg = load_model("runs/af_sfa_s0")
gen = SFAStreakingGenerator(device=DEV, dtype=torch.float32, seed=999)
results = {}
for lam in [5, 10, 20, 100]:
    rows = eval_sfa_benchmark(model, gen, n_test=16, lam=lam, seed=2000+lam, ttpp_steps=(15,), test_kernel=False)
    s = summarize(rows, ["cs_fast","t_fast_ms","cs_ttpp15","t_ttpp15_ms"])
    results[f"lam{lam}"] = dict(rows=rows, summary=s)
    print(f"exact lam={lam}: fast {s['cs_fast'][0]:.4f}±{s['cs_fast'][1]:.4f} @{s['t_fast_ms'][0]:.2f}ms | "
          f"ttpp15 {s.get('cs_ttpp15',(float('nan'),0))[0]:.4f}±{s.get('cs_ttpp15',(0,0))[1]:.4f} @{s.get('t_ttpp15_ms',(float('nan'),0))[0]:.1f}ms", flush=True)
json.dump(results, open("runs/eval_sfa_trainkernel.json","w"), indent=2)
