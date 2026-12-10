"""Phase 3 evaluation driver for Kernel A: fast+TTPP vs baselines."""
import sys, time, json, torch
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import SFAStreakingGenerator
from experiments.evaluate import load_model, eval_sfa_benchmark, summarize

DEV="cuda"
model, cfg = load_model("runs/af_sfa_s0")
gen = SFAStreakingGenerator(device=DEV, dtype=torch.float32, seed=999)
results = {}
for lam in [5, 10, 20, 100]:
    rows = eval_sfa_benchmark(model, gen, n_test=16, lam=lam, seed=1000+lam, ttpp_steps=(15,), test_kernel=True)
    s = summarize(rows, ["cs_fast","t_fast_ms","cs_ttpp15","t_ttpp15_ms","amp_rmse_fast"])
    results[f"lam{lam}"] = dict(rows=rows, summary=s)
    print(f"lam={lam}: fast cosim {s['cs_fast'][0]:.4f}±{s['cs_fast'][1]:.4f} @{s['t_fast_ms'][0]:.2f}ms | "
          f"ttpp15 cosim {s.get('cs_ttpp15',(float('nan'),0))[0]:.4f}±{s.get('cs_ttpp15',(0,0))[1]:.4f} @{s.get('t_ttpp15_ms',(float('nan'),0))[0]:.1f}ms", flush=True)
json.dump(results, open("runs/eval_sfa_s0.json","w"), indent=2)
print("done")
