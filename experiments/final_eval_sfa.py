"""Final Kernel-A evaluation battery: lambda sweep, scale robustness, latency,
SSD baseline comparison on identical traces. Produces runs/final_sfa.json."""
import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import SFAStreakingGenerator
from experiments.evaluate import load_model, fast_infer, ttpp_refine, eval_sfa_benchmark, summarize
from eval.gauge_align import align_freq_fields, field_cosine_similarity

DEV = "cuda"

def run_all(ckpt_dir, out="runs/final_sfa.json", n_test=8):
    model, cfg = load_model(ckpt_dir)
    gen = SFAStreakingGenerator(device=DEV, dtype=torch.float32, seed=999)
    results = {}
    for lam in [5, 100]:
        for scale in [1.0, 3.0]:
            rows = eval_sfa_benchmark(model, gen, n_test=n_test, lam=lam, seed=777,
                                      ttpp_steps=(20,), test_kernel=True, scale_s=scale)
            keys = ["cs_fast", "cs_ttpp20", "t_fast_ms", "t_ttpp20_ms"]
            summ = summarize(rows, keys)
            results[f"lam{lam}_s{scale}"] = dict(rows=rows, summary=summ)
            print(f"lam{lam} s{scale}: fast {summ['cs_fast'][0]:.4f}±{summ['cs_fast'][1]:.4f} "
                  f"ttpp {summ['cs_ttpp20'][0]:.4f}±{summ['cs_ttpp20'][1]:.4f} "
                  f"tfast {summ['t_fast_ms'][0]:.2f}ms tttpp {summ['t_ttpp20_ms'][0]:.1f}ms", flush=True)
    json.dump(results, open(out, "w"), indent=2, default=float)
    return results

if __name__ == "__main__":
    run_all(sys.argv[1] if len(sys.argv) > 1 else "runs/af_sfa_v2_s0",
            n_test=int(os.environ.get("NTEST", "8")))
