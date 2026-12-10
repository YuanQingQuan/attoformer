"""SinBasis supervised baseline: train on fixed 128x128 synthetic streaking
spectrograms, purely supervised (no physics forward). Audit OOD behavior."""
import sys, time, json, torch
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import SFAStreakingGenerator
from models.baselines.sinbasis import SinBasisCNN, SinBasisViT
from experiments.train_attoformer import add_noise
from eval.gauge_align import align_freq_fields, field_cosine_similarity

DEV = "cuda"
torch.manual_seed(0)
variant = sys.argv[1] if len(sys.argv) > 1 else "cnn"
n_train = 1024
epochs = 60
lam = 20.0

gen = SFAStreakingGenerator(device=DEV, dtype=torch.float32, seed=7)
print("generating pool...", flush=True)
pool = []
from physics_kernels.sfa import sfa_streaking_trace_batch
from data.generators import freq_to_time as f2t, compact_support_mask
Es, As, oms = [], [], []
for i in range(n_train + 64):
    E, omega, meta = gen.sample_xuv()
    A, am = gen.sample_ir()
    Es.append(E); As.append(A); oms.append(omega)
for i0 in range(0, n_train + 64, 32):
    Eb = torch.stack(Es[i0:i0+32]).to(torch.complex64).to(DEV)
    Ab = torch.stack(As[i0:i0+32]).to(DEV)
    tt = gen.t.to(DEV)
    Et = torch.stack([f2t(Eb[j], oms[i0].to(DEV), tt) for j in range(Eb.shape[0])])
    Et = Et * compact_support_mask(tt, oms[i0].to(DEV)).unsqueeze(0)
    Et = Et / Et.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    Sb = sfa_streaking_trace_batch(Et, tt, gen.p.to(DEV), gen.tau_base.to(DEV), Ab, 24.6/27.211)
    for j in range(Eb.shape[0]):
        pool.append(dict(S=Sb[j], E_freq=Eb[j], omega=oms[i0].to(DEV)))
omega_ref = pool[0]["omega"]
amp_gt = torch.stack([s["E_freq"].abs() for s in pool])
ph_gt = torch.stack([torch.angle(s["E_freq"]) for s in pool])

def prep(S):
    Sn = S / S.max().clamp_min(1e-12)
    return torch.nn.functional.interpolate(Sn[None,None], size=(128,128), mode="bilinear", align_corners=False)

model = (SinBasisCNN(n_out=omega_ref.numel()) if variant=="cnn" else SinBasisViT(n_out=omega_ref.numel())).to(DEV)
print("params:", sum(p.numel() for p in model.parameters())/1e6, "M", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
lossf = torch.nn.MSELoss()

for ep in range(epochs):
    idx = torch.randperm(n_train)[:32*8]
    ep_l = 0; nb=0
    model.train()
    for bi in range(32):
        batch = idx[bi*8:(bi+1)*8]
        X = torch.cat([prep(add_noise(pool[int(i)]["S"], lam)) for i in batch],0)
        ya = torch.stack([amp_gt[int(i)] for i in batch]).float()
        yp = torch.stack([ph_gt[int(i)] for i in batch]).float()
        # normalize targets: amp normalized, phase supervised modulo gauge — use sin/cos insensitive loss
        out = model(X)
        la = lossf(out["amp"]/out["amp"].amax(1,keepdim=True), ya/ya.amax(1,keepdim=True))
        # gauge-fair phase supervision: align (phi0, t0) of prediction to the
        # target before penalizing phase error — identical protocol to
        # AttoFormer training, so the baseline is not artificially handicapped.
        lp = torch.zeros((), device=DEV)
        for k in range(out["amp"].shape[0]):
            E_p = out["amp"][k].to(torch.complex64)*torch.exp(1j*out["phase"][k].to(torch.complex64))
            E_g = ya[k].to(torch.complex64)*torch.exp(1j*yp[k].to(torch.complex64))
            with torch.no_grad():
                E_g_al,_,_ = align_freq_fields(E_p.detach(), E_g, omega_ref.to(DEV))
            lp = lp + ((E_p - E_g_al).abs()**2).mean()/(E_g_al.abs()**2).mean().clamp_min(1e-12)
        lp = lp/out["amp"].shape[0]
        loss = la + lp
        opt.zero_grad(); loss.backward(); opt.step()
        ep_l += loss.item(); nb+=1
    if ep % 10 == 0 or ep==epochs-1:
        model.eval()
        cs_l=[]
        with torch.no_grad():
            for s in pool[n_train:n_train+16]:
                X = prep(add_noise(s["S"], lam))
                out = model(X)
                E_pred = out["amp"][0].to(torch.complex64)*torch.exp(1j*out["phase"][0].to(torch.complex64))
                E_al,_,_ = align_freq_fields(E_pred, s["E_freq"], omega_ref)
                cs_l.append(field_cosine_similarity(E_al, s["E_freq"]).item())
        print(f"ep {ep} loss {ep_l/nb:.4f} val_cosim {np.mean(cs_l):.4f}", flush=True)

torch.save(dict(model=model.state_dict()), f"runs/sinbasis_{variant}.pt")
# audit: inference latency
X = prep(pool[0]["S"])
torch.cuda.synchronize(); t0=time.time()
with torch.no_grad():
    for _ in range(50): model(X)
torch.cuda.synchronize()
print(f"latency {(time.time()-t0)/50*1000:.2f} ms/trace", flush=True)
