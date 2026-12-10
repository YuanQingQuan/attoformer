"""AttoFormer Kernel-B training: complex-gate AO-FROG inversion."""
import os, sys, time, json, torch
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from data.generators import AOFrogGenerator, freq_to_time
from models.attoformer import AttoFormer, count_params
from physics_kernels.ao_frog import ao_frog_trace
from physics_kernels.losses import poisson_nll, marginal_loss, tv_smoothness
from eval.gauge_align import align_freq_fields, field_cosine_similarity
from experiments.train_attoformer import spectrogram_to_points, add_noise

DEV = "cuda"
DTYPE = torch.float32
CDTYPE = torch.complex64

def gen_pool(n, seed):
    gen = AOFrogGenerator(device=DEV, dtype=DTYPE, seed=seed)
    pool = []
    for i in range(n):
        E, omega, meta = gen.sample_xuv()
        alpha, sigma, gm = gen.sample_gate()
        S, E_t = gen.forward(E, omega, alpha, sigma)
        pool.append(dict(S=S.to(DEV), E_freq=E.to(DEV), omega=omega.to(DEV),
                         alpha=alpha.to(DEV), sigma=sigma.to(DEV), meta=meta, gm=gm))
    return pool, gen

def train(config):
    torch.manual_seed(config["seed"])
    outdir = config["outdir"]; os.makedirs(outdir, exist_ok=True)
    print("generating pools...", flush=True)
    train_pool, gen = gen_pool(config["n_train"], config["seed"]*1000+11)
    val_pool, _ = gen_pool(config["n_val"], config["seed"]*1000+7011)
    t = gen.t.to(DEV); tau = gen.tau_base.to(DEV)
    omega_ref = train_pool[0]["omega"].to(DEV)
    nfreq = omega_ref.numel()

    model = AttoFormer(dim=config["dim"], n_latents=config["n_latents"],
                       n_layers=config["n_layers"], n_out_freq=nfreq).to(DEV)
    print(f"params: {count_params(model)/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config["epochs"])
    log=[]
    for ep in range(config["epochs"]):
        model.train()
        ep_loss=0; nb=0
        idxs = torch.randperm(len(train_pool))[:config["batches_per_epoch"]*config["batch"]]
        for bi in range(config["batches_per_epoch"]):
            batch_idx = idxs[bi*config["batch"]:(bi+1)*config["batch"]]
            coords_l, vals_l, masks_l, Snoisy_l = [],[],[],[]
            for i in batch_idx:
                smp = train_pool[int(i)]
                lam = float(torch.randint(10,200,(1,)).item())
                Sn = add_noise(smp["S"], lam)
                c,v,m = spectrogram_to_points(Sn, n_pts=config["n_pts"])
                coords_l.append(c); vals_l.append(v); masks_l.append(m); Snoisy_l.append(Sn)
            coords = torch.cat(coords_l,0).to(DEV); vals=torch.cat(vals_l,0).to(DEV); masks=torch.cat(masks_l,0).to(DEV)
            out = model(coords, vals, modality="aofrog_ri", mask=masks)
            loss_tot = torch.zeros((), device=DEV)
            for bi2 in range(len(batch_idx)):
                smp = train_pool[int(batch_idx[bi2])]
                E_pred = out["re"][bi2].to(CDTYPE) + 1j*out["im"][bi2].to(CDTYPE)
                E_t = freq_to_time(E_pred, omega_ref, t)
                E_t = E_t/E_t.abs().max().clamp_min(1e-12)
                S_pred = ao_frog_trace(E_t, t, omega_ref, tau, smp["alpha"], smp["sigma"])
                Sp = S_pred/S_pred.mean().clamp_min(1e-12)
                So = Snoisy_l[bi2]/Snoisy_l[bi2].mean().clamp_min(1e-12)
                lp = poisson_nll(So, Sp+1e-6)
                lm = marginal_loss(So, Sp)
                with torch.no_grad():
                    E_gt_al,_,_ = align_freq_fields(E_pred.detach(), smp["E_freq"].to(CDTYPE), omega_ref)
                lsup = ((E_pred - E_gt_al).abs()**2).mean()/(E_gt_al.abs()**2).mean().clamp_min(1e-12)
                loss_tot = loss_tot + config["l_pois"]*lp + config["l_marg"]*lm + config["l_sup"]*lsup + 1e-3*tv_smoothness(amp)
            loss = loss_tot/len(batch_idx)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss+=loss.item(); nb+=1
        sched.step()
        if ep % config["val_every"]==0 or ep==config["epochs"]-1:
            model.eval(); cs_l=[]
            with torch.no_grad():
                for smp in val_pool[:config["n_val_eval"]]:
                    Sn = add_noise(smp["S"], 50)
                    c,v,m = spectrogram_to_points(Sn, n_pts=config["n_pts"])
                    out = model(c.to(DEV), v.to(DEV), modality="aofrog_ri", mask=m.to(DEV))
                    E_pred = out["re"][0].to(CDTYPE) + 1j*out["im"][0].to(CDTYPE)
                    E_al,_,_ = align_freq_fields(E_pred, smp["E_freq"].to(CDTYPE), omega_ref)
                    cs_l.append(field_cosine_similarity(E_al, smp["E_freq"].to(CDTYPE)).item())
            print(f"ep {ep} loss {ep_loss/max(nb,1):.4f} val_cosim {np.mean(cs_l):.4f}", flush=True)
            log.append(dict(epoch=ep, loss=ep_loss/max(nb,1), val_cosim=float(np.mean(cs_l))))
            torch.save(dict(model=model.state_dict(), config=config), os.path.join(outdir,"ckpt_best.pt"))
    json.dump(log, open(os.path.join(outdir,"train_log.json"),"w"), indent=2)

DEFAULT = dict(seed=0, outdir="runs/af_aofrog_s0", n_train=1024, n_val=64, n_val_eval=16,
               batch=8, batches_per_epoch=40, epochs=120, val_every=10, lr=2e-3,
               dim=192, n_latents=128, n_layers=6, n_pts=2048,
               l_pois=1.0, l_marg=0.3, l_sup=5.0)

if __name__ == "__main__":
    cfg = DEFAULT.copy()
    if len(sys.argv)>1: cfg.update(json.loads(sys.argv[1]))
    t0=time.time(); train(cfg)
    print(f"walltime {(time.time()-t0)/60:.1f} min")
