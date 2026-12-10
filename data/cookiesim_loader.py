"""CookieSimSlim data loader: 16-angle x 128-energy single-shot spectrograms."""
import os
import glob
import numpy as np
import h5py
import torch


def load_cookiesim_h5(folder="/home/ubuntu/repos/attoformer/data/cookiesim_h5", max_shots=None):
    """Load all shots: returns Ximgs (N,16,128) counts, Ypdfs (N,16,128)."""
    files = sorted(glob.glob(os.path.join(folder, "*.h5")))
    Xs, Ys = [], []
    for fp in files:
        with h5py.File(fp, "r") as f:
            for k in f.keys():
                g = f[k]
                if "Ximg" in g and "Ypdf" in g:
                    Xs.append(np.array(g["Ximg"]))
                    Ys.append(np.array(g["Ypdf"]))
    X = np.stack(Xs)[:max_shots]
    Y = np.stack(Ys)[:max_shots]
    return torch.tensor(X).float(), torch.tensor(Y).float()


def angular_to_points(S, n_pts=None, dead_channels=(), seed=None):
    """Convert (16,128) angular spectrogram to point cloud; drop dead channels.
    coords: (angle_norm, energy_norm) in [-1,1]; values normalized."""
    Na, Ne = S.shape
    dev = S.device
    an = torch.linspace(-1, 1, Na, device=dev)
    en = torch.linspace(-1, 1, Ne, device=dev)
    AA, EE = torch.meshgrid(an, en, indexing="ij")
    coords = torch.stack([AA, EE], -1).reshape(-1, 2)
    vals = (S / S.max().clamp_min(1e-12)).reshape(-1, 1)
    keep = torch.ones(coords.shape[0], dtype=torch.bool, device=dev)
    for ch in dead_channels:
        keep &= (coords[:, 0] != an[ch])
    sel = torch.nonzero(keep).flatten()
    if n_pts is not None and sel.numel() > n_pts:
        g = torch.Generator(device=dev).manual_seed(seed or 0)
        perm = torch.randperm(sel.numel(), generator=g, device=dev)[:n_pts]
        sel = sel[perm]
    coords = coords[sel]
    vals = vals[sel]
    mask = torch.ones(coords.shape[0], dtype=torch.bool, device=dev)
    if n_pts is not None and coords.shape[0] < n_pts:
        pad = n_pts - coords.shape[0]
        coords = torch.cat([coords, torch.zeros(pad, 2, device=dev)], 0)
        vals = torch.cat([vals, torch.zeros(pad, 1, device=dev)], 0)
        mask = torch.cat([mask, torch.zeros(pad, dtype=torch.bool, device=dev)], 0)
    return coords.unsqueeze(0), vals.unsqueeze(0), mask.unsqueeze(0)
