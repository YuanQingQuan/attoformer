"""Zenodo 22098834 real-data extraction pipeline.

The record provides matplotlib-rendered VMI momentum-frame PNGs (magma_r-ish
colormap, axes, colorbar, red delay title) for He and Ne streaking series
(121 frames each, 800x800). Raw detector counts are not distributed, so we
invert the colormap back to scalar intensity and rebin into polar (E, tau)
streaking spectra. This reverse-engineering introduces systematics beyond the
physics kernels — exactly the real-data stress test the spec calls for.

Pipeline per frame:
  1. crop axes panel (detected black frame lines)
  2. invert colormap to scalar counts via nearest-neighbor RGB lookup
  3. map pixel -> momentum coordinates (x: [-2,2], y: [-3,3] a.u. from ticks)
  4. polar rebin around momentum origin; radius -> energy E = p^2/2
  5. angular-integrated and angle-resolved spectra S(E, tau)
"""
import os
import numpy as np
from PIL import Image
import matplotlib.cm as cm

AXES_BOX = (229, 96, 639, 712)  # x0, y0, x1, y1 measured on the PNG series
X_RANGE = (-2.0, 2.0)
Y_RANGE = (-3.0, 3.0)


def invert_colormap(rgb, cmap_name="magma_r", n=512):
    """Invert matplotlib colormap by nearest RGB lookup, GPU-accelerated."""
    import torch
    lut = (cm.get_cmap(cmap_name, n)(np.linspace(0, 1, n))[:, :3] * 255)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    flat = torch.tensor(rgb.reshape(-1, 3), dtype=torch.float32, device=dev)
    lut32 = torch.tensor(lut, dtype=torch.float32, device=dev)
    out = torch.empty(flat.shape[0], dtype=torch.float32, device=dev)
    err = torch.empty(flat.shape[0], dtype=torch.float32, device=dev)
    for i in range(0, flat.shape[0], 200000):
        chunk = flat[i:i + 200000]
        d = torch.cdist(chunk, lut32)
        idx = d.argmin(1)
        out[i:i + len(chunk)] = idx.float() / (n - 1)
        err[i:i + len(chunk)] = d[torch.arange(len(chunk), device=dev), idx]
    return out.cpu().numpy().reshape(rgb.shape[:2]), err.cpu().numpy().reshape(rgb.shape[:2])


def load_frame(path):
    im = np.array(Image.open(path).convert("RGB")).astype(np.float32)
    x0, y0, x1, y1 = AXES_BOX
    panel = im[y0:y1 + 1, x0:x1 + 1]
    return panel


def frame_to_polar(panel, n_r=128, n_th=64, r_max=2.2, center=None, invert=True):
    """Rebin panel to polar coords around momentum origin.
    Returns (r_bin_centers, th_bin_centers, polar array (n_th, n_r)).
    Panel axes: x in [-2,2] (columns), y in [-3,3] (rows, inverted).
    """
    H, W = panel.shape[:2]
    if invert:
        val, err = invert_colormap((panel).astype(np.uint8))
    else:
        val = panel.mean(-1) / 255.0
    # pixel coordinates of data positions
    xs = X_RANGE[0] + (np.arange(W) + 0.5) / W * (X_RANGE[1] - X_RANGE[0])
    ys = Y_RANGE[1] - (np.arange(H) + 0.5) / H * (Y_RANGE[1] - Y_RANGE[0])
    XX, YY = np.meshgrid(xs, ys)
    if center is None:
        center = (0.0, 0.0)
    RR = np.sqrt((XX - center[0]) ** 2 + (YY - center[1]) ** 2)
    TH = np.arctan2(YY - center[1], XX - center[0])
    r_edges = np.linspace(0, r_max, n_r + 1)
    th_edges = np.linspace(-np.pi, np.pi, n_th + 1)
    polar = np.zeros((n_th, n_r), dtype=np.float64)
    cnt = np.zeros((n_th, n_r), dtype=np.float64)
    ith = np.clip(np.digitize(TH.ravel(), th_edges) - 1, 0, n_th - 1)
    ir = np.clip(np.digitize(RR.ravel(), r_edges) - 1, 0, n_r - 1)
    valid = RR.ravel() <= r_max
    np.add.at(polar, (ith[valid], ir[valid]), val.ravel()[valid])
    np.add.at(cnt, (ith[valid], ir[valid]), 1.0)
    polar = polar / np.maximum(cnt, 1.0)
    r_centers = 0.5 * (r_edges[1:] + r_edges[:-1])
    th_centers = 0.5 * (th_edges[1:] + th_edges[:-1])
    return r_centers, th_centers, polar


def extract_series(folder, out_path, n_r=128, n_th=64):
    """Extract full delay series into S(E, tau) plus angle-resolved cube."""
    fs = sorted(f for f in os.listdir(folder) if f.endswith(".png"))
    frames = []
    for f in fs:
        panel = load_frame(os.path.join(folder, f))
        r, th, polar = frame_to_polar(panel, n_r=n_r, n_th=n_th)
        frames.append(polar.astype(np.float32))
    cube = np.stack(frames, axis=0)  # (ntau, nth, nr)
    E = r ** 2 / 2 * 27.211386245988  # eV
    np.savez(out_path, cube=cube, r=r, theta=th, E_eV=E, files=fs)
    return cube, r, th, E
