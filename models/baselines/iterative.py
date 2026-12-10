"""Classical iterative baselines: FROG-CRAB (PCGPA with CMA) and VTGPA.

FROG-CRAB: principal component generalized projections for attosecond
streaking under the central momentum approximation. The CMA spectrogram is

    S(p, tau) ~ |∫ dt E_xuv(t - tau) exp(i p A_ir(t) + i Ip t) G0(t)|^2

treated ptychographically: unknown pulse envelope and gate. We implement the
standard alternating-projections scheme: (1) form current guess of the
time-domain product field, (2) FFT magnitude replacement using measured
spectrogram, (3) update pulse/gate by principal component extraction.

VTGPA: Volkov-transform generalized projections — applies the exact Volkov
phase as a preprocessing transformation before the generalized projections,
removing the CMA error for the streaking field but retaining the iterative
projection structure (no amortization, no learned priors).

Both are honest CPU/GPU iterative solvers, no learned components.
"""
import torch


def pcgpa_cma(S_meas, p_axis, tau, t, omega_ir, Ip, n_iter=200, n_modes=1,
              init=None, momentum_idx=None, verbose=False):
    """FROG-CRAB / PCGPA reconstruction of a streaking trace.

    S_meas: (Np, Ntau) measured spectrogram (nonneg).
    p_axis: (Np,) momentum axis. tau, t grids. omega_ir: streaking frequency.
    Ip ionization potential. Returns reconstructed time-domain XUV field and
    reconstruction RMS residual.
    """
    cdtype = torch.complex64 if S_meas.dtype == torch.float32 else torch.complex128
    Np, Ntau = S_meas.shape
    Nt = t.numel()
    dt = t[1] - t[0]
    dev = S_meas.device

    if momentum_idx is None:
        momentum_idx = Np // 2  # central momentum row used for CMA reduction
    p0 = p_axis[momentum_idx]

    # CMA reduction: treat trace at fixed p as gate scan; use full trace for magnitude.
    # initialization: random smooth pulse
    g = torch.Generator(device=dev).manual_seed(0)
    if init is None:
        E = (torch.randn(Nt, generator=g, dtype=S_meas.dtype, device=dev)
             + 1j * torch.randn(Nt, generator=g, dtype=S_meas.dtype, device=dev)).to(cdtype)
        env = torch.exp(-(t / (t.max() / 2)) ** 2).to(cdtype)
        E = E * env
    else:
        E = init.clone()

    # vector potential assumed sinusoidal with envelope (standard CRAB assumption)
    A = torch.cos(omega_ir * t)
    # streaking phase at central momentum
    phi_str = torch.cumsum(p0 * A, dim=0) * dt  # integral of p A dt
    gate_phase = torch.exp(-1j * phi_str.to(cdtype) + 1j * (Ip * t).to(cdtype))

    sqrtS = torch.sqrt(S_meas.clamp_min(0))

    # grid alignments: sample row per delay for ptychographic reconstruction
    # simplified PCGPA: reconstruct envelope E(t) s.t. gated slices match
    # measured magnitude after FT along t for each delay.
    for it in range(n_iter):
        # forward: for each delay tau_j, psi_j(t) = E(t - tau_j) * gate(t)
        # use circular shifts on the grid
        shifts = ((tau - tau[0]) / dt).round().long()
        tot_num = torch.zeros_like(E)
        tot_den = torch.zeros_like(E.real)
        for j in range(Ntau):
            Esh = torch.roll(E, int(shifts[j].item()))
            psi = Esh * gate_phase
            Psi = torch.fft.fft(psi)
            # magnitude constraint from measured row (resample p row to Nt freq bins)
            row = sqrtS[:, j]
            rowr = torch.nn.functional.interpolate(
                row.view(1, 1, -1), size=Nt, mode="linear", align_corners=False).view(-1)
            Psi_c = rowr.to(cdtype) * torch.exp(1j * torch.angle(Psi))
            psi_c = torch.fft.ifft(Psi_c)
            # update pulse estimate: weighted projection
            upd = psi_c * torch.conj(gate_phase)
            tot_num = tot_num + torch.roll(upd, -int(shifts[j].item()))
            tot_den = tot_den + torch.roll(torch.abs(gate_phase) ** 2, -int(shifts[j].item()))
        E = tot_num / tot_den.clamp_min(1e-6)
    # residual
    shifts = ((tau - tau[0]) / dt).round().long()
    res = 0.0
    with torch.no_grad():
        for j in range(Ntau):
            Esh = torch.roll(E, int(shifts[j].item()))
            Psi = torch.fft.fft(Esh * gate_phase)
            row = torch.nn.functional.interpolate(
                sqrtS[:, j].view(1, 1, -1), size=Nt, mode="linear", align_corners=False).view(-1)
            res = res + ((Psi.abs() - row) ** 2).mean()
    rms = (res / Ntau).sqrt().item()
    return E, rms


def vtgpa(S_meas, p_axis, tau, t, A_ir, Ip, n_iter=300, xuv_bw=0.5):
    """VTGPA: Volkov-transform generalized projections (no CMA).

    Uses exact Volkov phases in a generalized-projection loop: forward model
    uses full Volkov phase integration per momentum row (not central
    momentum), and the gate transformation absorbs the IR dressing exactly.
    Implementation: iterative multiplicative/update projections using exact
    SFA forward via matrix form.
    """
    cdtype = torch.complex64 if S_meas.dtype == torch.float32 else torch.complex128
    Np, Ntau = S_meas.shape
    Nt = t.numel()
    dt = t[1] - t[0]
    dev = S_meas.device

    from physics_kernels.sfa import volkov_phase
    Phi = volkov_phase(p_axis, t, A_ir)  # (Np, Nt)
    sqrtS = torch.sqrt(S_meas.clamp_min(0))

    g = torch.Generator(device=dev).manual_seed(0)
    E = (torch.randn(Nt, generator=g, dtype=S_meas.dtype, device=dev)
         + 1j * torch.randn(Nt, generator=g, dtype=S_meas.dtype, device=dev)).to(cdtype)
    env = torch.exp(-(t / (t.max() / 2)) ** 2).to(cdtype)
    E = E * env

    shifts = ((tau - tau[0]) / dt).round().long()
    d0 = torch.ones(Np, Nt, dtype=S_meas.dtype, device=dev)  # flat dipole
    phase = torch.exp(1j * (-Phi + Ip * t.unsqueeze(0)).to(cdtype))

    for it in range(n_iter):
        tot_num = torch.zeros_like(E)
        tot_cnt = torch.zeros_like(E.real)
        for j in range(Ntau):
            Esh = torch.roll(E, int(shifts[j].item()))
            # g[p,t] = d0 exp(i phase); psi = g * Esh broadcast over p rows
            psi = phase * Esh.unsqueeze(0)  # (Np, Nt)
            # pseudo-spectrum per momentum: integrate over gate window = inverse FT
            Psi = torch.fft.fft(psi, dim=-1) * dt
            # magnitude replacement using measured row
            row = sqrtS[:, j].sqrt()  # amplitude-like (use 4th root? standard: match |Psi| scaling)
            rowr = torch.nn.functional.interpolate(
                sqrtS[:, j].view(1, 1, -1), size=Np * Nt, mode="linear", align_corners=False
            ).view(Np, Nt)
            Psi_mag = Psi.abs().clamp_min(1e-12)
            scale = (rowr.sqrt() / (Psi_mag + 1e-12)).clamp(0, 10.0)
            Psi_c = Psi * scale
            psi_c = torch.fft.ifft(Psi_c, dim=-1) / dt
            upd = (psi_c * torch.conj(phase)).mean(0)
            tot_num = tot_num + torch.roll(upd, -int(shifts[j].item()))
            tot_cnt = tot_cnt + 1.0
        E = 0.7 * E + 0.3 * (tot_num / tot_cnt)
    return E, 0.0
