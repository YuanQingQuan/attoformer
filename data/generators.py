"""Tier-3 high-fidelity physics data generators.

Strictly decoupled train/test kernels (anti-inverse-crime):
  - `train` kernel: exact hydrogenic SFA, ideal detectors, no systematics.
  - `test` kernel: adds spectrometer IRF broadening, focal/volume averaging
    over the streaking intensity distribution, energy-dependent dipole
    deviation, dark-count background, dead pixel rows/columns.

Generator A: exact SFA attosecond streaking (SSD-style benchmarks:
             Poisson lambda in {5,10,20,100}, 0.5% satellites, OOD delay
             sampling scaling s in {0.5,1.5,2.0,3.0}).
Generator B: 100-180 eV complex-gate AO-FROG (Xia et al. OE 2026 params:
             2.26 um driver, Ar short trajectories, chirp 3000-7000 as^2,
             pulse ~295-300 as, FTL ~57 as).

All physical quantities in atomic units internally.
"""
import torch
import numpy as np

from physics_kernels.units import EV_PER_HARTREE, AS_PER_AU_TIME, photon_energy_au_wl_nm
from physics_kernels.sfa import sfa_streaking_trace, hydrogenic_dipole, convolve_irf_energy


# ---------------------------------------------------------------------------
# field construction helpers
# ---------------------------------------------------------------------------

def gaussian_envelope_freq(omega, sigma_w, chirp_gdd=0.0, phase0=0.0, t0=0.0):
    """Complex Gaussian spectrum exp(-w^2/2sigma^2) exp(i (gdd w^2/2 + phi0 + w t0))."""
    amp = torch.exp(-0.5 * (omega / sigma_w) ** 2)
    ph = 0.5 * chirp_gdd * omega ** 2 + phase0 + omega * t0
    return amp * torch.exp(1j * ph)



def compact_support_mask(t, omega):
    """Super-Gaussian time window enforcing compact support within one
    frequency-grid periodicity copy (2pi/dw). Physical attosecond pulses are
    compactly supported; this removes discrete-FT replication artifacts."""
    dw = omega[1] - omega[0]
    tcopy = 2.0 * float(torch.pi) / float(dw)
    tm = 0.45 * tcopy
    return torch.exp(-(t / tm) ** 8)


def freq_to_time(E_freq, omega, t):
    """Fourier-transform frequency-domain envelope to time domain envelope.

    E(t) = sum_w E(w) exp(i w t) dw / sqrt(2pi)-ish; discrete sum.
    omega, t uniform grids. Returns complex envelope on t.
    """
    dw = omega[1] - omega[0]
    W = torch.exp(1j * torch.outer(t, omega).to(torch.complex64 if E_freq.dtype == torch.complex64 else torch.complex128))
    return torch.matmul(W, E_freq) * dw / (2.0 * torch.pi)


def time_to_freq(E_t, omega, t):
    dt = t[1] - t[0]
    W = torch.exp(-1j * torch.outer(omega, t).to(E_t.dtype))
    return torch.matmul(W, E_t) * dt


# ---------------------------------------------------------------------------
# Generator A: exact SFA streaking
# ---------------------------------------------------------------------------

class SFAStreakingGenerator:
    """Batched random streaking-trace synthesizer.

    Physical setup: isolated attosecond XUV pulse (central photon energy
    60-120 eV, duration 100-600 as, random GDD chirp up to +/-5000 as^2,
    optional 0.5%-intensity satellite pulses), few-cycle IR streaking field
    (800 nm default, random CEP), target He (Ip 24.6 eV) or Ne (21.6 eV) or H.
    """

    def __init__(self, device="cpu", dtype=torch.float32, seed=0,
                 Nt=1664, Ntau=128, Ne=128,
                 t_window_fs=40.0, tau_window_fs=30.0, e_window=(0.0, 120.0)):
        self.device = device
        self.dtype = dtype
        self.cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.Nt, self.Ntau, self.Ne = Nt, Ntau, Ne
        # time grid in a.u.; 1 fs = 41.341 a.u.
        FS_AU = 41.3413745758
        self.t = torch.linspace(-t_window_fs / 2 * FS_AU, t_window_fs / 2 * FS_AU, Nt, dtype=dtype)
        self.tau_base = torch.linspace(-tau_window_fs / 2 * FS_AU, tau_window_fs / 2 * FS_AU, Ntau, dtype=dtype)
        self.E_axis = torch.linspace(e_window[0], e_window[1], Ne, dtype=dtype) / EV_PER_HARTREE  # a.u.
        self.p = torch.sqrt(2.0 * self.E_axis.clamp_min(1e-9))

    def _rand(self, lo, hi, size=()):
        return (torch.rand(size, generator=self.rng) * (hi - lo) + lo)

    def sample_xuv(self, with_satellite=False):
        """Random IAP complex frequency-domain field (on axis around carrier)."""
        # central photon 60-120 eV; bandwidth supporting 100-600 as
        dur_as = float(self._rand(100, 600))
        sigma_t = dur_as / 2.355 / AS_PER_AU_TIME  # a.u.
        sigma_w = 1.0 / sigma_t
        gdd = float(self._rand(-5000, 5000)) / AS_PER_AU_TIME ** 2  # as^2 -> a.u.
        phi0 = float(self._rand(0, 2 * np.pi))
        # fixed frequency axis: covers bandwidths down to ~100 as pulses
        nfreq = 256
        omega = torch.linspace(-2.0, 2.0, nfreq, dtype=self.dtype)
        E = gaussian_envelope_freq(omega, sigma_w, chirp_gdd=gdd, phase0=phi0)
        meta = dict(duration_as=dur_as, gdd_as2=gdd * AS_PER_AU_TIME ** 2, phi0=phi0,
                    omega=omega, sigma_w=sigma_w)
        if with_satellite:
            # 0.5% intensity satellite at random offset +/- 2-8 fs
            dt_as = float(self._rand(1500, 4000)) * float(torch.randint(0, 2, (1,), generator=self.rng).item() * 2 - 1)
            E = E + 0.0707 * gaussian_envelope_freq(omega, sigma_w, phase0=float(self._rand(0, 2 * np.pi)), t0=dt_as / AS_PER_AU_TIME)
            meta["satellite_offset_as"] = dt_as
        return E, omega, meta

    def sample_ir(self, wl_nm=800.0, n_cycles=None):
        """Few-cycle IR vector potential on time grid."""
        om = photon_energy_au_wl_nm(wl_nm)
        Tcyc = 2 * np.pi / om
        if n_cycles is None:
            n_cycles = float(self._rand(2, 6))
        cep = float(self._rand(0, 2 * np.pi))
        A0 = float(self._rand(0.02, 0.12))
        env = torch.exp(-(self.t / (n_cycles * Tcyc / 1.7)) ** 2)
        A = A0 * env * torch.cos(om * self.t + cep)
        return A, dict(wl_nm=wl_nm, cep=cep, A0=A0, omega=om)

    def forward_train(self, E_freq, omega, A, Ip, tau=None):
        """Train-kernel forward: exact SFA, ideal detector."""
        E_t = freq_to_time(E_freq, omega, self.t) * compact_support_mask(self.t, omega).to(E_freq.device)
        # normalize to unit peak intensity for stable scaling
        E_t = E_t / E_t.abs().max().clamp_min(1e-30)
        tau = self.tau_base if tau is None else tau
        S = sfa_streaking_trace(E_t.to(self.cdtype), self.t, self.p, tau, A, Ip)
        return S, E_t

    def forward_test(self, E_freq, omega, A, Ip, tau=None,
                     irf_sigma_eV=1.5, n_focal=3, dark=1e-3, dead_frac=0.02,
                     dipole_dev=0.15):
        """High-fidelity test kernel with unmodeled systematics:
        focal/volume averaging (average of traces at scaled streaking
        amplitudes), IRF broadening, energy-dependent dipole deviation,
        dark counts, dead pixels."""
        tau = self.tau_base if tau is None else tau
        E_t = freq_to_time(E_freq, omega, self.t) * compact_support_mask(self.t, omega).to(E_freq.device)
        E_t = E_t / E_t.abs().max().clamp_min(1e-30)

        # random dipole deviation: multiplicative smooth random energy response
        gdev = torch.randn(self.p.numel(), generator=self.rng, dtype=self.dtype)
        k = torch.fft.ifft(torch.fft.fft(gdev) * torch.exp(-(torch.arange(self.p.numel()) / 6.0) ** 2)).real
        dev = 1.0 + dipole_dev * k / k.abs().max().clamp_min(1e-12)

        def d_eff_fn(kk):
            base = hydrogenic_dipole(kk)
            # apply deviation as function of asymptotic momentum magnitude
            idx = ((kk - self.p[0]) / (self.p[1] - self.p[0])).round().long().clamp(0, self.p.numel() - 1)
            return base * dev[idx]

        # focal volume average: intensities scaled by r^2 weighting
        scales = torch.linspace(0.4, 1.0, n_focal)
        wts = scales ** 2
        wts = wts / wts.sum()
        S_acc = torch.zeros(self.p.numel(), tau.numel(), dtype=self.dtype)
        for s, w in zip(scales, wts):
            S_acc = S_acc + w * sfa_streaking_trace(E_t.to(self.cdtype), self.t, self.p, tau, s * A, Ip, d_eff_fn)

        # IRF convolution
        sigmaE = irf_sigma_eV / EV_PER_HARTREE
        S = convolve_irf_energy(S_acc, self.E_axis, torch.tensor(sigmaE, dtype=self.dtype), background=0.0)
        # dark counts + dead pixels
        S = S + dark * S.max()
        dead = (torch.rand(S.shape, generator=self.rng) < dead_frac)
        S = torch.where(dead, torch.zeros_like(S), S)
        return S, E_t

    def add_poisson_noise(self, S, lam):
        """Scale so peak-mean photon count is lam per pixel, then Poisson sample."""
        scale = lam / S.mean().clamp_min(1e-30)
        counts = torch.poisson(S * scale)
        return counts / scale, scale


# ---------------------------------------------------------------------------
# Generator B: complex-gate AO-FROG (100-180 eV)
# ---------------------------------------------------------------------------

class AOFrogGenerator:
    """Xia et al. (OE 2026) ultra-broadband complex-gate AO-FROG synthesizer.

    100-180 eV IAP (~295-300 as, FTL ~57 as), positive attosecond chirp
    3000-7000 as^2, 2.26 um driver, complex gate G = [1+alpha] exp(i sigma)
    with coupled amplitude/phase modulation.
    """

    def __init__(self, device="cpu", dtype=torch.float32, seed=0,
                 Nt=512, Ntau=128, Nw=256,
                 t_window_fs=13.0, tau_window_fs=20.0):
        self.device = device
        self.dtype = dtype
        self.cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        FS_AU = 41.3413745758
        self.t = torch.linspace(-t_window_fs / 2 * FS_AU, t_window_fs / 2 * FS_AU, Nt, dtype=dtype)
        self.tau_base = torch.linspace(-tau_window_fs / 2 * FS_AU, tau_window_fs / 2 * FS_AU, Ntau, dtype=dtype)
        # frequency axis spanning 100-180 eV around central ~140 eV
        w_lo = 100.0 / EV_PER_HARTREE
        w_hi = 180.0 / EV_PER_HARTREE
        w_c = 0.5 * (w_lo + w_hi)
        # DFT-consistent frequency axis: exact Fourier dual of the time grid,
        # so matrix FT pairs are exact unitary inverses (no aliasing copies,
        # no least-squares error). Center Nw bins of the Nt-point DFT grid.
        Nt_eff = self.t.numel()
        dt = float(self.t[1] - self.t[0])
        dw_dft = 2.0 * float(np.pi) / (Nt_eff * dt)
        n0 = Nt_eff // 2
        idx = torch.arange(-Nw // 2, Nw // 2, dtype=dtype)
        self.omega = idx * dw_dft  # relative angular freq, DFT-aligned
        self.dw_dft = dw_dft
        # span note: Nw*dw ~ 2.9 au covers the 100-180 eV band
        self.w_c = w_c

    def _rand(self, lo, hi, size=()):
        return (torch.rand(size, generator=self.rng) * (hi - lo) + lo)

    def sample_xuv(self):
        """Chirped IAP: ~300 as with positive chirp 3000-7000 as^2, FTL ~57 as."""
        # FTL 57 as -> sigma_w broad; chirped duration ~295-300 as
        ftl_as = 57.0
        sigma_t_ftl = ftl_as / 2.355 / AS_PER_AU_TIME
        sigma_w = 1.0 / sigma_t_ftl
        chirp = float(self._rand(3000, 7000)) / AS_PER_AU_TIME ** 2
        phi0 = float(self._rand(0, 2 * np.pi))
        E = gaussian_envelope_freq(self.omega, sigma_w, chirp_gdd=chirp, phase0=phi0)
        # chirped Gaussian FWHM: tau = tau0 sqrt(1 + (4 ln2 GDD / tau0^2)^2)
        tau0 = ftl_as / AS_PER_AU_TIME
        stretch = float(np.sqrt(1.0 + (4.0 * np.log(2) * chirp / tau0 ** 2) ** 2))
        dur_as = ftl_as * stretch
        meta = dict(chirp_as2=chirp * AS_PER_AU_TIME ** 2, ftl_as=ftl_as,
                    duration_as=dur_as, phi0=phi0)
        return E, self.omega, meta

    def sample_gate(self, wl_nm=2260.0):
        """Complex gate from the weak 2.26 um perturbing driver (short-trajectory Ar)."""
        from physics_kernels.ao_frog import gate_from_ir
        om = photon_energy_au_wl_nm(wl_nm)
        Tcyc = 2 * np.pi / om
        cep = float(self._rand(0, 2 * np.pi))
        A0 = float(self._rand(0.05, 0.15))
        n_cycles = float(self._rand(3, 6))
        env = torch.exp(-(self.t / (n_cycles * Tcyc / 1.7)) ** 2)
        A = A0 * env * torch.cos(om * self.t + cep)
        # coupled gate: amplitude modulation strength 5-15%
        amp_strength = float(self._rand(0.05, 0.15))
        alpha, sigma = gate_from_ir(self.t, self.tau_base, A, streak_strength=1.0,
                                    amp_strength=amp_strength)
        return alpha, sigma, dict(wl_nm=wl_nm, cep=cep, A0=A0, amp_strength=amp_strength, omega=om)

    def forward(self, E_freq, omega, alpha, sigma, tau=None, irf_sigma_eV=0.0):
        from physics_kernels.ao_frog import ao_frog_trace
        tau = self.tau_base if tau is None else tau
        E_t = freq_to_time(E_freq, omega, self.t) * compact_support_mask(self.t, omega).to(E_freq.device)
        E_t = E_t / E_t.abs().max().clamp_min(1e-30)
        S = ao_frog_trace(E_t.to(self.cdtype), self.t, omega, tau, alpha, sigma)
        if irf_sigma_eV > 0:
            sig = irf_sigma_eV / EV_PER_HARTREE
            dw = omega[1] - omega[0]
            krad = max(1, int(4 * sig / float(dw)) + 1)
            dk = torch.arange(-krad, krad + 1, dtype=self.dtype) * dw
            k1d = torch.exp(-0.5 * (dk / sig) ** 2)
            k1d = k1d / k1d.sum()
            x = S.transpose(0, 1).unsqueeze(1)
            xp = torch.nn.functional.pad(x, (krad, krad), mode="reflect")
            S = torch.nn.functional.conv1d(xp, k1d.reshape(1, 1, -1)).squeeze(1).transpose(0, 1)
        return S, E_t
