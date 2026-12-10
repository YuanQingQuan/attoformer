"""Gradient verification for physics kernels (Phase 0 gate).

Uses torch.autograd.gradcheck in float64/complex128; production kernels run in
float32/complex64 but are dtype-agnostic. Gate: gradient error < 1e-5.
Also unit-tests the gauge-alignment function correctness.
"""
import sys
import torch

sys.path.insert(0, "/home/ubuntu/repos/attoformer")
from physics_kernels.sfa import sfa_streaking_trace, hydrogenic_dipole, convolve_irf_energy
from physics_kernels.ao_frog import ao_frog_trace, gate_from_coeffs
from physics_kernels.angular import angular_streaking_trace
from eval.gauge_align import align_freq_fields, field_cosine_similarity


def make_sfa_inputs(dtype=torch.float64, device="cpu", Nt=64, Np=8, Ntau=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    t = torch.linspace(-15, 15, Nt, dtype=dtype, device=device)
    p = torch.linspace(0.6, 1.8, Np, dtype=dtype, device=device)
    tau = torch.linspace(-4, 4, Ntau, dtype=dtype, device=device)
    w = 0.057  # ~800nm
    A = (0.05 * torch.cos(w * t) * torch.exp(-(t / 10.0) ** 2)).requires_grad_(True)
    re = torch.exp(-(t / 2.5) ** 2) * torch.cos(0.3 * t)
    im = torch.exp(-(t / 2.5) ** 2) * torch.sin(0.3 * t)
    re = re.requires_grad_(True)
    im = im.requires_grad_(True)
    Ip = torch.tensor(0.5, dtype=dtype, device=device)
    return t, p, tau, A, re, im, Ip, cdtype


def sfa_scalar_output(re, im, A, t, p, tau, Ip, cdtype):
    E = re.to(cdtype) + 1j * im.to(cdtype)
    S = sfa_streaking_trace(E, t, p, tau, A, Ip)
    return S.sum()


def test_sfa_gradcheck():
    t, p, tau, A, re, im, Ip, cdtype = make_sfa_inputs()
    fn = lambda re_, im_, A_: sfa_scalar_output(re_, im_, A_, t, p, tau, Ip, cdtype)
    ok = torch.autograd.gradcheck(fn, (re, im, A), raise_exception=False)
    assert ok, "SFA gradcheck FAILED"
    print("PASS: SFA kernel gradcheck < 1e-5 (float64)")


def test_aofrog_gradcheck():
    dtype = torch.float64
    cdtype = torch.complex128
    g = torch.Generator().manual_seed(1)
    Nt, Nw, Ntau, M = 64, 32, 12, 3
    t = torch.linspace(-15, 15, Nt, dtype=dtype)
    omega = torch.linspace(-2, 2, Nw, dtype=dtype)
    tau = torch.linspace(-5, 5, Ntau, dtype=dtype)
    re = (torch.exp(-(t / 2.5) ** 2) * torch.cos(0.5 * t)).requires_grad_(True)
    im = (torch.exp(-(t / 2.5) ** 2) * torch.sin(0.5 * t)).requires_grad_(True)
    ca = torch.randn(M, Nt, generator=g, dtype=dtype).mul_(0.05).requires_grad_(True)
    cs = torch.randn(M, Nt, generator=g, dtype=dtype).mul_(0.05).requires_grad_(True)

    def fn(re_, im_, ca_, cs_):
        E = re_.to(cdtype) + 1j * im_.to(cdtype)
        alpha, sigma = gate_from_coeffs(ca_, cs_, t, tau)
        return ao_frog_trace(E, t, omega, tau, alpha, sigma).sum()

    ok = torch.autograd.gradcheck(fn, (re, im, ca, cs), raise_exception=False)
    assert ok, "AO-FROG gradcheck FAILED"
    print("PASS: AO-FROG kernel gradcheck < 1e-5 (float64)")


def test_angular_gradcheck():
    dtype = torch.float64
    g = torch.Generator().manual_seed(2)
    Nt, NE, NTh0, Nth, NEb = 32, 6, 8, 6, 8
    t = torch.linspace(0, 200, Nt, dtype=dtype)
    I = torch.exp(-((t - 100) / 30.0) ** 2).requires_grad_(True)
    om = 0.057
    A0 = torch.tensor(0.3, dtype=dtype).requires_grad_(True)
    E0c = torch.linspace(1.5, 3.5, NE, dtype=dtype)
    th0c = torch.linspace(-torch.pi, torch.pi, NTh0, dtype=dtype)
    dth = torch.linspace(-torch.pi, torch.pi, Nth, dtype=dtype)
    dE = torch.linspace(0.5, 5.0, NEb, dtype=dtype)
    beta = torch.tensor(0.5, dtype=dtype).requires_grad_(True)
    pol = torch.tensor(0.2, dtype=dtype).requires_grad_(True)

    def fn(I_, A0_, beta_, pol_):
        A_vec = torch.stack([A0_ * torch.cos(om * t), A0_ * torch.sin(om * t)], dim=-1)
        return angular_streaking_trace(I_, t, A_vec, E0c, th0c, beta_, pol_, dth, dE).sum()

    ok = torch.autograd.gradcheck(fn, (I, A0, beta, pol), raise_exception=False)
    assert ok, "Angular kernel gradcheck FAILED"
    print("PASS: Angular streaking kernel gradcheck < 1e-5 (float64)")


def test_gauge_alignment():
    """Alignment must exactly invert known (phi0, t0) gauge transforms."""
    dtype = torch.float64
    cdtype = torch.complex128
    N = 256
    omega = torch.linspace(-3, 3, N, dtype=dtype)
    # random smooth field
    g = torch.Generator().manual_seed(3)
    E_gt = (torch.exp(-(omega / 1.5) ** 2) * torch.exp(1j * 0.5 * omega ** 2)).to(cdtype)
    # apply known gauge: t0 -> linear phase, phi0 -> constant phase
    t0_true = 0.8
    phi0_true = 1.3
    E_in = E_gt * torch.exp(1j * omega * t0_true) * torch.exp(1j * torch.tensor(phi0_true, dtype=dtype))
    E_al, phi0, t0 = align_freq_fields(E_in, E_gt, omega)
    err = (E_al - E_gt).abs().max().item() / E_gt.abs().max().item()
    cs = field_cosine_similarity(E_al, E_gt).item()
    print(f"alignment residual err={err:.2e}, cos-sim={cs:.12f}")
    assert err < 1e-6, "gauge alignment FAILED"
    print("PASS: gauge alignment unit test")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_sfa_gradcheck()
    test_aofrog_gradcheck()
    test_angular_gradcheck()
    test_gauge_alignment()
    print("ALL PHASE-0 GRADIENT/ALIGNMENT GATES PASSED")
