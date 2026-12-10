"""Atomic-unit conversion helpers and physical constants.

All physics kernels operate in atomic units (a.u.):
  energy in Hartree (1 Ha = 27.211386245988 eV)
  time in a.u. (1 a.u. = 24.188843265857 attoseconds)
  momentum in a.u. (1 a.u. = 1.9928519e-24 kg m/s)
"""

EV_PER_HARTREE = 27.211386245988
AS_PER_AU_TIME = 24.188843265857
C_LIGHT_AU = 137.035999084  # speed of light in atomic units


def ev_to_au(e):
    return e / EV_PER_HARTREE


def au_to_ev(e):
    return e * EV_PER_HARTREE


def as_to_au(t):
    return t / AS_PER_AU_TIME


def au_to_as(t):
    return t * AS_PER_AU_TIME


def photon_energy_au_wl_nm(wl_nm):
    """Photon energy (a.u.) for a laser wavelength in nm."""
    # E[a.u.] = 2 pi c / lambda, lambda in a.u. (1 a.u. = 0.0529177 nm)
    lam_au = wl_nm / 0.0529177210903
    return 2.0 * 3.141592653589793 * C_LIGHT_AU / lam_au
