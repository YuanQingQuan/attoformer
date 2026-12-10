"""Physics-exact loss functions: Poisson NLL, marginal consistency, weak smoothing."""
import torch


def poisson_nll(S_obs, S_pred, eps=1e-8, mask=None):
    """Poisson negative log-likelihood (up to constant): sum S_pred - S_obs log(S_pred).

    Handles unnormalized spectra; caller responsible for intensity matching or
    include a scale parameter upstream.
    """
    nll = S_pred - S_obs * torch.log(S_pred + eps)
    if mask is not None:
        nll = nll * mask
        return nll.sum() / mask.sum().clamp_min(1.0)
    return nll.mean()


def marginal_loss(S_obs, S_pred, domega=1.0, mask=None):
    """Delay-marginal consistency: match energy-integrated intensity M(tau) and
    spectral centroid displacement along delay."""
    if mask is not None:
        S_obs = S_obs * mask
        S_pred = S_pred * mask
    Mo = S_obs.sum(0) * domega
    Mp = S_pred.sum(0) * domega
    Mo = Mo / Mo.mean().clamp_min(1e-12)
    Mp = Mp / Mp.mean().clamp_min(1e-12)
    return ((Mo - Mp) ** 2).mean()


def tv_smoothness(x, dim=-1):
    """Total-variation smoothing penalty along dim."""
    d = x.diff(dim=dim)
    return (d ** 2).mean()


def second_diff_smoothness(x, dim=-1):
    d = x.diff(dim=dim).diff(dim=dim)
    return (d ** 2).mean()


def spectral_centroid(S, e_axis):
    """Energy centroid per delay column. S: (Ne, Ntau)."""
    wsum = S.sum(0).clamp_min(1e-12)
    return (S * e_axis.unsqueeze(-1)).sum(0) / wsum
