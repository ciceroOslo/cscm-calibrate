"""
Ensemble weighting from start weights, and reweighting to a joint metric distribution

Two steps, used one after the other:

- :func:`rake`: the package's bin-ratio raking (as in
  :func:`~cscm_calibrate.weigth_ensemble_from_constraints_and_draw.calculate_sample_weights`), started
  from given weights instead of equal weights, e.g. the CMIP-prior importance weights from
  :mod:`cscm_calibrate.cmip_prior`. Each iteration multiplies every member's weight by the target share
  over the current weighted share of its bin, constraint by constraint. Members outside the target
  range, or in bins the target leaves empty, get weight 0.
- :func:`density_ratio_reweight`: multiply weights by the ratio of a target joint density to the
  weighted ensemble's density, both as smoothed histograms in standardised log space. This matches a
  joint distribution (e.g. ECS, TCR, TCRE from an assessment) rather than its marginals.
"""

import numpy as np
import scipy.optimize
import scipy.stats
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter


def skewnorm_through(q05, q50, q95):
    """Skew-normal distribution with the given 5th, 50th and 95th percentiles (normal if symmetric)."""
    if np.isclose(q50 - q05, q95 - q50):
        # zero skew: the root finder cannot settle the shape parameter, so give the normal directly
        return scipy.stats.skewnorm(0.0, q50, (q95 - q50) / scipy.stats.norm.ppf(0.95))

    def miss(x):
        return np.array(scipy.stats.skewnorm.ppf((0.05, 0.5, 0.95), *x)) - (q05, q50, q95)

    sol = scipy.optimize.root(miss, [1, q50, (q95 - q05) / 3.29])
    if not sol.success:
        raise ValueError(f"no skew-normal through {q05}, {q50}, {q95}: {sol.message}")  # noqa: TRY003
    return scipy.stats.skewnorm(*sol.x)


def rake(values, target_samples, start_weights, nbins=100, niterations=60):
    """
    Rake start weights to per-constraint target distributions

    Parameters
    ----------
    values : dict
        Constraint name -> array of member values (all the same length).
    target_samples : dict
        Constraint name -> samples of the target distribution; only names in ``values`` are used.
    start_weights : array
        Non-negative weights to start from (e.g. 1 for every member).
    nbins : int
        Number of bins spanning the target samples' range.
    niterations : int
        Number of passes over all constraints.

    Returns
    -------
    np.ndarray
        Weights summing to 1.
    """
    w = np.asarray(start_weights, dtype=float).copy()
    prep = []
    for name, x in values.items():
        edges = np.histogram(target_samples[name], bins=nbins)[1]
        share = np.histogram(target_samples[name], bins=edges)[0] / len(target_samples[name])
        prep.append((np.digitize(np.asarray(x, dtype=float), edges), share))
    for _ in range(niterations):
        for idx, share in prep:
            current = np.bincount(idx, weights=w, minlength=nbins + 2)[1 : nbins + 1] / w.sum()
            factor = np.zeros(nbins + 2)
            ok = current > 0
            factor[1 : nbins + 1][ok] = share[ok] / current[ok]
            w = w * factor[idx]
    return w / w.sum()


def _smoothed_density(z, w, edges, bandwidth):
    hist = np.histogramdd(z, bins=[edges] * z.shape[1], weights=w)[0]
    dens = gaussian_filter(hist, bandwidth / (edges[1] - edges[0]), mode="constant")
    return dens / dens.sum()


def density_ratio_reweight(  # noqa: PLR0913
    metrics, weights, target, bandwidth=0.25, ngrid=72, limit=5.0, floor=1e-12
):
    """
    Reweight an ensemble so its joint metric distribution matches a target sample

    Both densities are histograms on an ``ngrid``-per-dimension grid over +-``limit`` target standard
    deviations of log(metric), smoothed with a Gaussian of ``bandwidth`` target standard deviations.
    The new weight of each member is its old weight times target / ensemble density at its location.

    Parameters
    ----------
    metrics : array (n, d)
        Positive metric values per member (e.g. ECS, TCR, TCRE).
    weights : array (n,)
        Current weights (e.g. from :func:`rake`).
    target : array (m, d)
        Samples of the target joint distribution, same columns as ``metrics``.

    Returns
    -------
    weights : np.ndarray
        New weights summing to 1.
    uncovered : float
        Target probability where the weighted ensemble is practically absent (< 1e-4 of its
        maximum density): mass that reweighting cannot reach.
    """
    target = np.log(np.asarray(target, dtype=float))
    mu, sd = target.mean(0), target.std(0)
    edges = np.linspace(-limit, limit, ngrid + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    w = np.asarray(weights, dtype=float)
    keep = np.flatnonzero(w > 0)
    z = (np.log(np.asarray(metrics, dtype=float)[keep]) - mu) / sd
    t = _smoothed_density((target - mu) / sd, np.ones(len(target)), edges, bandwidth)
    q = _smoothed_density(z, w[keep], edges, bandwidth)
    zc = np.clip(z, centres[0], centres[-1])
    at = [RegularGridInterpolator((centres,) * z.shape[1], d, bounds_error=False, fill_value=0.0)(zc)
          for d in (t, q)]
    out = np.zeros(len(w))
    out[keep] = w[keep] * at[0] / np.maximum(at[1], floor)
    uncovered = float(t[q < 1e-4 * q.max()].sum())
    return out / out.sum(), uncovered


def kish_ess(weights):
    """Kish effective sample size, (sum w)^2 / sum w^2."""
    w = np.asarray(weights, dtype=float)
    return w.sum() ** 2 / (w**2).sum()
