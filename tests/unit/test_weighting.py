import numpy as np
import pytest
import scipy.stats

from cscm_calibrate.weighting import density_ratio_reweight, kish_ess, rake, skewnorm_through


def wquant(x, w, q):
    o = np.argsort(x)
    return np.interp(q, np.cumsum(w[o]) / w.sum(), x[o])


@pytest.mark.parametrize(
    "q", [(0.92, 1.035, 1.191), (-1.78, -1.08, -0.44), (417.36, 419.36, 421.36), (278.0, 380.0, 482.0)]
)
def test_skewnorm_through_hits_quantiles(q):
    d = skewnorm_through(*q)
    assert np.allclose(d.ppf([0.05, 0.5, 0.95]), q, atol=1e-6 * max(1, abs(q[1])))


def test_rake_matches_target_marginal():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 200_000)
    target = scipy.stats.norm(0.5, 0.1).rvs(10**5, random_state=1)
    w = rake({"a": x}, {"a": target}, np.ones(len(x)))
    assert w.sum() == pytest.approx(1)
    assert np.allclose(wquant(x, w, [0.05, 0.5, 0.95]), [0.5 - 0.1645, 0.5, 0.5 + 0.1645], atol=0.01)


def test_rake_keeps_start_weights_shape_and_zeros():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, 50_000)
    target = rng.uniform(0, 1, 10**5)
    start = np.where(np.arange(len(x)) % 2 == 0, 1.0, 3.0)
    start[:100] = 0.0
    w = rake({"a": x}, {"a": target}, start)
    assert (w[:100] == 0).all()
    # target equals the (start-weighted) ensemble distribution: ratios between members barely move
    pos = (w[0::2] > 0) & (w[1::2] > 0)
    assert np.median(w[1::2][pos] / w[0::2][pos]) == pytest.approx(3.0, rel=0.05)
    assert np.allclose(rake({"a": x}, {"a": target}, start, niterations=0), start / start.sum())


def test_rake_zero_outside_target_range():
    x = np.linspace(-1, 2, 30_000)
    target = np.random.default_rng(2).uniform(0, 1, 10**5)
    w = rake({"a": x}, {"a": target}, np.ones(len(x)))
    assert (w[(x < -0.01) | (x > 1.01)] == 0).all()


def test_rake_two_constraints():
    rng = np.random.default_rng(3)
    x, y = rng.uniform(0, 2, 300_000), rng.uniform(0, 2, 300_000)
    tx = scipy.stats.norm(0.8, 0.15).rvs(10**5, random_state=4)
    ty = scipy.stats.norm(1.2, 0.2).rvs(10**5, random_state=5)
    w = rake({"x": x, "y": y}, {"x": tx, "y": ty}, np.ones(len(x)))
    assert wquant(x, w, 0.5) == pytest.approx(0.8, abs=0.01)
    assert wquant(y, w, 0.5) == pytest.approx(1.2, abs=0.01)


def test_density_ratio_moves_joint_to_target():
    rng = np.random.default_rng(6)
    n = 200_000
    ens = np.exp(rng.multivariate_normal([1.2, 0.7], [[0.16, 0.12], [0.12, 0.16]], n))
    tgt = np.exp(rng.multivariate_normal([1.1, 0.6], [[0.04, 0.01], [0.01, 0.04]], 20_000))
    w, uncovered = density_ratio_reweight(ens, np.ones(n), tgt, ngrid=40)
    assert w.sum() == pytest.approx(1)
    assert uncovered < 0.01
    for j in range(2):
        assert wquant(np.log(ens[:, j]), w, 0.5) == pytest.approx(np.median(np.log(tgt[:, j])), abs=0.02)
    # the target's weak correlation is recovered, not the ensemble's strong one
    c = np.cov(np.log(ens).T, aweights=w)
    r = c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])
    assert r == pytest.approx(np.corrcoef(np.log(tgt).T)[0, 1], abs=0.1)


def test_density_ratio_reports_uncovered_target():
    rng = np.random.default_rng(7)
    ens = np.exp(rng.normal(0.0, 0.1, (50_000, 1)))
    tgt = np.exp(rng.normal(0.8, 0.1, (20_000, 1)))  # mostly beyond the ensemble's reach
    _, uncovered = density_ratio_reweight(ens, np.ones(len(ens)), tgt, ngrid=60)
    assert uncovered > 0.5


def test_density_ratio_ignores_zero_weight_members():
    rng = np.random.default_rng(8)
    ens = np.exp(rng.normal(0, 0.3, (20_000, 1)))
    w0 = np.ones(len(ens))
    w0[:5000] = 0
    w, _ = density_ratio_reweight(ens, w0, np.exp(rng.normal(0, 0.2, (5000, 1))), ngrid=40)
    assert (w[:5000] == 0).all()


def test_kish_ess():
    assert kish_ess(np.ones(10)) == pytest.approx(10)
    assert kish_ess([1, 0, 0, 0]) == pytest.approx(1)
