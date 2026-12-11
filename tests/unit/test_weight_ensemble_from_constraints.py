from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import scipy.stats

from cscm_calibrate.reproducible_draw import verify_draw
from cscm_calibrate.weigth_ensemble_from_constraints_and_draw import (
    add_entry_to_sample_distributions,
    calculate_sample_weights,
    cmip_prior_start_weights,
    get_unique_code_weights,
    opt,
    weight_ensemble_and_draw,
)


def test_opt_matches_quantiles():
    # Use known skewnorm parameters
    a, loc, scale = 2, 0, 1
    q05 = scipy.stats.skewnorm.ppf(0.05, a, loc=loc, scale=scale)
    q50 = scipy.stats.skewnorm.ppf(0.5, a, loc=loc, scale=scale)
    q95 = scipy.stats.skewnorm.ppf(0.95, a, loc=loc, scale=scale)
    # Should return values close to zero
    result = opt([a, loc, scale], q05, q50, q95)
    assert all(abs(x) < 1e-8 for x in result)


def test_add_entry_to_sample_distributions_normal():
    samples = {}
    constraint_config = {
        "Varname_short": ["testvar"],
        "lower_sigma": [1.0],
        "upper_sigma": [1.0],
        "Central Value": [0.0],
    }
    out = add_entry_to_sample_distributions(samples, constraint_config, 0)
    assert "testvar" in out
    arr = out["testvar"]
    assert arr.shape == (10**5,)
    # Should be normal
    assert np.abs(np.mean(arr)) < 0.1
    assert np.abs(np.std(arr) - 1.0) < 0.1


def test_add_entry_to_sample_distributions_skewnorm():
    samples = {}
    constraint_config = {
        "Varname_short": ["testvar"],
        "lower_sigma": [1.0],
        "upper_sigma": [2.0],
        "Central Value": [0.0],
    }
    out = add_entry_to_sample_distributions(samples, constraint_config, 0)
    assert "testvar" in out
    arr = out["testvar"]
    assert arr.shape == (10**5,)
    # Should be skewed: mean > 0 for this config
    assert np.mean(arr) > 0
    # 5th/50th/95th percentiles at central -1.645*lower, central, central +1.645*upper
    q05, q50, q95 = np.percentile(arr, [5, 50, 95])
    assert abs(q05 + 1.645) < 0.05
    assert abs(q50) < 0.05
    assert abs(q95 - 2 * 1.645) < 0.05


def test_add_entry_to_sample_distributions_skewnorm_large_values():
    # e.g. OHC in ZJ: the fit must converge far from the origin
    samples = {}
    constraint_config = {
        "Varname_short": ["ohc"],
        "lower_sigma": [50.0],
        "upper_sigma": [70.0],
        "Central Value": [500.0],
    }
    arr = add_entry_to_sample_distributions(samples, constraint_config, 0)["ohc"]
    q05, q50, q95 = np.percentile(arr, [5, 50, 95])
    assert abs(q05 - (500 - 1.645 * 50)) < 2
    assert abs(q50 - 500) < 2
    assert abs(q95 - (500 + 1.645 * 70)) < 2


def test_calculate_sample_weights_basic():
    rng = np.random.RandomState(0)
    n = 500
    # create two sample columns with different distributions
    samples_a = rng.normal(loc=0.0, scale=1.0, size=n)
    samples_b = rng.normal(loc=1.0, scale=2.0, size=n)
    samples_df = pd.DataFrame({"a": samples_a, "b": samples_b})

    # create target (assessed) distributions that differ from the prior samples
    target_a = samples_a + 0.3
    target_b = samples_b - 0.5

    # use histogram bin edges derived from the sample priors to ensure consistent bins
    range_width_a_extra = (samples_a.max() - samples_a.min()) / 1e3
    range_width_b_extra = (samples_b.max() - samples_b.min()) / 1e3
    bins_a = np.histogram(
        samples_a,
        bins=20,
        range=(
            samples_a.min() - range_width_a_extra,
            samples_a.max() + range_width_a_extra,
        ),
    )[1]
    bins_b = np.histogram(
        samples_b,
        bins=20,
        range=(
            samples_b.min() - range_width_b_extra,
            samples_b.max() + range_width_b_extra,
        ),
    )[1]

    distributions = {
        "a": {"bins": bins_a, "values": target_a},
        "b": {"bins": bins_b, "values": target_b},
    }

    # run the reweighting for a few iterations
    weights_final, gofs, gofs_full = calculate_sample_weights(
        distributions, samples_df, niterations=6
    )

    # basic sanity checks
    assert isinstance(weights_final, np.ndarray)
    assert weights_final.shape[0] == n
    assert np.all(np.isfinite(weights_final)), "weights contain non-finite values"
    assert weights_final.sum() > 0

    # gofs should have one column per distribution key
    assert list(gofs.columns) == ["a", "b"]
    # gofs rows corresponds to iterations
    assert gofs.shape[0] == 6

    # gofs_full should have the "Target marginal" column then each code
    assert list(gofs_full.columns) == ["Target marginal", "a", "b"]
    assert gofs_full.shape[1] == 3


def test_get_unique_code_weights_edge_bins():
    # Create a simple distribution with edges and values that will exercise
    # underflow, regular bins, and overflow handling.
    # bins: three bins between -1..1, so bin edges are [-1, 0, 1]
    bins = np.array([-1.0, 0.0, 1.0])
    # create sample values that fall into underflow (< -1), bin1, bin2, overflow (>1)
    samples = np.array([-2.0, -0.5, 0.5, 2.0])
    # create assessed values that put counts in the two histogram bins only
    assessed_values = np.array([-0.3, -0.2, 0.2, 0.4])

    distributions = {"codeX": {"bins": bins, "values": assessed_values}}

    # initial equal weights
    weights = np.ones(samples.shape[0])
    print("H2llo")
    unique_code_weights, our_values_bin_idx = get_unique_code_weights(
        "codeX", distributions, {"codeX": samples}, weights, j=1, k=1
    )

    # unique_code_weights length should be len(bins)+1
    assert unique_code_weights.shape[0] == bins.shape[0] + 1

    # underflow and overflow weights should be zero
    assert unique_code_weights[0] == 0
    assert unique_code_weights[-1] == 0

    # bin indices returned by np.digitize for our samples should be integers
    assert np.array_equal(our_values_bin_idx, np.digitize(samples, bins=bins))

    # For bins where assessed ranges have counts (>0) and existing
    # weighted counts > 0,
    # the weight should be assessed_count / existing_weighted_count
    # (here both 2 and 2 -> 1)
    # middle bins correspond to indices 1 and 2
    assert unique_code_weights[1] >= 0
    assert unique_code_weights[2] >= 0


def test_weight_ensemble_and_draw(tmp_path, monkeypatch):
    """Test weight_ensemble_and_draw with mocked file operations."""
    rng = np.random.default_rng(seed=42)
    # Mock get_project_root to return temp path
    monkeypatch.setattr(
        "cscm_calibrate.weigth_ensemble_from_constraints_and_draw.get_project_root",
        lambda: str(tmp_path),
    )

    # Create mock data
    n_samples = 1000
    mock_targ = pd.DataFrame(
        {"var1": rng.standard_normal(n_samples), "var2": rng.standard_normal(n_samples)}
    )
    mock_parammat = pd.DataFrame(rng.standard_normal((n_samples, 10)))

    # Mock HDFStore
    mock_store = MagicMock()
    mock_store.__enter__ = MagicMock(return_value=mock_store)
    mock_store.__exit__ = MagicMock(return_value=None)
    mock_store.__getitem__ = MagicMock(
        side_effect=lambda key: mock_targ if key == "targ" else mock_parammat
    )

    # Mock constraint config
    constraint_config = {
        "Varname_short": ["var1", "var2"],
        "Variable Name": ["var1", "var2"],
        "lower_sigma": [1.0, 1.0],
        "upper_sigma": [1.0, 1.0],
        "Central Value": [0.0, 0.0],
    }

    file_endstring = "_test"
    (tmp_path / "output").mkdir()

    with patch("pandas.HDFStore", return_value=mock_store):
        with patch("numpy.load", return_value=np.arange(n_samples)):
            with patch(
                "cscm_calibrate.weigth_ensemble_from_constraints_and_draw.make_config_distro_json"
            ) as mock_save:
                # Run the function
                weight_ensemble_and_draw(
                    constraint_config,
                    file_endstring,
                    output_ensemble_size=10,
                    plot_pam_distributions=False,
                )

                # Assert that save function was called
                mock_save.assert_called_once()

                # Check the call arguments
                args, kwargs = mock_save.call_args
                print(args)
                print(kwargs)
                assert len(args) == 3  # Should have 3 arguments and
                assert set(kwargs) == {"index_list", "output_dir"}
                assert kwargs["output_dir"] == str(tmp_path / "output")
                assert args[2] == f"draw_samples_10{file_endstring}.json"  # filename

    # weights and manifest are saved next to the draw, and the draw verifies
    stem = tmp_path / "output" / f"draw_samples_10{file_endstring}"
    assert (tmp_path / "output" / f"{stem.name}_weights.npz").exists()
    checks = verify_draw(f"{stem}_manifest.json")
    assert checks["weights_sha256"] and checks["drawn_ids"]
    assert len(set(kwargs["index_list"])) == 10


def test_weight_ensemble_and_draw_input_too_small_raises(monkeypatch, tmp_path):
    """If the post-pruning ensemble is no larger than the requested output size,
    weight_ensemble_and_draw must raise an AssertionError."""
    monkeypatch.setattr(
        "cscm_calibrate.weigth_ensemble_from_constraints_and_draw.get_project_root",
        lambda: str(tmp_path),
    )

    # 5 input samples but ask for 10 output -> should fail the first assertion
    targ = pd.DataFrame({"v1": np.zeros(5)})
    parammat = pd.DataFrame({"p": np.zeros(5)})

    mock_store = MagicMock()
    mock_store.__getitem__ = MagicMock(
        side_effect=lambda key: targ if key == "targ" else parammat
    )
    with patch("pandas.HDFStore", return_value=mock_store):
        with pytest.raises(AssertionError, match="Input ensemble post pruning too small"):
            weight_ensemble_and_draw(
                {
                    "Varname_short": ["v1"],
                    "Variable Name": ["v1"],
                    "lower_sigma": [1.0],
                    "upper_sigma": [1.0],
                    "Central Value": [0.0],
                },
                "_small",
                output_ensemble_size=10,
                plot_pam_distributions=False,
            )


def test_weight_ensemble_and_draw_insufficient_effective_samples(
    monkeypatch, tmp_path
):
    """If calculate_sample_weights produces near-zero weights, the function must
    raise the 'Not enough effective samples' AssertionError."""
    monkeypatch.setattr(
        "cscm_calibrate.weigth_ensemble_from_constraints_and_draw.get_project_root",
        lambda: str(tmp_path),
    )

    n_samples = 50
    rng = np.random.default_rng(0)
    targ = pd.DataFrame({"v1": rng.standard_normal(n_samples)})
    parammat = pd.DataFrame({"p": rng.standard_normal(n_samples)})

    mock_store = MagicMock()
    mock_store.__getitem__ = MagicMock(
        side_effect=lambda key: targ if key == "targ" else parammat
    )

    # Patch calculate_sample_weights to return a near-zero weight vector so the
    # effective-samples count is < output_ensemble_size.
    monkeypatch.setattr(
        "cscm_calibrate.weigth_ensemble_from_constraints_and_draw.calculate_sample_weights",
        lambda *a, **k: (
            np.full(n_samples, 1e-10),
            pd.DataFrame(),
            pd.DataFrame(),
        ),
    )

    with patch("pandas.HDFStore", return_value=mock_store):
        with pytest.raises(AssertionError, match="Not enough effective samples"):
            weight_ensemble_and_draw(
                {
                    "Varname_short": ["v1"],
                    "Variable Name": ["v1"],
                    "lower_sigma": [1.0],
                    "upper_sigma": [1.0],
                    "Central Value": [0.0],
                },
                "_low",
                output_ensemble_size=10,
                plot_pam_distributions=False,
            )


def _one_constraint(rng, n=4000):
    x = rng.normal(0.0, 1.0, n)
    distributions = {"x": {"bins": np.linspace(-5, 5, 41), "values": rng.normal(0.5, 0.8, 10**5)}}
    return pd.DataFrame({"x": x}), distributions


def test_calculate_sample_weights_start_weights_kept_within_bins():
    rng = np.random.default_rng(1)
    samples, distributions = _one_constraint(rng)
    start = rng.uniform(0.5, 2.0, len(samples))
    w_eq, _, _ = calculate_sample_weights(distributions, samples, niterations=3)
    w_st, _, _ = calculate_sample_weights(
        distributions, samples, niterations=3, start_weights=start
    )
    # one constraint: members in the same bin keep their start-weight ratio
    idx = np.digitize(samples["x"], distributions["x"]["bins"])
    b = np.bincount(idx).argmax()
    m = (idx == b) & (w_st > 0)
    np.testing.assert_allclose(w_st[m] / start[m], (w_st[m] / start[m])[0])
    # and the start weights do not change the weighted bin shares
    shares = [np.bincount(idx, weights=w, minlength=42) / w.sum() for w in (w_eq, w_st)]
    np.testing.assert_allclose(shares[0], shares[1], atol=1e-12)


def test_calculate_sample_weights_no_averaging_matches_last_constraint():
    # two constraints that disagree about the same quantity never converge
    rng = np.random.default_rng(3)
    x = rng.normal(0.0, 1.0, 4000)
    bins = np.linspace(-5, 5, 41)
    samples = pd.DataFrame({"a": x, "b": x})
    distributions = {
        "a": {"bins": bins, "values": rng.normal(0.5, 0.8, 10**5)},
        "b": {"bins": bins, "values": rng.normal(-0.5, 0.8, 10**5)},
    }
    idx = np.digitize(x, bins)
    target = np.histogram(distributions["b"]["values"], bins=bins)[0].astype(float)

    def gap_to_last(average):
        w, _, _ = calculate_sample_weights(
            distributions, samples, niterations=5, average_last_iteration=average
        )
        shares = np.bincount(idx, weights=w, minlength=42)[1:41]
        kept = shares > 0  # bins the other constraint or an empty ensemble bin zeroed
        return np.abs(shares[kept] / shares.sum() - target[kept] / target[kept].sum()).max()

    # without averaging the weights end on the last constraint, so they match it
    assert gap_to_last(False) < 1e-10
    # with averaging they don't
    assert gap_to_last(True) > 1e-3


def test_calculate_sample_weights_start_weights_wrong_shape():
    samples, distributions = _one_constraint(np.random.default_rng(2), n=100)
    with pytest.raises(ValueError, match="one non-negative weight per sample"):
        calculate_sample_weights(distributions, samples, niterations=1, start_weights=np.ones(99))


def test_cmip_prior_start_weights(tmp_path):
    pd.DataFrame(
        {"Index": ["_0_0", "_0_1", "_0_2"], "source": ["A", "box", "B"],
         "model_weight": [0.5, 1.0, 2.0], "draw": [3, -1, 7]}
    ).to_csv(tmp_path / "configs_3__cmip_prior.csv", index=False)
    w, side = cmip_prior_start_weights(str(tmp_path), np.array(["_0_2", "_0_0"], dtype=object))
    np.testing.assert_array_equal(w, [2.0, 0.5])
    assert side.endswith("configs_3__cmip_prior.csv")
    with pytest.raises(KeyError):
        cmip_prior_start_weights(str(tmp_path), ["_0_9"])
    (tmp_path / "other_cmip_prior.csv").write_text("Index,model_weight\n")
    with pytest.raises(FileNotFoundError):
        cmip_prior_start_weights(str(tmp_path), ["_0_0"])


def test_weight_ensemble_and_draw_start_weights_and_joint_target(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "cscm_calibrate.weigth_ensemble_from_constraints_and_draw.get_project_root",
        lambda: str(tmp_path),
    )
    out = tmp_path / "output"
    out.mkdir()
    rng = np.random.default_rng(3)
    n = 6000
    ecs = np.exp(rng.normal(np.log(3.5), 0.35, n))
    tcr = 0.5 * ecs * np.exp(rng.normal(0, 0.1, n))
    targ = pd.DataFrame({"gmst": rng.normal(1.2, 0.2, n), "ECS": ecs, "TCR": tcr})
    parammat = pd.DataFrame({"p": rng.uniform(size=n)})
    with pd.HDFStore(out / "data_all_targs_paramats.h5", "w") as st:
        st["targ"] = targ
        st["parammat"] = parammat
    ids = np.array([f"_0_{i}" for i in range(n)], dtype=object)
    np.save(out / "valid_sample_ids_all_chunks.npy", ids)
    chain = pd.DataFrame({"ecs": np.exp(rng.normal(np.log(3.0), 0.2, 20000))})
    chain["tcr"] = 0.6 * chain.ecs * np.exp(rng.normal(0, 0.15, len(chain)))
    chain.to_csv(tmp_path / "chain.csv", index=False)
    cc = {"Varname_short": ["GMST"], "Variable Name": ["gmst"], "lower_sigma": [0.2],
          "upper_sigma": [0.2], "Central Value": [1.2]}
    block = {"Variable Name": ["ECS", "TCR"], "samples_path": str(tmp_path / "chain.csv"),
             "samples_columns": ["ecs", "tcr"], "bandwidth": 0.25}
    weight_ensemble_and_draw(
        cc, "", output_ensemble_size=50, plot_pam_distributions=False,
        start_weights=rng.uniform(0.5, 1.5, n), joint_metric_target=block, draw_name="draw_joint",
    )
    checks = verify_draw(str(out / "draw_joint_manifest.json"))
    assert all(checks.values())
    assert checks["input:joint_metric_samples"]
    assert (out / "chain.csv").is_symlink()
    w = np.load(out / "draw_joint_weights.npz", allow_pickle=True)["weights"]
    med = np.exp(np.average(np.log(ecs), weights=w))
    assert abs(med - 3.0) < 0.15  # moved from 3.5 to the target's 3.0
