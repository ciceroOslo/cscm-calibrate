"""Tests for the CMIP-informed response prior sampler."""

import json

import numpy as np
import pandas as pd
import pytest

from cscm_calibrate.cmip_prior import (
    CMIPConfigDistro,
    _ConfigDistro,
    load_response_prior,
)
from cscm_calibrate.cscm_calibrate import make_config_distro

RESPONSE = ("lambda", "rlamdo", "akapa", "cpi", "W", "beto", "mixed", "ocean_efficacy")

BOX = {name: [0.0, 1.0] for name in RESPONSE} | {
    "qo3": [0.4, 0.6],
    "beta_f": [0.2, 0.6],
}
SET = {"threstemp": 7.0, "lm": 40, "ldtime": 12}


@pytest.fixture
def prior_file(tmp_path):
    """Two models whose response values lie outside the box (model 0: 10+, 1: 20+)."""
    theta = np.stack(
        [
            10 * (m + 1) + np.arange(5)[:, None] + 0.01 * np.arange(len(RESPONSE))
            for m in range(2)
        ]
    )
    path = tmp_path / "prior.npz"
    np.savez(
        path, model=["A", "B"], names=list(RESPONSE), theta=theta, weight=[1.0, 3.0]
    )
    return path


def test_load_response_prior(prior_file, tmp_path):
    prior = load_response_prior(prior_file)
    assert prior["model"] == ["A", "B"]
    np.testing.assert_allclose(prior["weight"], [0.5, 1.5])
    bad = tmp_path / "bad.npz"
    np.savez(
        bad, model=["A"], names=["lambda"], theta=np.zeros((1, 3, 2)), weight=[1.0]
    )
    with pytest.raises(ValueError, match="theta has shape"):
        load_response_prior(bad)


def test_samples(prior_file):
    distro = CMIPConfigDistro(
        BOX, SET, load_response_prior(prior_file), defensive_fraction=0.25
    )
    samples = distro.get_samples_from_distro_latin(40)
    info = distro.sample_info
    resp = samples[:, [distro.ordering.index(n) for n in RESPONSE]]
    cmip = info.source != "box"
    assert cmip.sum() == 30
    assert (info.source.value_counts()[["A", "B"]] == 15).all()
    # CMIP rows carry the drawn posterior sample, box rows stay in the box
    for (_, r), x in zip(info[cmip].iterrows(), resp[cmip.to_numpy()]):
        m = 10 if r.source == "A" else 20
        np.testing.assert_allclose(x, m + r.draw + 0.01 * np.arange(len(RESPONSE)))
    assert ((resp[~cmip.to_numpy()] >= 0) & (resp[~cmip.to_numpy()] <= 1)).all()
    other = samples[:, distro.ordering.index("qo3")]
    assert ((other >= 0.4) & (other <= 0.6)).all()
    np.testing.assert_allclose(info.model_weight[info.source == "B"], 1.5)
    np.testing.assert_allclose(info.model_weight[~cmip], 1.0)


@pytest.mark.parametrize("chunk", [None, 16])
def test_sidecar(prior_file, tmp_path, chunk):
    distro = CMIPConfigDistro(BOX, SET, load_response_prior(prior_file), seed=3)
    fname = str(tmp_path / "configs_40_.json")
    configs = distro.make_config_lists(40, json_fname=fname, max_chunk_size=chunk)
    flat = configs if chunk is None else [c for ch in configs for c in ch]
    side = pd.read_csv(
        tmp_path / "configs_40__cmip_prior.csv", index_col="Index", dtype={"Index": str}
    )
    assert list(side.index) == [c["Index"] for c in flat]
    # the sidecar's source matches the response values written to the configs
    for c in flat:
        cmip = side.loc[c["Index"], "source"] != "box"
        assert (c["pamset_udm"]["lambda"] >= 10) == cmip
    if chunk is not None:
        first = json.loads((tmp_path / "configs_40_chunk_0.json").read_text())
        assert len(first) == 16


def test_checks(prior_file):
    prior = load_response_prior(prior_file)
    with pytest.raises(ValueError, match="not sampled"):
        CMIPConfigDistro({k: v for k, v in BOX.items() if k != "cpi"}, SET, prior)
    with pytest.raises(ValueError, match="defensive_fraction"):
        CMIPConfigDistro(BOX, SET, prior, defensive_fraction=1.0)


def test_make_config_distro(prior_file):
    cfg = {"prior_distro_dict": BOX, "set_values": SET}
    assert type(make_config_distro(cfg)) is _ConfigDistro
    cfg["cmip_prior"] = {"file": str(prior_file), "defensive_fraction": 0.1}
    distro = make_config_distro(cfg)
    assert isinstance(distro, CMIPConfigDistro)
    assert distro.defensive_fraction == 0.1
