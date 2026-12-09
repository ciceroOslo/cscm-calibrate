import json

import numpy as np
import pytest

from cscm_calibrate.reproducible_draw import (
    hashed_uniforms,
    verify_draw,
    weighted_draw,
    write_weights_and_manifest,
)


def _ensemble(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    ids = np.array([f"_{i // 100}_{i % 100}" for i in range(n)])
    weights = rng.lognormal(sigma=3, size=n)
    weights[rng.random(n) < 0.3] = 0
    return ids, weights


def test_hashed_uniforms_fixed_by_id_and_seed():
    u = hashed_uniforms(["a", "b", "c"], 7)
    assert np.all((u > 0) & (u < 1))
    np.testing.assert_array_equal(u, hashed_uniforms(["a", "b", "c"], 7))
    np.testing.assert_array_equal(u[::-1], hashed_uniforms(["c", "b", "a"], 7))
    assert not np.array_equal(u, hashed_uniforms(["a", "b", "c"], 8))


def test_weighted_draw_independent_of_row_order():
    ids, weights = _ensemble()
    drawn = ids[weighted_draw(ids, weights, 200, 10099)]
    perm = np.random.default_rng(3).permutation(len(ids))
    drawn_perm = ids[perm][weighted_draw(ids[perm], weights[perm], 200, 10099)]
    np.testing.assert_array_equal(drawn, drawn_perm)
    assert len(set(drawn)) == 200
    assert not set(drawn) == set(ids[weighted_draw(ids, weights, 200, 1)])


def test_weighted_draw_follows_weights():
    ids, weights = _ensemble()
    drawn = weighted_draw(ids, weights, 300, 10099)
    assert np.all(weights[drawn] > 0)
    # a sample with overwhelming weight is always drawn first
    weights[5] = 1e12
    assert weighted_draw(ids, weights, 300, 10099)[0] == 5
    # with equal weights, inclusion frequency is n/N across seeds
    flat = np.ones(50)
    counts = np.zeros(50)
    for seed in range(400):
        counts[weighted_draw(np.arange(50), flat, 10, seed)] += 1
    assert abs(counts.mean() / 400 - 0.2) < 1e-12
    assert counts.std() / 400 < 0.05


def test_weighted_draw_too_few_positive_weights():
    with pytest.raises(ValueError, match="positive weight"):
        weighted_draw(["a", "b", "c"], [1.0, 0.0, 0.0], 2, 1)


def test_manifest_round_trip_and_tamper(tmp_path):
    ids, weights = _ensemble()
    inp = tmp_path / "data_all_targs_paramats.h5"
    inp.write_bytes(b"stand-in for the ensemble file")
    drawn = weighted_draw(ids, weights, 100, 10099)
    stem = str(tmp_path / "draw_samples_100")
    cfg = {"Varname_short": ["GMST"], "Central Value": [np.float64(1.2)]}
    manifest = write_weights_and_manifest(
        stem, ids, weights, drawn, 10099, cfg, inputs={"targ_paramat": str(inp)}
    )
    assert manifest["constraint_config"]["Central Value"] == [1.2]
    assert manifest["weights"]["effective_samples"] == pytest.approx(
        np.minimum(weights, 1).sum()
    )
    assert verify_draw(f"{stem}_manifest.json")["draw_file"] is False  # not written
    draw = [{"Index": str(i)} for i in ids[drawn]]
    with open(f"{stem}.json", "w", encoding="utf-8") as fh:
        json.dump(draw, fh)
    assert all(verify_draw(f"{stem}_manifest.json").values())

    with open(f"{stem}.json", "w", encoding="utf-8") as fh:
        json.dump(draw[::-1], fh)
    assert verify_draw(f"{stem}_manifest.json")["draw_file"] is False

    inp.write_bytes(b"a different ensemble file")
    assert verify_draw(f"{stem}_manifest.json")["input:targ_paramat"] is False

    np.savez(f"{stem}_weights.npz", sample_ids=ids, weights=weights[::-1])
    checks = verify_draw(f"{stem}_manifest.json")
    assert checks["weights_sha256"] is False
    assert checks["drawn_ids"] is False


def test_manifest_records_method_and_seed(tmp_path):
    ids, weights = _ensemble(200)
    stem = str(tmp_path / "d")
    write_weights_and_manifest(
        stem, ids, weights, weighted_draw(ids, weights, 10, 4), 4, {}, {}
    )
    with open(f"{stem}_manifest.json", encoding="utf-8") as fh:
        m = json.load(fh)
    assert m["draw"]["seed"] == 4
    assert "Efraimidis-Spirakis" in m["draw"]["method"]
    assert set(m["code"]) == {"cscm_calibrate_commit", "dirty", "versions"}
