"""Reproducible weighted draws, saving the weights and a manifest with each draw"""

import datetime
import hashlib
import json
import os
import subprocess
from importlib import metadata

import numpy as np

DRAW_METHOD = (
    "Efraimidis-Spirakis weighted sampling without replacement: "
    "u = (int(blake2b-64('{seed}:{sample_id}')) + 0.5) / 2**64, key = log(u) / w, "
    "the n largest keys are drawn, in descending key order"
)


def hashed_uniforms(sample_ids, seed):
    """Uniform(0, 1) numbers fixed by each sample id and the seed, not by row order"""
    out = np.empty(len(sample_ids))
    for i, sid in enumerate(sample_ids):
        digest = hashlib.blake2b(f"{seed}:{sid}".encode(), digest_size=8).digest()
        out[i] = (int.from_bytes(digest, "big") + 0.5) / 2**64
    return out


def weighted_draw(sample_ids, weights, n, seed):
    """
    Draw n samples without replacement, with probability proportional to weight

    The result depends only on the (sample id, weight) pairs and the seed, so
    reordering or re-chunking the ensemble gives the same draw.

    Returns
    -------
    np.ndarray
        Positions of the drawn samples in ``sample_ids``, in descending key order.
    """
    weights = np.asarray(weights, dtype=float)
    if np.count_nonzero(weights > 0) < n:
        raise ValueError(f"Fewer than {n} samples have positive weight")  # noqa: TRY003
    with np.errstate(divide="ignore"):
        keys = np.where(
            weights > 0, np.log(hashed_uniforms(sample_ids, seed)) / weights, -np.inf
        )
    order = np.lexsort((np.asarray(sample_ids, dtype=str), -keys))
    return order[:n]


def file_sha256(path):
    """SHA-256 of a file, or None if it does not exist"""
    if not os.path.exists(path):
        return None
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def ids_sha256(sample_ids):
    """SHA-256 of an ordered list of sample ids"""
    return hashlib.sha256("\n".join(str(s) for s in sample_ids).encode()).hexdigest()


def _code_provenance():
    here = os.path.dirname(os.path.abspath(__file__))

    def git(*args):
        try:
            return subprocess.run(  # noqa: S603
                ["git", *args],  # noqa: S607
                cwd=here,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    versions = {}
    for pkg in ("cscm-calibrate", "ciceroscm", "numpy", "scipy", "pandas"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "cscm_calibrate_commit": git("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
        "versions": versions,
    }


def write_weights_and_manifest(  # noqa: PLR0913
    stem, sample_ids, weights, drawn, seed, constraint_config, inputs, extra=None
):
    """
    Save the weights and a manifest describing a draw

    Writes ``{stem}_weights.npz`` (sample ids and weights) and
    ``{stem}_manifest.json`` (inputs with their hashes, the resolved constraint
    config, the draw method and seed, effective sample sizes, code version),
    for the draw written to ``{stem}.json``. ``inputs`` maps a label to a path.
    """
    weights = np.asarray(weights, dtype=float)
    weights_file = f"{stem}_weights.npz"
    np.savez(
        weights_file, sample_ids=np.asarray(sample_ids, dtype=str), weights=weights
    )
    manifest = {
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "draw": {
            "file": f"{os.path.basename(stem)}.json",
            "n": len(drawn),
            "seed": seed,
            "method": DRAW_METHOD,
            "drawn_ids_sha256": ids_sha256(np.asarray(sample_ids)[drawn]),
        },
        "weights": {
            "file": os.path.basename(weights_file),
            "sha256": file_sha256(weights_file),
            "effective_samples": float(np.minimum(weights, 1).sum()),
            "kish_effective_samples": float(weights.sum() ** 2 / (weights**2).sum()),
            **(extra or {}),
        },
        "inputs": {
            label: {"file": os.path.basename(path), "sha256": file_sha256(path)}
            for label, path in inputs.items()
        },
        "constraint_config": json.loads(
            json.dumps(constraint_config, default=_to_builtin)
        ),
        "code": _code_provenance(),
    }
    with open(f"{stem}_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def verify_draw(manifest_path):
    """
    Redraw from the saved weights and check it against the manifest

    Returns a dict of named checks (True/False); all True means the saved
    weights are the ones recorded, they give the recorded draw, and the draw
    file and inputs found next to the manifest are the ones recorded.
    """
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    folder = os.path.dirname(os.path.abspath(manifest_path))
    weights_file = os.path.join(folder, manifest["weights"]["file"])
    saved = np.load(weights_file)
    drawn = weighted_draw(
        saved["sample_ids"],
        saved["weights"],
        manifest["draw"]["n"],
        manifest["draw"]["seed"],
    )
    checks = {
        "weights_sha256": file_sha256(weights_file) == manifest["weights"]["sha256"],
        "drawn_ids": ids_sha256(saved["sample_ids"][drawn])
        == manifest["draw"]["drawn_ids_sha256"],
    }
    draw_file = os.path.join(folder, manifest["draw"]["file"])
    if os.path.exists(draw_file):
        with open(draw_file, encoding="utf-8") as fh:
            draw_ids = [member["Index"] for member in json.load(fh)]
        checks["draw_file"] = (
            ids_sha256(draw_ids) == manifest["draw"]["drawn_ids_sha256"]
        )
    else:
        checks["draw_file"] = False
    for label, rec in manifest["inputs"].items():
        path = os.path.join(folder, rec["file"])
        if rec["sha256"] is not None and os.path.exists(path):
            checks[f"input:{label}"] = file_sha256(path) == rec["sha256"]
    return checks


def _to_builtin(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)
