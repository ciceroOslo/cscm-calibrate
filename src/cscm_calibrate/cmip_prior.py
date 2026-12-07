"""
CMIP-informed prior for the thermal response parameters

The response parameters of each prior sample are drawn from per-ESM CICERO-SCM fits
(a labelled mixture, the same number of samples per model). Every other parameter keeps
the Latin hypercube over the config ranges. A defensive fraction of samples keeps the
config's uniform response ranges too, so regions the ESMs leave empty stay covered.

Each sample's source ("box" or the ESM name) and model weight are written to a
sidecar CSV keyed by the sample ``Index``. Pruning keeps the ``Index``, so any model
weighting can be applied after it. With model weights normalised to mean 1 and an equal
count per model, a sample's ``model_weight`` is its importance weight for the mixture
``(1 - f) * sum_m w_m p_m + f * box``, with box samples weighted 1.

The prior file is an ``.npz`` with ``model`` (M,), ``names`` (P,), ``theta`` (M, S, P):
S posterior samples of P response parameters per model, and ``weight`` (M,).
"""

import os
import sys

import numpy as np
import pandas as pd

cscm_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "ciceroscm")
)
sys.path.insert(0, os.path.join(cscm_path, "src"))

from ciceroscm.parallel._configdistro import (  # noqa: E402
    _ConfigDistro,
)

RESPONSE = (
    "lambda",
    "rlamdo",
    "akapa",
    "cpi",
    "W",
    "beto",
    "mixed",
    "ocean_efficacy",
)


def load_response_prior(path):
    """
    Read and check a response prior file

    Parameters
    ----------
    path : str or Path
        ``.npz`` with ``model``, ``names``, ``theta`` and ``weight``.

    Returns
    -------
    dict
        ``model`` and ``names`` as lists of str, ``theta`` (M, S, P) and ``weight``
        (M,) normalised to mean 1.
    """
    z = np.load(path)
    prior = {
        "model": [str(m) for m in z["model"]],
        "names": [str(n) for n in z["names"]],
        "theta": np.asarray(z["theta"], dtype=float),
        "weight": np.asarray(z["weight"], dtype=float),
    }
    m, p = len(prior["model"]), len(prior["names"])
    if prior["theta"].ndim != 3 or prior["theta"].shape[::2] != (m, p):  # noqa: PLR2004
        msg = f"theta has shape {prior['theta'].shape}, expected ({m}, S, {p})"
        raise ValueError(msg)
    if prior["weight"].shape != (m,) or np.any(prior["weight"] <= 0):
        msg = "weight must hold one positive value per model"
        raise ValueError(msg)
    prior["weight"] = prior["weight"] / prior["weight"].mean()
    return prior


class CMIPConfigDistro(_ConfigDistro):
    """
    Config distribution with response parameters from a CMIP-informed prior

    Parameters
    ----------
    distro_dict, setvalues, options
        As for ``_ConfigDistro``. The response parameters must be in ``distro_dict``:
        their ranges are the defensive (box) component.
    prior : dict
        From :func:`load_response_prior`.
    defensive_fraction : float
        Share of samples whose response parameters stay in the box.
    seed : int
        Seed for which samples are CMIP, which model and which posterior draw.
    """

    def __init__(  # noqa: PLR0913
        self,
        distro_dict,
        setvalues,
        prior,
        defensive_fraction=0.15,
        seed=0,
        options=None,
    ):
        super().__init__(distro_dict=distro_dict, setvalues=setvalues, options=options)
        if self.options["method"] != "latin":
            msg = "the CMIP prior only supports method='latin'"
            raise ValueError(msg)
        missing = [n for n in prior["names"] if n not in self.ordering]
        if missing:
            msg = f"response parameters not sampled by the config: {missing}"
            raise ValueError(msg)
        if not 0 <= defensive_fraction < 1:
            msg = "defensive_fraction must be in [0, 1)"
            raise ValueError(msg)
        self.cmip = prior
        self.defensive_fraction = defensive_fraction
        self.rng = np.random.default_rng(seed)
        self.sample_info = None

    def get_samples_from_distro_latin(self, numvalues):
        """
        Latin hypercube, then response columns from the CMIP mixture

        Parameters
        ----------
        numvalues : int
            Number of samples.

        Returns
        -------
        np.ndarray
            (numvalues, len(ordering)) samples; ``self.sample_info`` gets each
            sample's source, model weight and posterior draw (-1 for box).
        """
        samples = super().get_samples_from_distro_latin(numvalues)
        nmod, ndraw = self.cmip["theta"].shape[:2]
        ncmip = round((1 - self.defensive_fraction) * numvalues)
        rows = self.rng.permutation(numvalues)[:ncmip]
        models = self.rng.permutation(np.arange(ncmip) % nmod)
        draws = self.rng.integers(ndraw, size=ncmip)
        for k, name in enumerate(self.cmip["names"]):
            col = self.ordering.index(name)
            samples[rows, col] = self.cmip["theta"][models, draws, k]
        source = np.full(numvalues, "box", dtype=object)
        source[rows] = np.asarray(self.cmip["model"], dtype=object)[models]
        weight = np.ones(numvalues)
        weight[rows] = self.cmip["weight"][models]
        draw = np.full(numvalues, -1)
        draw[rows] = draws
        self.sample_info = pd.DataFrame(
            {"source": source, "model_weight": weight, "draw": draw}
        )
        return samples

    def make_config_lists(
        self,
        numvalues,
        json_fname=None,
        indexer_pre="",
        max_chunk_size=None,
        meta_info=None,
    ):
        """
        As ``_ConfigDistro.make_config_lists``, plus the sidecar of sample sources

        The sidecar is ``json_fname`` with ``.json`` replaced by ``_cmip_prior.csv``.
        Returns the config lists unchanged.
        """
        configs = super().make_config_lists(
            numvalues,
            json_fname=json_fname,
            indexer_pre=indexer_pre,
            max_chunk_size=max_chunk_size,
            meta_info=meta_info,
        )
        chunks = configs if configs and isinstance(configs[0], list) else [configs]
        self.sample_info.index = pd.Index(
            [c["Index"] for chunk in chunks for c in chunk], name="Index"
        )
        if json_fname is not None:
            self.sample_info.to_csv(json_fname.replace(".json", "_cmip_prior.csv"))
        return configs
