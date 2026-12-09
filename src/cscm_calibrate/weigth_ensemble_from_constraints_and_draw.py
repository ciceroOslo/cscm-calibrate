#!/usr/bin/env python

"""Apply posterior weighting"""

# mention in paper: skew-normal distribution
# this is where Zeb earns his corn

import os

import numpy as np
import pandas as pd
import scipy.optimize
import scipy.stats
from tqdm.auto import tqdm

from .plot_distributions_w_obs import pam_plotting
from .reproducible_draw import weighted_draw, write_weights_and_manifest
from .shared_functions import get_project_root, make_config_distro_json

NINETY_TO_ONESIGMA = scipy.stats.norm.ppf(0.95)


def opt(x, q05_desired, q50_desired, q95_desired):
    """
    Compute the differences between the quantiles of a skew-normal.

    Given the parameters of a skew-normal distribution (`a`, `loc`, `scale`),
    this function calculates the 5th, 50th, and 95th percentiles (quantiles)
    of the distribution and returns their differences from the
    corresponding desired quantile values.

    Parameters
    ----------
    x : array-like of float
        Parameters of the skew-normal distribution in the order (a, loc, scale):
            - a : float
                Skewness parameter.
            - loc : float
                Location parameter (mean).
            - scale : float
                Scale parameter (standard deviation).
    q05_desired : float
        Desired value for the 5th percentile (0.05 quantile).
    q50_desired : float
        Desired value for the 50th percentile (0.50 quantile, median).
    q95_desired : float
        Desired value for the 95th percentile (0.95 quantile).

    Returns
    -------
    tuple of float
        Differences between the computed and desired quantiles:
            - (q05 - q05_desired, q50 - q50_desired, q95 - q95_desired)

    Notes
    -----
    This function is typically used as an objective function for optimization
    routines that fit a skew-normal distribution to match specified quantiles.
    """
    q05, q50, q95 = scipy.stats.skewnorm.ppf(
        (0.05, 0.50, 0.95), x[0], loc=x[1], scale=x[2]
    )
    return (q05 - q05_desired, q50 - q50_desired, q95 - q95_desired)


def add_entry_to_sample_distributions(samples, constraint_config, varnum):
    """
    Add a new entry to the `samples` dictionary.

    Adds a new entry to the `samples` dictionary by generating random samples
    for a variable based on its constraints, using either a normal
    or skew-normal distribution.

    Parameters
    ----------
    samples : dict
        Dictionary to which the generated samples will be added.
        The key is the variable name, and the value is a NumPy array of samples.
    constraint_config : dict
        Dictionary containing constraint information for variables.
        Must include the keys: "Varname_short" (list of variable names),
        "lower_sigma" (float), "upper_sigma" (float) and "Central Value" (float).
    varnum : int
        Index of the variable in "Varname_short" to process.

    Returns
    -------
    dict
        The updated `samples` dictionary with the new variable's samples added.

    Notes
    -----
    - If `lower_sigma` equals `upper_sigma`, a normal distribution is used.
    - If `lower_sigma` and `upper_sigma` differ, a skew-normal distribution is fitted.
    - The function assumes the existence of an `opt` function for optimization and that
      `scipy.stats` and `scipy.optimize` are imported.
    """
    # print(varnum)
    name = constraint_config["Varname_short"][varnum]
    lower_sigma = constraint_config["lower_sigma"][varnum]
    upper_sigma = constraint_config["upper_sigma"][varnum]
    central = constraint_config["Central Value"][varnum]
    if lower_sigma == upper_sigma:
        samples[name] = scipy.stats.norm.rvs(
            loc=central, scale=lower_sigma, size=10**5, random_state=43178
        )
        return samples
    # lower/upper_sigma are one-sigma widths, so the 5th/95th percentiles sit
    # NINETY_TO_ONESIGMA (1.645) sigmas from the central value
    q05 = central - NINETY_TO_ONESIGMA * lower_sigma
    q95 = central + NINETY_TO_ONESIGMA * upper_sigma
    var_params = scipy.optimize.root(
        opt,
        [1, central, NINETY_TO_ONESIGMA * (lower_sigma + upper_sigma) / 2],
        args=(q05, central, q95),
    ).x
    samples[name] = scipy.stats.skewnorm.rvs(
        var_params[0],
        loc=var_params[1],
        scale=var_params[2],
        size=10**5,
        random_state=19387,
    )
    return samples


def calculate_sample_weights(distributions, samples, niterations=50):
    """
    Calculate sample weights iteratively

    Iteratively calculates sample weights to match given marginal
    distributions using a reweighting scheme.

    Parameters
    ----------
    distributions : dict
        A dictionary where keys are unique codes (e.g., variable names or identifiers)
        and values are the target marginal distributions for each code.
    samples : np.ndarray
        Array of samples to be reweighted. Each row corresponds to a sample, and
        columns correspond to features or variables.
    niterations : int, optional
        Number of iterations to perform for the reweighting process (default is 50).

    Returns
    -------
    weights_final : np.ndarray
        The final computed weights for each sample after all iterations.
    gofs : pandas.DataFrame
        DataFrame containing the goodness-of-fit (gof) values
        for each unique code at each iteration.
    gofs_full : pandas.DataFrame
        DataFrame containing the goodness-of-fit values for
        all unique codes at each iteration, including the final iteration.

    Notes
    -----
    This function relies on an external function `get_unique_code_weights`
    to compute weights for each unique code.
    The reweighting process is performed iteratively to better match the
    target marginal distributions.
    """
    weights = np.ones(samples.shape[0])
    gofs = []
    gofs_full = []

    unique_codes = list(distributions.keys())  # [::-1]

    for k in tqdm(
        range(niterations),
        desc="Iterations",
        leave=False,  # , disable=1 - progress
    ):
        gofs.append([])
        if k == (niterations - 1):
            weights_second_last_iteration = weights.copy()
            weights_to_average = []

        for j, unique_code in enumerate(unique_codes):
            unique_code_weights, our_values_bin_idx = get_unique_code_weights(
                unique_code, distributions, samples, weights, j, k
            )
            if k == (niterations - 1):
                weights_to_average.append(unique_code_weights[our_values_bin_idx])

            weights *= unique_code_weights[our_values_bin_idx]

            gof = ((unique_code_weights[1:-1] - 1) ** 2).sum()
            gofs[-1].append(gof)

            gofs_full.append([unique_code])
            for unique_code_check in unique_codes:
                unique_code_check_weights, _ = get_unique_code_weights(
                    unique_code_check, distributions, samples, weights, 1, 1
                )
                gof = ((unique_code_check_weights[1:-1] - 1) ** 2).sum()
                gofs_full[-1].append(gof)

    weights_stacked = np.vstack(weights_to_average).mean(axis=0)
    weights_final = weights_stacked * weights_second_last_iteration

    gofs_full.append(["Final iteration"])
    for unique_code_check in unique_codes:
        unique_code_check_weights, _ = get_unique_code_weights(
            unique_code_check, distributions, samples, weights_final, 1, 1
        )
        gof = ((unique_code_check_weights[1:-1] - 1) ** 2).sum()
        gofs_full[-1].append(gof)

    return (
        weights_final,
        pd.DataFrame(np.array(gofs), columns=unique_codes),
        pd.DataFrame(np.array(gofs_full), columns=["Target marginal", *unique_codes]),
    )


def get_unique_code_weights(  # noqa: PLR0913
    unique_code, distributions, samples, weights, j, k
):
    """
    Calculate and return the weights for each bin

    Calculate and return the weights for each bin of a unique code's
    sample distribution, based on assessed ranges and
    existing sample weights.

    Parameters
    ----------
    unique_code : hashable
        The key identifying the distribution and samples to process.
    distributions : dict
        Dictionary containing distribution information for each unique code.
        Each entry should have "bins" (array-like) and "values" (array-like).
    samples : dict
        Dictionary containing sample arrays for each unique code.
    weights : np.ndarray
        Array of weights corresponding to the samples for the given unique code.
    j : int
        Index or flag used for assertion checks (typically for debugging or validation).
    k : int
        Index or flag used for assertion checks (typically for debugging or validation).

    Returns
    -------
    unique_code_weights : np.ndarray
        Array of weights for each bin, including underflow and overflow bins.
    our_values_bin_idx : np.ndarray
        Array of bin indices for each sample in `samples[unique_code]`,
        as returned by `np.digitize`.

    Notes
    -----
    - The first and last elements of `unique_code_weights`
      correspond to underflow and overflow bins, respectively.
    - If a bin in the assessed range has no samples, its weight is set to zero.
    - If a bin has no existing weighted samples, its weight is set to one.
    - The function asserts that the sum of weighted bin counts matches
      the sum of sample bin counts when `j == 0` and `k == 0`.
    """
    bin_edges = distributions[unique_code]["bins"]
    our_values = samples[unique_code].copy()
    our_values_bin_counts, bin_edges_np = np.histogram(our_values, bins=bin_edges)
    np.testing.assert_allclose(bin_edges, bin_edges_np)
    assessed_ranges_bin_counts, _ = np.histogram(
        distributions[unique_code]["values"], bins=bin_edges
    )
    # print(our_values)
    # print(bin_edges)
    # print(our_values.max())
    our_values_bin_idx = np.digitize(our_values, bins=bin_edges)

    # weighted count of samples in each bin (digitize index i + 1 is bin i)
    nbins = our_values_bin_counts.shape[0]
    existing_weighted_bin_counts = np.bincount(
        our_values_bin_idx, weights=weights, minlength=nbins + 2
    )[1 : nbins + 1]
    # print(k)
    # print(j)
    if np.equal(j, 0) and np.equal(k, 0):
        # print(existing_weighted_bin_counts)
        # print(our_values_bin_counts)
        # print(our_values_bin_idx)
        # print(weights)
        np.testing.assert_equal(
            existing_weighted_bin_counts.sum(), our_values_bin_counts.sum()
        )

    unique_code_weights = np.nan * np.zeros(bin_edges.shape[0] + 1)

    # existing_weighted_bin_counts[0] refers to samples outside the
    # assessed range's lower bound. Accordingly, if `our_values` was
    # digitized into a bin idx of zero, it should get a weight of zero.
    unique_code_weights[0] = 0
    # Similarly, if `our_values` was digitized into a bin idx greater
    # than the number of bins then it was outside the assessed range
    # so get a weight of zero.
    unique_code_weights[-1] = 0

    for i in range(1, our_values_bin_counts.shape[0] + 1):
        # the histogram idx is one less because digitize gives values in the
        # range bin_edges[0] <= x < bin_edges[1] a digitized index of 1
        histogram_idx = i - 1
        if np.equal(assessed_ranges_bin_counts[histogram_idx], 0):
            unique_code_weights[i] = 0
        elif np.equal(existing_weighted_bin_counts[histogram_idx], 0):
            # other variables force this box to be zero so just fill it with
            # one
            unique_code_weights[i] = 1
        else:
            unique_code_weights[i] = (
                assessed_ranges_bin_counts[histogram_idx]
                / existing_weighted_bin_counts[histogram_idx]
            )

    return unique_code_weights, our_values_bin_idx


def weight_ensemble_and_draw(  # noqa: PLR0913
    constraint_config,
    file_endstring,
    output_ensemble_size=500,
    plot_pam_distributions=True,
    targ_paramat_fname=None,
    draw_seed=10099,
):
    """
    Reweights an ensemble of samples based on constraints,

    Reweights an ensemble of samples based on constraints,
    draws a new ensemble, and optionally plots parameter distributions.

    This function loads target and parameter matrices from HDF5 files,
    applies constraints to reweight the ensemble, and draws
    a specified number of samples according to the computed weights.
    It can also plot the parameter distributions before and after reweighting.
    The selected samples and their configuration are saved to a JSON file.

    Parameters
    ----------
    constraint_config : dict
        Configuration dictionary specifying constraints and variable names
        for reweighting.
    file_endstring : str
        Suffix string used to locate input and output files.
    output_ensemble_size : int, optional
        Number of samples to draw for the output ensemble (default is 500).
    plot_pam_distributions : bool, optional
        If True, plots parameter distributions before and after
        reweighting (default is True).
    targ_paramat_fname : str, optional
        Target/parameter HDF5 file in the output directory (default
        ``data_all_targs_paramats{file_endstring}.h5``).
    draw_seed : int, optional
        Seed for the weighted draw (default 10099).

    Returns
    -------
    None
        The function saves the drawn samples and their configuration
        to ``draw_samples_{n}{file_endstring}.json``, with the weights
        (``..._weights.npz``) and a manifest (``..._manifest.json``) that
        ``reproducible_draw.verify_draw`` checks the draw against.

    Raises
    ------
    AssertionError
        If the input ensemble size is not greater than the output
        ensemble size, or if the number of effective samples is
        less than the output ensemble size.
    """
    print("Doing reweighting...")

    output_dir = os.path.join(get_project_root(), "output")
    if targ_paramat_fname is None:
        targ_paramat_fname = f"data_all_targs_paramats{file_endstring}.h5"
    print(f"Weighting ensmble using target data in {targ_paramat_fname}")

    store = pd.HDFStore(os.path.join(output_dir, targ_paramat_fname), "r")
    targ = store["targ"]
    parammat = store["parammat"]

    store.close()
    input_ensemble_size = targ.shape[0]

    if input_ensemble_size <= output_ensemble_size:
        raise AssertionError(  # noqa: TRY003
            "Input ensemble post pruning too small"
        )
    data_in_dict = {}
    samples = {}
    ar_distributions = {}
    for varnum, constraint in enumerate(constraint_config["Varname_short"]):
        # print(targ)
        # print(constraint)
        ##print(constraint_config["Variable Name"][varnum])
        # stored targets can be object dtype, which makes binning ~10x slower
        data_in_dict[constraint] = targ[
            constraint_config["Variable Name"][varnum]
        ].to_numpy(dtype=float)
        samples = add_entry_to_sample_distributions(
            samples=samples, constraint_config=constraint_config, varnum=varnum
        )
        ar_distributions[constraint] = {}
        ar_distributions[constraint]["bins"] = np.histogram(
            samples[constraint], bins=100, density=True
        )[1]
        ar_distributions[constraint]["values"] = samples[constraint]

    accepted = pd.DataFrame(
        data_in_dict,
        index=np.arange(targ.shape[0]),
    )
    niterations = 60
    weights, gofs, gofs_full = calculate_sample_weights(
        ar_distributions, accepted, niterations=niterations
    )

    if plot_pam_distributions:  # pragma: no cover
        pam_plotting(parammat, name_epithet=f"post1{file_endstring}")
        pam_plotting(
            parammat,
            weights=np.minimum(weights, 1),
            name_epithet=f"post2{file_endstring}",
        )
    effective_samples = int(np.floor(np.sum(np.minimum(weights, 1))))
    print("Number of effective samples:", effective_samples)

    if not effective_samples >= output_ensemble_size:
        raise AssertionError(  # noqa: TRY003
            "Not enough effective samples to draw the requested number of samples"
        )

    ids_fname = f"valid_sample_ids_all_chunks{file_endstring}.npy"
    all_ids = np.load(os.path.join(output_dir, ids_fname), allow_pickle=True)
    drawn = weighted_draw(all_ids, weights, output_ensemble_size, draw_seed)

    draw_name = f"draw_samples_{output_ensemble_size}{file_endstring}"
    write_weights_and_manifest(
        os.path.join(output_dir, draw_name),
        all_ids,
        weights,
        drawn,
        draw_seed,
        constraint_config,
        inputs={
            "targ_paramat": os.path.join(output_dir, targ_paramat_fname),
            "sample_ids": os.path.join(output_dir, ids_fname),
        },
        extra={"niterations": niterations},
    )
    make_config_distro_json(
        parammat.iloc[drawn, :].to_numpy().transpose(),
        parammat.columns,
        f"{draw_name}.json",
        index_list=all_ids[drawn],
        output_dir=output_dir,
    )
