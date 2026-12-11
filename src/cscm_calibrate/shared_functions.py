"""
Shared functionality for cscm_calibrate package.
"""

import json
import os
import sys
import glob
import warnings

import numpy as np
import pandas as pd

# Get path to ciceroscm - one level up from project root
cscm_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "ciceroscm")
)

sys.path.insert(0, os.path.join(cscm_path, "src"))

from ciceroscm.carbon_cycle.carbon_cycle_mod import (  # noqa: E402
    CARBON_CYCLE_MODEL_REQUIRED_PAMSET,
)
from ciceroscm.parallel._configdistro import (  # noqa: E402
    ordering_standard_forc,
)

SIGMA_TO_90PERCENT = 1.6448536269514722

varname_short_mapping = {
    "Heat Content|Ocean": "OHC",
    "Surface Air Ocean Blended Temperature Change": "GMST",
    "Effective Radiative Forcing|Anthropogenic|Aerosol": "ERFaer",
    "Atmospheric Concentrations|CO2": "CO2conc",
    "Carbon Flux|Ocean": "Oceancarbon",
    "Carbon Flux|Land": "Biocarbon",
}

RCMIP_NAME_MAPPING = {
    "Global Mean Surface Temperature (GMST)": "Surface Air Ocean Blended Temperature Change",  # noqa: E501
    "Ocean Heat Content|Global|Total": "Heat Content|Ocean",
    "Carbon Flux to Oceans": "Carbon Flux|Ocean",
    "Carbon Flux to Land": "Carbon Flux|Land",
    "Effective Radiative Forcing|Aerosols": "Effective Radiative Forcing|Anthropogenic|Aerosol",
}

# ECS, TCR and TCRE are defined on near-surface air temperature (GSAT), as in the ESMs and the
# AR7 assessment; the historical GMST target stays on the blended temperature, as observed.
IDEALISED_TEMP_VAR = "Surface Air Temperature Change"


def get_project_root():
    """Get the project root directory (where this package is installed)."""
    # Go up from src/cscm_calibrate/ to the project root
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def rmse(obs, mod):
    """
    Calculate the Root Mean Square Error (RMSE) between observed and modeled values.

    Parameters
    ----------
    obs : array-like
        Array of observed values.
    mod : array-like
        Array of modeled or predicted values.

    Returns
    -------
    float
        The root mean square error between the observed and modeled values.

    Notes
    -----
    Both `obs` and `mod` must be of the same length.

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.array([1.0, 2.0, 3.0])
    >>> mod = np.array([1.1, 1.9, 3.2])
    >>> round(rmse(obs, mod), 8)
    np.float64(0.14142136)
    """
    return np.sqrt(np.mean((obs - mod) ** 2))


def make_config_distro_json(  # noqa: PLR0913
    matrix, parameter_names, json_name, indexer_pre="", index_list=None, output_dir=None
):
    """
    Generate a JSON file containing a list of configuration dictionaries

    Generate a JSON file containing a list of configuration dictionaries
    based on the provided parameter matrix.

    Parameters
    ----------
    matrix : np.ndarray
        A 2D numpy array where each column represents a set of
        parameter values for a configuration.
    parameter_names : list of str
        List of parameter names corresponding to the rows of the matrix.
    json_name : str
        The name of the output JSON file (will be saved in the 'data/' directory).
    indexer_pre : str, optional
        Prefix to use for generating index names if `index_list`
        is not provided (default is an empty string).
    index_list : list of str, optional
        List of index names for each configuration.
        If None, index names are generated using `indexer_pre`.

    Returns
    -------
    None
        The function writes the configuration list to a JSON file
        and does not return anything.

    Notes
    -----
    The function expects the global variables `ordering_standard_forc` and
    `CARBON_CYCLE_MODEL_REQUIRED_PAMSET`to be defined elsewhere in the code.
    Each configuration dictionary contains three parameter sets
    ('pamset_udm', 'pamset_emiconc', 'pamset_carbon') and an 'Index' field.
    """
    config_list = [None] * matrix.shape[1]

    if index_list is None:  # pragma: no cover
        index_list = [f"{indexer_pre}{i}" for i in range(matrix.shape[1])]

    for i in range(len(config_list)):
        pamset_udm = {
            "threstemp": 7.0,
            "lm": 40,
            "ldtime": 12,
        }
        pamset_emiconc = {
            "qbmb": 0,
        }
        pamset_carbon = {"solubility_limit": 0.1, "ml_t_half": 0.0}
        for j, pam in enumerate(parameter_names):
            value = matrix[j, i]
            if pam in ordering_standard_forc:
                pamset_udm[pam] = value
            elif pam in CARBON_CYCLE_MODEL_REQUIRED_PAMSET:
                pamset_carbon[pam] = value
            elif pam.startswith(("rb_", "rs_")):
                pamset_carbon[pam] = value
            else:
                pamset_emiconc[pam] = value
        config_list[i] = {
            "pamset_udm": pamset_udm.copy(),
            "pamset_emiconc": pamset_emiconc.copy(),
            "pamset_carbon": pamset_carbon.copy(),
            "Index": index_list[i],
        }
    if output_dir is None:  # pragma: no cover
        output_dir = os.path.join(get_project_root(), "output")
    with open(os.path.join(output_dir, json_name), "w", encoding="utf-8") as wfile:
        json.dump(config_list, wfile)


def make_constraints_config_from_RCMIP_csv(constraints_from_RCMIP):
    """
    Read constraint data from a CSV file and writes it to a JSON file.

    Parameters
    ----------
    constraints_from_RCMIP : str
        Path to the input CSV file containing constraint data.
    output_json_name : str
        Name of the output JSON file to write the constraints to.

    Returns
    -------
    None
        The function writes the constraints to a JSON file and does not return anything.
    """
    constraints_df = pd.read_csv(constraints_from_RCMIP)
    constraints_dict = {
        "Variable Name": [],
        "Varname_short": [],
        "Yearstart_norm": [],
        "Yearend_norm": [],
        "Yearstart_change": [],
        "Yearend_change": [],
        "Central Value": [],
        "lower_sigma": [],
        "upper_sigma": [],
        "run_experiments": [],
    }
    for rownum, row in constraints_df.iterrows():
        varname = row["Variable"]
        if varname in RCMIP_NAME_MAPPING:
            varname = RCMIP_NAME_MAPPING[varname]
        constraints_dict["Variable Name"].append(varname)
        if varname in varname_short_mapping:
            constraints_dict["Varname_short"].append(varname_short_mapping[varname])
        else:
            constraints_dict["Varname_short"].append(varname)
        print(row)
        constraints_dict["run_experiments"].append("historical")
        base_years = row["Baseline_period"].split("-")
        const_years = row["Constraint_period"].split("-")
        try:
            constraints_dict["Yearstart_norm"].append(int(base_years[0]))
            constraints_dict["Yearend_norm"].append(int(base_years[1]))
        except ValueError:  # pragma: no cover
            constraints_dict["Yearstart_norm"].append(1750)
            constraints_dict["Yearend_norm"].append(1750)
        constraints_dict["Yearstart_change"].append(int(const_years[0]))
        constraints_dict["Yearend_change"].append(int(const_years[1]))
        if "Central_estimate" in row:
            central = float(row["Central_estimate"])
        else:
            central = float(row["50th"])
        constraints_dict["Central Value"].append(central)
        if "Lower_bound" in row:
            lower_bound = float(row["Lower_bound"])
        else:
            lower_bound = float(row["5th"])
        constraints_dict["lower_sigma"].append(
            (central - lower_bound) / SIGMA_TO_90PERCENT
        )
        if "Upper_bound" in row:
            upper_bound = float(row["Upper_bound"])
        else:            
            upper_bound = float(row["95th"])
        constraints_dict["upper_sigma"].append(
            (upper_bound - central) / SIGMA_TO_90PERCENT
        )

    print(constraints_dict)
    # Convert to DataFrame for compatibility with run_prior_ensemble
    return pd.DataFrame(constraints_dict)


def make_dataframe_of_zeros(varname, start_year, end_year):
    """
    Create a DataFrame with a single column of zeros and an index of years.

    Used to send empty dataframes for natural emission of CH4 and N2O
    """
    years = np.arange(start_year, end_year + 1)
    data = np.zeros(len(years))
    df = pd.DataFrame(data=data, index=years, columns=[varname])
    df.index.name="year"
    return df

def compute_ecs_gregory(abrupt_data, start_year, end_year, temp_var=IDEALISED_TEMP_VAR):
    """
    Compute the Equilibrium Climate Sensitivity (ECS) using the Gregory method.

    Parameters
    ----------
    abrupt_data : pd.DataFrame
        DataFrame containing the output from an abrupt 4xCO2 simulation.
        Must have a 'variable' column, a 'run_id' column, and integer year
        columns.  The two required variables are *temp_var* and
        ``"Heat Content|Ocean"``.
    start_year : int
        First year (inclusive) to include in the Gregory regression.
    end_year : int
        Last year (inclusive) to include in the Gregory regression.
    temp_var : str
        Temperature variable to regress on; GSAT (``IDEALISED_TEMP_VAR``) by default.

    Returns
    -------
    pd.Series
        ECS values (°C for a 2×CO₂ doubling) indexed by ``run_id``.
    """
    ohc_var  = "Heat Content|Ocean"

    id_col = "run_id" if "run_id" in abrupt_data.columns else "ensemble_member"
    year_cols = [c for c in abrupt_data.columns if str(c).isdigit()]

    def _get_ts(variable):
        rows = abrupt_data[abrupt_data["variable"] == variable]
        ts = rows.set_index(id_col)[year_cols]
        ts.columns = ts.columns.astype(int)
        return ts.apply(pd.to_numeric, errors="coerce")

    temp_ts = _get_ts(temp_var)
    ohc_ts  = _get_ts(ohc_var)

    years = sorted(y for y in temp_ts.columns if start_year <= y <= end_year)
    # start_year is the first forced year: measure from the year before (the unforced state)
    # when the run has it, otherwise the first-year jump is lost and ECS comes out 5-10% low.
    if start_year - 1 in temp_ts.columns:
        years = [start_year - 1] + years

    temp = temp_ts[years].values   # (n_members, n_years)
    ohc  = ohc_ts[years].values

    delta_t = temp - temp[:, [0]]             # anomaly relative to the first year used
    N       = np.diff(ohc, axis=1)            # annual OHC change ≈ TOA imbalance
    delta_t_N = delta_t[:, 1:]               # aligned with N

    ecs_vals = []
    for i in range(len(temp_ts)):
        dT, n = delta_t_N[i], N[i]
        mask  = np.isfinite(dT) & np.isfinite(n)
        if mask.sum() < 10:
            ecs_vals.append(np.nan)
            continue
        slope, intercept = np.polyfit(dT[mask], n[mask], 1)
        if slope >= 0:
            ecs_vals.append(np.nan)   # unphysical feedback
            continue
        ecs_vals.append(-intercept / slope / 2.0)
    series = pd.Series(ecs_vals,name="ECS")
    series.index.set_names("run_id", inplace=True)
    return series


def find_missing_chunks(existing_chunks, total_chunks):
    """
    Find missing chunk indices given existing chunk files.

    Parameters
    ----------
    existing_chunks : list of int
        List of existing chunk indices.
    total_chunks : int
        Total number of chunks that should exist.

    Returns
    -------
    list of int
        List of missing chunk indices.
    """
    return [i for i in range(total_chunks) if i not in existing_chunks]


def make_list_of_chunks_to_run(output_dir, file_search_regexp, num_chunks):
    """
    Make a list of chunks to run based on existing files in the output directory.

    Parameters
    ----------
    output_dir : str
        Directory where output files are stored.
    file_search_regexp : str
        Regular expression to search for existing files corresponding to chunks.
    num_chunks : int
        Total number of chunks that need to be run.
    file_endstring : str, optional
        String that is expected at the end of the file names (default is an empty string).

    Returns
    -------
    list of int
        List of chunk indices that still need to be run (i.e., for which no existing file was found).
    """

    sample_dumps_existing = glob.glob(
            f"{output_dir}/{file_search_regexp}"
        )
    if len(sample_dumps_existing) > 0:
        sample_dumps_existing = [
            int(fpath.split("_")[-1].split(".")[0])
            for fpath in sample_dumps_existing
        ]
        sample_dumps_existing.sort()
        sample_max = sample_dumps_existing[-1]
        if len(sample_dumps_existing) > sample_max:
            to_run = range(sample_max + 1, num_chunks)
        else:
            to_run = find_missing_chunks(sample_dumps_existing, num_chunks)
    else:
        to_run = range(num_chunks)

    return to_run

def merge_dicts(dc):
    x = dc["pamset_udm"]
    y = dc["pamset_emiconc"]
    w = dc["pamset_carbon"]
    z = x.copy()
    z.update(y)
    z.update(w)
    return z

def store_h5_data(pdict, targ, output_dir, file_midstring):

    mdict = [merge_dicts(d) for d in pdict]
    pmat = pd.DataFrame(mdict)

    parammat = pmat.loc[:, (pmat != pmat.iloc[0]).any()]

    h5_file = os.path.join(output_dir, f"data_{file_midstring}.h5")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
        store = pd.HDFStore(h5_file)
        store["targ"] = targ
        store["parammat"] = parammat
        store.close()