from __future__ import annotations

import copy
import json
import sys
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR.parent / "ciceroscm" / "src"))

from ciceroscm.parallel.cscmparwrapper import CSCMParWrapper
from ciceroscm.carbon_cycle.carbon_cycle_mod import CarbonCycleModel

from run_full_rcmip_protocol import (
	make_scenariodata_argdict,
	read_output_variables_from_protocol,
)

from cscm_calibrate.set_up_calibration_configs_and_run import define_scendata_for_scm


INPUT_DIR = "/div/no-backup-nac/users/masan/GRAFITE/temp_indata/"
CONFIG_NAME = "draw_samples_delta_aero_and_efficacy_wide_lambda_500"
CONFIG_PATH = PROJECT_DIR / "draw_samples_archive" / f"{CONFIG_NAME}.json"


INPUT_FILENAME = f"1pctCO2_rcmip_{CONFIG_NAME}.csv"
EXCEEDANCE_THRESHOLDS_PG_C = [750, 1000, 2000]
#INPUT_DIR = "/home/masan/temp/rcmip_inputs_cscm/"

OUTPATH_MAIN = "out_file_dump"
MAX_WORKERS = 20
SCENARIOS_TO_RUN = (
	"esm-hist-ext",
	"esm-hist-ext-CO2pulse",
	"esm-hist-ext-cdr-pulse",
	"esm-pi-pulse500-bgc",
	"esm-up2p0",
	"esm-up2p0gwl2p0",
	"esm-up2p0gwl4p0",
	"esm-up2p0-gwl2p0-50y-dn2p0",
	"esm-up2p0-gwl4p0-50y-dn2p0",
	"esm-up2p0-gwl4p0-50y-dn2p0-gwl2p0",
	"hist-ext-carbon",
	"hist-ext-climstep-carbon",
	"abrupt-2xCO2-bgc",
	"abrupt-2xCO2-rad",
	"hist-co2-bgc",
)
LIMIT_RUNS: int | None = None


@dataclass(frozen=True)
class ScenarioDefinition:
	name: str
	parents: tuple[str, ...]
	strategy: str
	duration: int
	branch_peak: float | None = None
	return_target: float | None = None
	pulse_pg_c: float | None = None
	zero_years: int = 0


SCENARIO_DEFINITIONS = {
	"esm-hist-ext": ScenarioDefinition(
		name="esm-hist-ext",
		parents=("hist-ext",),
		strategy="compatible-emissions",
		duration=751,
	),
	"esm-hist-ext-CO2pulse": ScenarioDefinition(
		name="esm-hist-ext-CO2pulse",
		parents=("hist-ext",),
		strategy="emissions-pulse",
		duration=751,
		pulse_pg_c=100.0,
	),
	"esm-hist-ext-cdr-pulse": ScenarioDefinition(
		name="esm-hist-ext-cdr-pulse",
		parents=("hist-ext",),
		strategy="emissions-pulse",
		duration=751,
		pulse_pg_c=-100.0,
	),
	"esm-pi-pulse500-bgc": ScenarioDefinition(
		name="esm-pi-pulse500-bgc",
		parents=("esm-pi-pulse500",),
		strategy="carbon-bgc",
		duration=751,
	),
	"esm-up2p0": ScenarioDefinition(
		name="esm-up2p0",
		parents=("esm-flat10",),
		strategy="tipmip-up",
		duration=500,
	),
	"esm-up2p0gwl2p0": ScenarioDefinition(
		name="esm-up2p0gwl2p0",
		parents=("esm-flat10", "esm-up2p0"),
		strategy="tipmip-stabilise",
		duration=1000,
		branch_peak=2.0,
	),
	"esm-up2p0gwl4p0": ScenarioDefinition(
		name="esm-up2p0gwl4p0",
		parents=("esm-flat10", "esm-up2p0"),
		strategy="tipmip-stabilise",
		duration=1000,
		branch_peak=4.0,
	),
	"esm-up2p0-gwl2p0-50y-dn2p0": ScenarioDefinition(
		name="esm-up2p0-gwl2p0-50y-dn2p0",
		parents=("esm-flat10", "esm-up2p0"),
		strategy="tipmip-overshoot",
		duration=1000,
		branch_peak=2.0,
		return_target=0.0,
		zero_years=50,
	),
	"esm-up2p0-gwl4p0-50y-dn2p0": ScenarioDefinition(
		name="esm-up2p0-gwl4p0-50y-dn2p0",
		parents=("esm-flat10", "esm-up2p0"),
		strategy="tipmip-overshoot",
		duration=1000,
		branch_peak=4.0,
		return_target=0.0,
		zero_years=50,
	),
	"esm-up2p0-gwl4p0-50y-dn2p0-gwl2p0": ScenarioDefinition(
		name="esm-up2p0-gwl4p0-50y-dn2p0-gwl2p0",
		parents=("esm-flat10", "esm-up2p0"),
		strategy="tipmip-overshoot",
		duration=1000,
		branch_peak=4.0,
		return_target=2.0,
		zero_years=50,
	),
	"hist-ext-carbon": ScenarioDefinition(
		name="hist-ext-carbon",
		parents=("hist-ext",),
		strategy="carbon-climate",
		duration=751,
	),
	"hist-ext-climstep-carbon": ScenarioDefinition(
		name="hist-ext-climstep-carbon",
		parents=("hist-ext",),
		strategy="carbon-climate-step",
		duration=751,
	),
	"abrupt-2xCO2-bgc": ScenarioDefinition(
		name="abrupt-2xCO2-bgc",
		parents=("abrupt-2xCO2",),
		strategy="carbon-bgc",
		duration=751,
	),
	"abrupt-2xCO2-rad": ScenarioDefinition(
		name="abrupt-2xCO2-rad",
		parents=("abrupt-2xCO2",),
		strategy="carbon-rad",
		duration=751,
	),
	"hist-co2-bgc": ScenarioDefinition(
		name="hist-co2-bgc",
		parents=("hist-co2",),
		strategy="carbon-bgc",
		duration=751,
	),
}

TARGET_SCENARIOS = tuple(SCENARIO_DEFINITIONS)
TEMPERATURE_VARIABLE = "Surface Air Ocean Blended Temperature Change"
CO2_CONCENTRATION_VARIABLE = "Atmospheric Concentrations|CO2"


def normalize_scenario_name(name: str) -> str:
	return name.strip()


def get_scenario_definition(name: str) -> ScenarioDefinition:
	normalized = normalize_scenario_name(name)
	try:
		return SCENARIO_DEFINITIONS[normalized]
	except KeyError as exc:
		raise ValueError(f"Unknown special scenario: {name!r}") from exc


def load_draw_samples(json_file_path: Path) -> dict[str, dict]:
	with json_file_path.open(encoding="utf-8") as file:
		entries = json.load(file)
	configs = {str(entry["Index"]): entry for entry in entries}
	if len(configs) != len(entries):
		raise ValueError(f"Duplicate Index values in {json_file_path}")
	return configs


def get_config_for_run(configs: dict[str, dict], run_id: object) -> dict:
	try:
		return copy.deepcopy(configs[str(run_id)])
	except KeyError as exc:
		raise ValueError(f"No sampled configuration found for run_id {run_id!r}") from exc


def output_path_for_scenario(scenario: str) -> Path:
	return SCRIPT_DIR / OUTPATH_MAIN / f"{normalize_scenario_name(scenario)}_rcmip_{CONFIG_NAME}.csv"


def load_experiment_output(scenario: str) -> pd.DataFrame:
	path = output_path_for_scenario(scenario)
	if not path.exists():
		raise FileNotFoundError(
			f"Required parent output for {scenario!r} does not exist: {path}"
		)
	df = pd.read_csv(path)
	if "Unnamed: 0" in df:
		df = df.drop(columns=["Unnamed: 0"])
	return df


def existing_output_is_complete(scenario: str) -> bool:
	path = output_path_for_scenario(scenario)
	if not path.exists():
		return False
	print(f"Skipping {scenario}: output already exists at {path}")
	return True

def _find_input_file() -> Path:
	"""Locate the requested input CSV, preferring the rcmip subfolder."""
	script_dir = Path(__file__).resolve().parent
	candidates = [
		script_dir / "rcmip" / INPUT_FILENAME,
		script_dir / OUTPATH_MAIN / INPUT_FILENAME,
	]
	for candidate in candidates:
		if candidate.exists():
			return candidate
	raise FileNotFoundError(
		f"Could not find {INPUT_FILENAME} in rcmip/ or {OUTPATH_MAIN} under {script_dir}"
	)


def _get_year_columns(df: pd.DataFrame) -> list[str]:
	return [col for col in df.columns if str(col).isdigit()]


def build_cumulative_emissions_rows(df: pd.DataFrame) -> pd.DataFrame:
	year_cols = _get_year_columns(df)
	emissions_co2 = df.loc[df["variable"] == "Emissions|CO2"].copy()
	temp_values = df.loc[df["variable"] == "Surface Air Ocean Blended Temperature Change"].copy()
	conc_values = df.loc[df["variable"] == "Atmospheric Concentrations|CO2"].copy()
	print(f"Number of Emissions|CO2 rows: {len(emissions_co2)}")

	cumulative_rows = emissions_co2.copy()
	cumulative_rows["variable"] = "Cumulative Emissions|CO2"
	cumulative_rows["unit"] = "Pg_C"
	cumulative_rows[year_cols] = cumulative_rows[year_cols].cumsum(axis=1)

	return pd.concat([emissions_co2, cumulative_rows, temp_values, conc_values], ignore_index=True)


def _first_exceedance_year(cumulative_series: pd.Series, threshold: float) -> str | None:
	for year, value in cumulative_series.items():
		if value > threshold:
			return year
	return None


def build_threshold_rows_and_exceedance_years(
	df_with_cumulative: pd.DataFrame,
	thresholds: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
	year_cols = _get_year_columns(df_with_cumulative)
	new_rows: list[pd.Series] = []
	exceedance_records: list[dict] = []

	for run_id, run_df in df_with_cumulative.groupby("run_id", sort=False):
		emissions_rows = run_df.loc[run_df["variable"] == "Emissions|CO2"]
		cumulative_rows = run_df.loc[run_df["variable"] == "Cumulative Emissions|CO2"]
		if emissions_rows.empty or cumulative_rows.empty:
			continue

		emissions_row = emissions_rows.iloc[0].copy()
		cumulative_row = cumulative_rows.iloc[0][year_cols]

		for threshold in thresholds:
			exceed_year = _first_exceedance_year(cumulative_row, threshold)
			exceedance_records.append(
				{
					"run_id": run_id,
					"threshold_pg_c": threshold,
					"exceedance_year": exceed_year,
					"conclude_sumulation_year": np.min((int(exceed_year) + 500, 2500))
				}
			)

			new_row = emissions_row.copy()
			new_row["variable"] = f"Emissions|CO2|Until {int(threshold)} Pg_C"
			#new_row["threshold_pg_c"] = threshold
			#new_row["exceedance_year"] = exceed_year

			if exceed_year is None:
				new_row[year_cols] = 0.0
			else:
				exceed_idx = year_cols.index(exceed_year)
				new_row[year_cols[exceed_idx + 1 :]] = 0.0

			new_rows.append(new_row)

	threshold_rows_df = pd.DataFrame(new_rows)
	exceedance_years_df = pd.DataFrame(exceedance_records)
	return threshold_rows_df, exceedance_years_df


def get_threshold_emissions_year_values(run_group_df: pd.DataFrame, threshold: float) -> pd.Series:
	"""
	From one grouped run dataframe, return year-column values for:
	"Emissions|CO2 Until {threshold} Pg_C".
	"""
	year_cols = _get_year_columns(run_group_df)
	target_variable = f"Emissions|CO2|Until {int(threshold)} Pg_C"
	row = run_group_df.loc[run_group_df["variable"] == target_variable]

	if row.empty:
		raise ValueError(
			f"Could not find variable '{target_variable}' in grouped dataframe for run_id "
			f"{run_group_df['run_id'].iloc[0]}"
		)
	tot_values = np.zeros(751)
	tot_values[: len(year_cols)] = row.iloc[0][year_cols].values
	#sys.exit(4)
	return tot_values


def get_variable_data_as_timeseries(
	run_group_df: pd.DataFrame, target_variable: str
) -> pd.Series:
	"""
	From one grouped run dataframe, return year-column values for:
	"Emissions|CO2 Until {threshold} Pg_C".
	"""
	year_cols = _get_year_columns(run_group_df)
	row = run_group_df.loc[run_group_df["variable"] == target_variable]

	if row.empty:
		raise ValueError(
			f"Could not find variable '{target_variable}' in grouped dataframe for run_id "
			f"{run_group_df['run_id'].iloc[0]}"
		)
	return pd.Series(
		row.iloc[0][year_cols].to_numpy(dtype=float),
		index=pd.Index(year_cols, dtype=int),
		name=target_variable,
	)


def get_run_group(df: pd.DataFrame, run_id: object) -> pd.DataFrame:
	run_df = df.loc[df["run_id"].astype(str) == str(run_id)]
	if run_df.empty:
		raise ValueError(f"No rows found for run_id {run_id!r}")
	return run_df


def get_common_year_index(*series: pd.Series) -> pd.Index:
	years = set(series[0].index)
	for item in series[1:]:
		years.intersection_update(item.index)
	return pd.Index(sorted(years), dtype=int)


def align_series(*series: pd.Series) -> tuple[pd.Series, ...]:
	years = get_common_year_index(*series)
	if years.empty:
		raise ValueError("Experiment inputs have no years in common")
	return tuple(item.reindex(years) for item in series)


def iter_common_run_ids(configs: dict[str, dict], *dataframes: pd.DataFrame):
	config_run_ids = set(configs)
	for df in dataframes:
		parent_run_ids = set(df["run_id"].astype(str))
		missing_run_ids = config_run_ids.difference(parent_run_ids)
		extra_run_ids = parent_run_ids.difference(config_run_ids)
		if missing_run_ids or extra_run_ids:
			raise ValueError(
				"Parent output and sampled configurations do not match: "
				f"missing {len(missing_run_ids)} and "
				f"{len(extra_run_ids)} unexpected run IDs"
			)
	for run_id in sorted(config_run_ids):
		yield run_id


def parallel_map_member_tasks(task, task_inputs, max_workers: int):
	if max_workers < 1:
		raise ValueError("max_workers must be at least 1")
	if max_workers == 1:
		return [task(task_input) for task_input in task_inputs]
	with ProcessPoolExecutor(max_workers=max_workers) as executor:
		return list(executor.map(task, task_inputs))


def first_threshold_year(series: pd.Series, threshold: float) -> int:
	matches = series.loc[series >= threshold]
	if matches.empty:
		raise ValueError(f"No year reaches the warming threshold {threshold}")
	return int(matches.index[0])


def first_return_year(series: pd.Series, target: float, after_year: int) -> int:
	matches = series.loc[(series.index >= after_year) & (series <= target)]
	if matches.empty:
		raise ValueError(f"No year at or after {after_year} returns to {target}")
	return int(matches.index[0])


def add_annual_pulse(
	emissions: pd.Series, year: int, pulse_pg_c: float
) -> pd.Series:
	if year not in emissions.index:
		raise ValueError(f"Pulse year {year} is outside the emissions time axis")
	pulsed = emissions.copy()
	pulsed.loc[year] += pulse_pg_c
	return pulsed


def add_temperature_step(
	temperature: pd.Series, year: int, step: float
) -> pd.Series:
	adjusted = temperature.copy()
	adjusted.loc[adjusted.index >= year] += step
	return adjusted


def calculate_tcre_and_emissions_rate(
	temperature: pd.Series, annual_emissions: pd.Series
) -> tuple[float, float]:
	temperature, annual_emissions = align_series(temperature, annual_emissions)
	nonzero_years = annual_emissions.index[annual_emissions != 0]
	if nonzero_years.empty:
		raise ValueError("Cannot derive TCRE from an emissions-free experiment")
	emissions_start = int(nonzero_years[0])
	period_start = emissions_start + 89
	period_end = emissions_start + 109
	period = (temperature.index >= period_start) & (temperature.index <= period_end)
	if not period.any():
		raise ValueError("esm-flat10 does not cover simulation years 90-110")
	mean_warming = float(temperature.loc[period].mean())
	mean_cumulative_emissions = float(annual_emissions.cumsum().loc[period].mean())
	if mean_cumulative_emissions == 0:
		raise ValueError("Cannot derive TCRE from zero cumulative emissions")
	tcre = mean_warming / mean_cumulative_emissions
	if tcre <= 0:
		raise ValueError(f"Derived TCRE must be positive, got {tcre}")
	return tcre, 0.2 / tcre / 10.0


def build_constant_emissions(
	years: pd.Index, rate: float, until_year: int | None = None
) -> pd.Series:
	emissions = pd.Series(rate, index=years, dtype=float, name="Emissions|CO2")
	if until_year is not None:
		emissions.loc[emissions.index > until_year] = 0.0
	return emissions



def get_draw_samples_entry(json_file_path: Path, run_id) -> dict | None:
	"""
	Read draw_samples_500.json and find the entry with Index equal to run_id.
	Returns the entry dict or None if not found.
	"""
	import json
	with open(json_file_path, 'r') as f:
		data = json.load(f)
	for entry in data:
		if entry.get('Index') == run_id:
			return entry
	return None


def process_runs_from_json(
		df_with_threshold_rows: pd.DataFrame, 
		json_file_path: Path, default_inputs: 
		dict, exceedance_years_df: 
		pd.DataFrame, 
		variables_list: list
		) -> None:
	"""
	Group df_with_threshold_rows by run_id and loop over them.
	For each run_id, call get_draw_samples_entry to retrieve its entry from the JSON file.
	"""
	save_data_dict = {}
	for threshold in EXCEEDANCE_THRESHOLDS_PG_C:
		save_data_dict[f"esm-1pct-brch-{threshold}PgC"] = []
	save_data_dict["1pctCO2-bgc"] = []
	save_data_dict["1pctCO2-rad"] = []
	
	years_1pct = _get_year_columns(df_with_threshold_rows)
	configs = load_draw_samples(json_file_path)
	for run_id, run_df in df_with_threshold_rows.groupby("run_id", sort=False):
		entry = get_config_for_run(configs, run_id)
		#exceedance_rid = exceedance_years_df.loc[exceedance_years_df["run_id"] == run_id]
		if entry is not None:
			print(f"Found entry for run_id {run_id}: {entry}")
		for threshold in EXCEEDANCE_THRESHOLDS_PG_C:
			y_end = 2500

			inputs = copy.deepcopy(default_inputs)
			inputs[0]["nyend"] = y_end
			inputs[0]["scenname"] = f"esm-1pct-brch-{threshold}PgC"
			emissions = inputs[0]["emissions_data"]
			emissions['CO2_FF'] = get_threshold_emissions_year_values(run_df, threshold)
			parwrap = CSCMParWrapper(inputs[0])
			result = parwrap.run_over_cfgs(cfgs=[entry], output_variables = variables_list)
			save_data_dict[f"esm-1pct-brch-{threshold}PgC"].append(result)
		
		temp_data =  get_variable_data_as_timeseries(run_df, "Surface Air Ocean Blended Temperature Change")
		# print(temp_data)
		# sys.exit(4)
		conc_data = get_variable_data_as_timeseries(run_df, "Atmospheric Concentrations|CO2")
		model_parameters = {
			**entry["pamset_emiconc"],
			"nystart": int(years_1pct[0]),
			"nyend": int(years_1pct[-1]),
		}
		carbon_cycle_model = CarbonCycleModel(
			model_parameters, pamset_carbon=entry["pamset_carbon"]
		)
		rad_out = carbon_cycle_model.get_carbon_cycle_output(
			years_1pct, 
			conc_run= True, 
			conc_series = np.ones(len(years_1pct))*conc_data[0],
			feedback_dict_series = {"dtemp": temp_data}
			)
		save_data_dict["1pctCO2-rad"].append(format_carbon_cycle_output_for_saving(rad_out, run_id, "1pctCO2-rad", years_1pct))
		carbon_cycle_model.reset_co2_hold()
		bgc_out = carbon_cycle_model.get_carbon_cycle_output(
			years_1pct, 
			conc_run= True, 
			conc_series = conc_data,
		)
		save_data_dict["1pctCO2-bgc"].append(format_carbon_cycle_output_for_saving(bgc_out, run_id, "1pctCO2-bgc", years_1pct))
		for key, value in save_data_dict.items():
			print(f"Experiment {key} has {len(value)} runs saved.")
			print(save_data_dict[key][0].head())
	return save_data_dict

def format_carbon_cycle_output_for_saving(
		carbon_cycle_output: pd.DataFrame,
		run_id: str,
		scen_name: str,
		years: pd.Index,
		) -> pd.DataFrame:
	"""
	From the carbon cycle model output dict, create a DataFrame with columns:
	"variable", "unit", "year", "value", and any other relevant metadata.
	"""
	carbon_cycle_map = {
		"Biosphere carbon flux": ["Carbon Flux|Land", "Pg C / yr"],
		"Ocean carbon flux": ["Carbon Flux|Ocean", "Pg C / yr"],
		"Airborne fraction CO2": ["Airborne fraction CO2", "Unitless"],
		"Biosphere carbon pool": ["Carbon Pool|Land", "Pg C"],
		"Ocean carbon pool": ["Carbon Pool|Ocean", "Pg C"],
		"Net flux to atmosphere": ["Net Flux to Atmosphere|CO2", "Pg C / yr"],
		"Emissions": ["Emissions|CO2", "Pg C / yr"],
	}
	records = []
	for variable, meta in carbon_cycle_map.items():
		if variable in carbon_cycle_output:
			series = np.asarray(carbon_cycle_output[variable])
		elif variable == "Net flux to atmosphere":
			series = -carbon_cycle_output["Biosphere carbon flux"].to_numpy()
			series -= carbon_cycle_output["Ocean carbon flux"].to_numpy()
		elif variable.replace("pool", "flux") in carbon_cycle_output:
			series = np.cumsum(
				carbon_cycle_output[variable.replace("pool", "flux")].to_numpy()
			)
		else:
			continue
		data = [
			"CICERO-SCM-PY",
			"ciceroscm",
			run_id,
			scen_name,
			"World",
			meta[0],
			meta[1],
		]
		data.extend(series)
		index = [
            "climate_model",
            "model",
            "run_id",
            "scenario",
            "region",
            "variable",
            "unit",
            ]
		index.extend(years)
		records.append(pd.Series(data=data, index=index))
	return pd.DataFrame(records)


def write_df_per_experiment_to_file(save_data_dict: dict) -> dict:
	"""
	From the save_data_dict, concatenate the results for each experiment into a single DataFrame.
	Returns a dict mapping experiment names to their concatenated DataFrames.
	"""
	for experiment, results in save_data_dict.items():
		if not results:
			raise ValueError(f"No ensemble results produced for {experiment}")
		experiment_df = pd.concat(results, ignore_index=True)
		path = output_path_for_scenario(experiment)
		path.parent.mkdir(parents=True, exist_ok=True)
		experiment_df.to_csv(path, index=False)
	return save_data_dict

def get_default_inputs() -> dict:
	scenname = "1pctCO2"
	scen_name_strip = "1pctCO2"
	run_type = "idealised"
	arg_dict = make_scenariodata_argdict(run_type, scenname, scen_name_strip, yend=2500)
	print(arg_dict)
	scendata = define_scendata_for_scm(INPUT_DIR, **arg_dict)
	return scendata

@lru_cache(maxsize=1)
def get_default_inputs_histext() -> dict:
	scenname = "hist-ext"
	scen_name_strip = "hist-ext"
	run_type = "non_idealised"
	arg_dict = make_scenariodata_argdict(run_type, scenname, scen_name_strip, yend=2500)
	print(arg_dict)
	scendata = define_scendata_for_scm(INPUT_DIR, **arg_dict)
	return scendata


@lru_cache(maxsize=1)
def get_flat10_inputs(yend: int = 2500) -> list[dict]:
	arg_dict = make_scenariodata_argdict(
		"idealised", "esm-flat10", "flat10", yend=min(yend, 2500)
	)
	return define_scendata_for_scm(INPUT_DIR, **arg_dict)


def get_protocol_output_variables() -> list[str]:
	protocol_file = os.path.join(
		INPUT_DIR, "rcmip_phase3_protocol_v3.0.2.xlsx"
	)
	return list(
		dict.fromkeys(
			read_output_variables_from_protocol(protocol_file)[0]
			+ ["Emissions|CO2"]
		)
	)


def make_carbon_cycle_model(entry: dict, years: pd.Index) -> CarbonCycleModel:
	model_parameters = {
		**entry["pamset_emiconc"],
		"nystart": int(years[0]),
		"nyend": int(years[-1]),
	}
	return CarbonCycleModel(
		model_parameters, pamset_carbon=entry["pamset_carbon"]
	)


def get_compatible_emissions(
	entry: dict, concentration: pd.Series, temperature: pd.Series
) -> pd.Series:
	concentration, temperature = align_series(concentration, temperature)
	model = make_carbon_cycle_model(entry, concentration.index)
	emissions = model.back_calculate_emissions(
		concentration.to_numpy(),
		feedback_dict_series={"dtemp": temperature.to_numpy()},
	)
	return pd.Series(
		emissions, index=concentration.index, name="Emissions|CO2"
	)


def set_total_co2_emissions(
	scenario_data: list[dict], total_emissions: pd.Series
) -> list[dict]:
	updated = copy.deepcopy(scenario_data)
	emissions_data = updated[0]["emissions_data"].copy()
	aligned = total_emissions.reindex(emissions_data.index)
	if aligned.isna().any():
		raise ValueError("Compatible emissions do not cover the scenario time axis")
	land_use = emissions_data["CO2_AFOLU"]
	emissions_data["CO2_FF"] = aligned - land_use
	updated[0]["emissions_data"] = emissions_data
	return updated


def run_full_model_member(
	scenario_data: list[dict],
	entry: dict,
	output_variables: list[str],
	scenario_name: str,
) -> pd.DataFrame:
	inputs = copy.deepcopy(scenario_data)
	inputs[0]["scenname"] = scenario_name
	inputs[0]["conc_run"] = False
	parwrap = CSCMParWrapper(inputs[0])
	return parwrap.run_over_cfgs(
		cfgs=[copy.deepcopy(entry)], output_variables=output_variables
	)


def run_histext_experiment_family(
	configs: dict[str, dict],
	output_variables: list[str],
	limit_runs: int | None = None,
	max_workers: int = MAX_WORKERS,
) -> dict[str, list[pd.DataFrame]]:
	parent = load_experiment_output("hist-ext")
	family = (
		"esm-hist-ext",
		"esm-hist-ext-CO2pulse",
		"esm-hist-ext-cdr-pulse",
	)
	results = {name: [] for name in family}
	task_inputs = []
	for position, run_id in enumerate(iter_common_run_ids(configs, parent)):
		if limit_runs is not None and position >= limit_runs:
			break
		entry = get_config_for_run(configs, run_id)
		run_df = get_run_group(parent, run_id)
		concentration = get_variable_data_as_timeseries(
			run_df, CO2_CONCENTRATION_VARIABLE
		)
		temperature = get_variable_data_as_timeseries(
			run_df, TEMPERATURE_VARIABLE
		)
		task_inputs.append(
			(entry, concentration, temperature, output_variables, family)
		)
	for member_results in parallel_map_member_tasks(
		_run_histext_member, task_inputs, max_workers
	):
		for scenario, result in member_results.items():
			results[scenario].append(result)
	return results


def _run_histext_member(task_input) -> dict[str, pd.DataFrame]:
	entry, concentration, temperature, output_variables, family = task_input
	compatible = get_compatible_emissions(entry, concentration, temperature)
	base_inputs = set_total_co2_emissions(
		get_default_inputs_histext(), compatible
	)
	results = {}
	for scenario in family:
		definition = get_scenario_definition(scenario)
		emissions = compatible
		if definition.pulse_pg_c is not None:
			emissions = add_annual_pulse(
				emissions, 2027, definition.pulse_pg_c
			)
		inputs = set_total_co2_emissions(base_inputs, emissions)
		results[scenario] = run_full_model_member(
			inputs, entry, output_variables, scenario
		)
	return results


def run_carbon_cycle_member(
	entry: dict,
	years: pd.Index,
	concentration: pd.Series,
	temperature: pd.Series | None,
	scenario_name: str,
	run_id: str,
) -> pd.DataFrame:
	concentration = concentration.reindex(years)
	if concentration.isna().any():
		raise ValueError(f"{scenario_name}: concentration series has missing years")
	feedback = None
	if temperature is not None:
		temperature = temperature.reindex(years)
		if temperature.isna().any():
			raise ValueError(f"{scenario_name}: temperature series has missing years")
		feedback = {"dtemp": temperature.to_numpy()}
	model = make_carbon_cycle_model(entry, years)
	output = model.get_carbon_cycle_output(
		years,
		conc_run=True,
		conc_series=concentration.to_numpy(),
		feedback_dict_series=feedback,
	)
	return format_carbon_cycle_output_for_saving(
		output, run_id, scenario_name, years
	)


def prepare_carbon_cycle_inputs(
	definition: ScenarioDefinition,
	concentration: pd.Series,
	temperature: pd.Series,
) -> tuple[pd.Series, pd.Series | None]:
	concentration, temperature = align_series(concentration, temperature)
	if definition.strategy == "carbon-bgc":
		return concentration, None
	if definition.strategy == "carbon-rad":
		return pd.Series(
			concentration.iloc[0], index=concentration.index,
			name=concentration.name
		), temperature
	if definition.strategy == "carbon-climate":
		return concentration, temperature
	if definition.strategy == "carbon-climate-step":
		return concentration, add_temperature_step(temperature, 2027, 0.1)
	raise ValueError(f"Unsupported carbon strategy {definition.strategy!r}")


def run_direct_carbon_experiment(
	definition: ScenarioDefinition,
	configs: dict[str, dict],
	limit_runs: int | None = None,
	max_workers: int = MAX_WORKERS,
) -> list[pd.DataFrame]:
	if definition.name == "hist-co2-bgc":
		co2_driver = get_default_inputs_histext()[0]["concentrations_data"]["CO2"]
		run_ids = sorted(configs)
		if limit_runs is not None:
			run_ids = run_ids[:limit_runs]
		task_inputs = [
			(
				get_config_for_run(configs, run_id),
				co2_driver.index,
				co2_driver,
				None,
				definition.name,
				run_id,
			)
			for run_id in run_ids
		]
		return parallel_map_member_tasks(
			_run_carbon_cycle_member_task, task_inputs, max_workers
		)

	parent = load_experiment_output(definition.parents[0])
	task_inputs = []
	for position, run_id in enumerate(iter_common_run_ids(configs, parent)):
		if limit_runs is not None and position >= limit_runs:
			break
		run_df = get_run_group(parent, run_id)
		concentration = get_variable_data_as_timeseries(
			run_df, CO2_CONCENTRATION_VARIABLE
		)
		temperature = get_variable_data_as_timeseries(
			run_df, TEMPERATURE_VARIABLE
		)
		concentration, temperature = prepare_carbon_cycle_inputs(
			definition, concentration, temperature
		)
		years = concentration.index
		task_inputs.append(
			(
				get_config_for_run(configs, run_id),
				years,
				concentration,
				temperature,
				definition.name,
				run_id,
			)
		)
	return parallel_map_member_tasks(
		_run_carbon_cycle_member_task, task_inputs, max_workers
	)


def _run_carbon_cycle_member_task(task_input) -> pd.DataFrame:
	return run_carbon_cycle_member(*task_input)


def run_direct_carbon_experiment_group(
	definitions: tuple[ScenarioDefinition, ...],
	configs: dict[str, dict],
	limit_runs: int | None = None,
	max_workers: int = MAX_WORKERS,
) -> dict[str, list[pd.DataFrame]]:
	results = {definition.name: [] for definition in definitions}
	regular_definitions = tuple(
		definition
		for definition in definitions
		if definition.name != "hist-co2-bgc"
	)
	by_parent: dict[str, list[ScenarioDefinition]] = {}
	for definition in regular_definitions:
		by_parent.setdefault(definition.parents[0], []).append(definition)

	for parent_name, parent_definitions in by_parent.items():
		parent = load_experiment_output(parent_name)
		task_inputs = []
		for position, run_id in enumerate(iter_common_run_ids(configs, parent)):
			if limit_runs is not None and position >= limit_runs:
				break
			run_df = get_run_group(parent, run_id)
			task_inputs.append(
				(
					tuple(parent_definitions),
					get_config_for_run(configs, run_id),
					run_id,
					get_variable_data_as_timeseries(
						run_df, CO2_CONCENTRATION_VARIABLE
					),
					get_variable_data_as_timeseries(
						run_df, TEMPERATURE_VARIABLE
					),
				)
			)
		for member_results in parallel_map_member_tasks(
			_run_carbon_member_group, task_inputs, max_workers
		):
			for scenario, result in member_results.items():
				results[scenario].append(result)

	if "hist-co2-bgc" in results:
		co2_driver = get_default_inputs_histext()[0]["concentrations_data"]["CO2"]
		run_ids = sorted(configs)
		if limit_runs is not None:
			run_ids = run_ids[:limit_runs]
		task_inputs = [
			(
				get_config_for_run(configs, run_id),
				co2_driver.index,
				co2_driver,
				None,
				"hist-co2-bgc",
				run_id,
			)
			for run_id in run_ids
		]
		results["hist-co2-bgc"] = parallel_map_member_tasks(
			_run_carbon_cycle_member_task, task_inputs, max_workers
		)
	return results


def _run_carbon_member_group(task_input) -> dict[str, pd.DataFrame]:
	definitions, entry, run_id, concentration, temperature = task_input
	results = {}
	for definition in definitions:
		member_concentration, member_temperature = prepare_carbon_cycle_inputs(
			definition, concentration, temperature
		)
		results[definition.name] = run_carbon_cycle_member(
			entry,
			member_concentration.index,
			member_concentration,
			member_temperature,
			definition.name,
			run_id,
		)
	return results


def extend_tipmip_scenario_data(duration: int) -> list[dict]:
	scenario_data = get_flat10_inputs()
	active_start = 1850
	yend = active_start + duration - 1
	years = pd.RangeIndex(1750, yend + 1)
	scenario = copy.deepcopy(scenario_data[0])
	scenario["nyend"] = yend
	for key, value in scenario.items():
		if not isinstance(value, (pd.DataFrame, pd.Series)):
			continue
		if not value.index.inferred_type in {"integer", "mixed-integer"}:
			continue
		extended = value.reindex(years)
		if key == "concentrations_data":
			extended = extended.ffill().bfill()
		else:
			extended = extended.fillna(0.0)
		scenario[key] = extended
	return [scenario]


def make_tipmip_emissions(
	rate: float, duration: int, *, until_year: int | None = None
) -> pd.Series:
	scenario = extend_tipmip_scenario_data(duration)[0]
	years = scenario["emissions_data"].index
	emissions = pd.Series(0.0, index=years, name="Emissions|CO2")
	emissions.loc[emissions.index >= 1850] = rate
	if until_year is not None:
		emissions.loc[emissions.index > until_year] = 0.0
	return emissions


def run_tipmip_emissions_member(
	emissions: pd.Series,
	entry: dict,
	output_variables: list[str],
	scenario_name: str,
	duration: int,
) -> pd.DataFrame:
	scenario_data = set_total_co2_emissions(
		extend_tipmip_scenario_data(duration), emissions
	)
	return run_full_model_member(
		scenario_data, entry, output_variables, scenario_name
	)


def get_tipmip_rates(
	configs: dict[str, dict],
	limit_runs: int | None = None,
) -> dict[str, float]:
	flat10 = load_experiment_output("esm-flat10")
	flat10_emissions_data = get_flat10_inputs()[0]["emissions_data"]
	flat10_annual_emissions = (
		flat10_emissions_data["CO2_FF"]
		+ flat10_emissions_data["CO2_AFOLU"]
	).astype(float)
	flat10_annual_emissions.name = "Emissions|CO2"
	rates = {}
	for position, run_id in enumerate(iter_common_run_ids(configs, flat10)):
		if limit_runs is not None and position >= limit_runs:
			break
		run_df = get_run_group(flat10, run_id)
		temperature = get_variable_data_as_timeseries(
			run_df, TEMPERATURE_VARIABLE
		)
		_, rates[run_id] = calculate_tcre_and_emissions_rate(
			temperature, flat10_annual_emissions
		)
	return rates


def run_tipmip_up2p0(
	configs: dict[str, dict],
	output_variables: list[str],
	limit_runs: int | None = None,
	max_workers: int = MAX_WORKERS,
) -> list[pd.DataFrame]:
	rates = get_tipmip_rates(configs, limit_runs)
	task_inputs = [
		(
			make_tipmip_emissions(rate, 500),
			get_config_for_run(configs, run_id),
			output_variables,
			"esm-up2p0",
			500,
		)
		for run_id, rate in rates.items()
	]
	return parallel_map_member_tasks(
		_run_tipmip_emissions_member_task, task_inputs, max_workers
	)


def _run_tipmip_emissions_member_task(task_input) -> pd.DataFrame:
	return run_tipmip_emissions_member(*task_input)


def build_tipmip_branch_emissions(
	rate: float,
	duration: int,
	peak_year: int,
	zero_years: int,
	return_negative: bool,
) -> pd.Series:
	emissions = make_tipmip_emissions(rate, duration, until_year=peak_year)
	if not return_negative:
		return emissions
	negative_start = peak_year + zero_years + 1
	emissions.loc[emissions.index >= negative_start] = -rate
	return emissions


def run_tipmip_branch_experiment(
	definition: ScenarioDefinition,
	configs: dict[str, dict],
	output_variables: list[str],
	limit_runs: int | None = None,
	max_workers: int = MAX_WORKERS,
) -> list[pd.DataFrame]:
	up2p0 = load_experiment_output("esm-up2p0")
	rates = get_tipmip_rates(configs, limit_runs)
	task_inputs = []
	for run_id, rate in rates.items():
		up_run = get_run_group(up2p0, run_id)
		temperature = get_variable_data_as_timeseries(
			up_run, TEMPERATURE_VARIABLE
		)
		if definition.branch_peak is None:
			raise ValueError(f"{definition.name} is missing its peak target")
		peak_year = first_threshold_year(temperature, definition.branch_peak)
		overshoot = definition.strategy == "tipmip-overshoot"
		emissions = build_tipmip_branch_emissions(
			rate,
			definition.duration,
			peak_year,
			definition.zero_years,
			overshoot,
		)
		task_inputs.append(
			(
				definition,
				rate,
				peak_year,
				emissions,
				get_config_for_run(configs, run_id),
				output_variables,
				overshoot,
			)
		)
	return parallel_map_member_tasks(
		_run_tipmip_branch_member, task_inputs, max_workers
	)


def _run_tipmip_branch_member(task_input) -> pd.DataFrame:
	(
		definition,
		_rate,
		peak_year,
		emissions,
		entry,
		output_variables,
		overshoot,
	) = task_input
	result = run_tipmip_emissions_member(
		emissions,
		entry,
		output_variables,
		f"{definition.name}-provisional" if overshoot else definition.name,
		definition.duration,
	)
	if not overshoot:
		return result
	if definition.return_target is None:
		raise ValueError(f"{definition.name} is missing its return target")
	provisional_temperature = get_variable_data_as_timeseries(
		result, TEMPERATURE_VARIABLE
	)
	return_year = first_return_year(
		provisional_temperature,
		definition.return_target,
		peak_year + definition.zero_years + 1,
	)
	emissions.loc[emissions.index > return_year] = 0.0
	return run_tipmip_emissions_member(
		emissions,
		entry,
		output_variables,
		definition.name,
		definition.duration,
	)


def run_tipmip_branch_experiment_group(
	definitions: tuple[ScenarioDefinition, ...],
	configs: dict[str, dict],
	output_variables: list[str],
	limit_runs: int | None = None,
	max_workers: int = MAX_WORKERS,
) -> dict[str, list[pd.DataFrame]]:
	up2p0 = load_experiment_output("esm-up2p0")
	rates = get_tipmip_rates(configs, limit_runs)
	task_inputs = []
	for run_id, rate in rates.items():
		up_run = get_run_group(up2p0, run_id)
		temperature = get_variable_data_as_timeseries(
			up_run, TEMPERATURE_VARIABLE
		)
		task_inputs.append(
			(
				definitions,
				rate,
				temperature,
				get_config_for_run(configs, run_id),
				output_variables,
			)
		)
	results = {definition.name: [] for definition in definitions}
	for member_results in parallel_map_member_tasks(
		_run_tipmip_branch_member_group, task_inputs, max_workers
	):
		for scenario, result in member_results.items():
			results[scenario].append(result)
	return results


def _run_tipmip_branch_member_group(task_input) -> dict[str, pd.DataFrame]:
	definitions, rate, temperature, entry, output_variables = task_input
	results = {}
	for definition in definitions:
		if definition.branch_peak is None:
			raise ValueError(f"{definition.name} is missing its peak target")
		peak_year = first_threshold_year(temperature, definition.branch_peak)
		overshoot = definition.strategy == "tipmip-overshoot"
		emissions = build_tipmip_branch_emissions(
			rate,
			definition.duration,
			peak_year,
			definition.zero_years,
			overshoot,
		)
		result = _run_tipmip_branch_member(
			(
				definition,
				rate,
				peak_year,
				emissions,
				entry,
				output_variables,
				overshoot,
			)
		)
		results[definition.name] = result
	return results


def run_special_experiments(
	scenarios: tuple[str, ...] = TARGET_SCENARIOS,
	limit_runs: int | None = None,
	max_workers: int = MAX_WORKERS,
) -> dict[str, pd.DataFrame]:
	configs = load_draw_samples(CONFIG_PATH)
	output_variables = get_protocol_output_variables()
	results: dict[str, list[pd.DataFrame]] = {}
	histext_family = {
		"esm-hist-ext",
		"esm-hist-ext-CO2pulse",
		"esm-hist-ext-cdr-pulse",
	}
	normalized = tuple(
		normalize_scenario_name(scenario) for scenario in scenarios
	)
	for scenario in normalized:
		get_scenario_definition(scenario)
	requested_set = set(normalized)
	requested = tuple(
		scenario for scenario in TARGET_SCENARIOS if scenario in requested_set
	)
	requested = tuple(
		scenario
		for scenario in requested
		if not existing_output_is_complete(scenario)
	)
	if not requested:
		return {}

	carbon_definitions = tuple(
		get_scenario_definition(scenario)
		for scenario in requested
		if get_scenario_definition(scenario).strategy
		in {
			"carbon-bgc",
			"carbon-rad",
			"carbon-climate",
			"carbon-climate-step",
		}
	)
	branch_definitions = tuple(
		get_scenario_definition(scenario)
		for scenario in requested
		if get_scenario_definition(scenario).strategy
		in {"tipmip-stabilise", "tipmip-overshoot"}
	)

	requested_histext = histext_family.intersection(requested)
	if requested_histext:
		family_results = run_histext_experiment_family(
			configs, output_variables, limit_runs, max_workers
		)
		for name, result in family_results.items():
			if name in requested_histext:
				results[name] = result
				write_df_per_experiment_to_file({name: result})

	if carbon_definitions:
		carbon_results = run_direct_carbon_experiment_group(
			carbon_definitions, configs, limit_runs, max_workers
		)
		for scenario, frames in carbon_results.items():
			results[scenario] = frames
			write_df_per_experiment_to_file({scenario: frames})

	for scenario in requested:
		definition = get_scenario_definition(scenario)
		if scenario in histext_family:
			continue
		if definition.strategy in {
			"carbon-bgc",
			"carbon-rad",
			"carbon-climate",
			"carbon-climate-step",
		}:
			continue
		elif definition.strategy == "tipmip-up":
			results[scenario] = run_tipmip_up2p0(
				configs, output_variables, limit_runs, max_workers
			)
		elif definition.strategy in {
			"tipmip-stabilise",
			"tipmip-overshoot",
		}:
			continue
		elif definition.strategy not in {"compatible-emissions", "emissions-pulse"}:
			raise ValueError(f"Unhandled strategy: {definition.strategy}")
		write_df_per_experiment_to_file({scenario: results[scenario]})

	if branch_definitions:
		branch_results = run_tipmip_branch_experiment_group(
			branch_definitions,
			configs,
			output_variables,
			limit_runs,
			max_workers,
		)
		for scenario, frames in branch_results.items():
			results[scenario] = frames
			write_df_per_experiment_to_file({scenario: frames})

	joined = {}
	for scenario, frames in results.items():
		joined[scenario] = pd.concat(frames, ignore_index=True)
	return joined


def process_histext_experiments() -> dict:
	configs = load_draw_samples(CONFIG_PATH)
	return run_histext_experiment_family(
		configs, get_protocol_output_variables()
	)



def main() -> None:
	run_special_experiments(
		SCENARIOS_TO_RUN, LIMIT_RUNS, MAX_WORKERS
	)



if __name__ == "__main__":
	main()
    