import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT_PATH = (
	Path(__file__).resolve().parents[2]
	/ "scripts"
	/ "run_branch_and_special_experiments_extras.py"
)
sys.path.insert(0, str(SCRIPT_PATH.parent))
SPEC = importlib.util.spec_from_file_location("special_experiments", SCRIPT_PATH)
special_experiments = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = special_experiments
SPEC.loader.exec_module(special_experiments)


def test_registry_contains_all_missing_experiments():
	assert set(special_experiments.TARGET_SCENARIOS) == {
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
	}


def test_hist_co2_bgc_keeps_hist_co2_parent():
	definition = special_experiments.get_scenario_definition("hist-co2-bgc")
	assert definition.parents == ("hist-co2",)


def test_scenario_name_is_normalized():
	name = "esm-up2p0-gwl2p0-50y-dn2p0 "
	assert special_experiments.get_scenario_definition(name).name == name.strip()


def test_annual_pulse_changes_only_requested_year():
	emissions = pd.Series(2.0, index=pd.RangeIndex(2025, 2030))
	pulsed = special_experiments.add_annual_pulse(emissions, 2027, -100.0)
	np.testing.assert_array_equal(
		pulsed.to_numpy(), [2.0, 2.0, -98.0, 2.0, 2.0]
	)
	np.testing.assert_array_equal(emissions.to_numpy(), np.full(5, 2.0))


def test_temperature_step_starts_in_2027():
	temperature = pd.Series(1.0, index=pd.RangeIndex(2025, 2030))
	adjusted = special_experiments.add_temperature_step(
		temperature, 2027, 0.1
	)
	np.testing.assert_allclose(
		adjusted.to_numpy(), [1.0, 1.0, 1.1, 1.1, 1.1]
	)


def test_tcre_uses_simulation_years_90_to_110():
	years = pd.RangeIndex(1750, 2001)
	emissions = pd.Series(0.0, index=years)
	emissions.loc[1850:] = 10.0
	temperature = emissions.cumsum() * 0.001

	tcre, rate = special_experiments.calculate_tcre_and_emissions_rate(
		temperature, emissions
	)

	assert tcre == pytest.approx(0.001)
	assert rate == pytest.approx(20.0)


def test_carbon_coupling_input_transformations():
	years = pd.RangeIndex(2025, 2030)
	concentration = pd.Series(np.arange(400.0, 405.0), index=years)
	temperature = pd.Series(np.arange(1.0, 1.5, 0.1), index=years)

	bgc = special_experiments.get_scenario_definition("abrupt-2xCO2-bgc")
	bgc_conc, bgc_temp = special_experiments.prepare_carbon_cycle_inputs(
		bgc, concentration, temperature
	)
	assert bgc_temp is None
	np.testing.assert_array_equal(bgc_conc, concentration)

	rad = special_experiments.get_scenario_definition("abrupt-2xCO2-rad")
	rad_conc, rad_temp = special_experiments.prepare_carbon_cycle_inputs(
		rad, concentration, temperature
	)
	np.testing.assert_array_equal(rad_conc, np.full(5, 400.0))
	np.testing.assert_array_equal(rad_temp, temperature)

	step = special_experiments.get_scenario_definition(
		"hist-ext-climstep-carbon"
	)
	_, step_temp = special_experiments.prepare_carbon_cycle_inputs(
		step, concentration, temperature
	)
	np.testing.assert_allclose(step_temp.loc[2027:], temperature.loc[2027:] + 0.1)


def test_threshold_and_return_years_are_member_specific_and_inclusive():
	temperature = pd.Series(
		[0.0, 2.0, 4.0, 3.0, 2.0, 0.0], index=range(1, 7)
	)
	assert special_experiments.first_threshold_year(temperature, 4.0) == 3
	assert special_experiments.first_return_year(temperature, 2.0, 4) == 5


def test_total_emissions_replacement_does_not_mutate_input():
	scenario_data = [
		{
			"emissions_data": pd.DataFrame(
				{"CO2_FF": [8.0, 9.0], "CO2_AFOLU": [1.0, 1.0]},
				index=[2026, 2027],
			)
		}
	]
	updated = special_experiments.set_total_co2_emissions(
		scenario_data, pd.Series([12.0, 13.0], index=[2026, 2027])
	)
	np.testing.assert_array_equal(
		updated[0]["emissions_data"]["CO2_FF"], [11.0, 12.0]
	)
	np.testing.assert_array_equal(
		scenario_data[0]["emissions_data"]["CO2_FF"], [8.0, 9.0]
	)
