# Special experiment expansion plan

## Scope

Extend
`scripts/run_branch_and_special_experiments_extras.py` to run these missing
experiments:

- `esm-hist-ext`
- `esm-hist-ext-CO2pulse`
- `esm-hist-ext-cdr-pulse`
- `esm-pi-pulse500-bgc`
- `esm-up2p0`
- `esm-up2p0gwl2p0`
- `esm-up2p0gwl4p0`
- `esm-up2p0-gwl2p0-50y-dn2p0`
- `esm-up2p0-gwl4p0-50y-dn2p0`
- `esm-up2p0-gwl4p0-50y-dn2p0-gwl2p0`
- `hist-ext-carbon`
- `hist-ext-climstep-carbon`
- `abrupt-2xCO2-bgc`
- `abrupt-2xCO2-rad`
- `hist-co2-bgc`

Scenario names are normalized by trimming whitespace, and these canonical
spellings are used for output files.

## Agreed implementation choices

- Detect global warming levels with `Surface Air Ocean Blended Temperature
  Change`, treating zero as the piControl baseline.
- Apply a CO2 pulse by adding the complete signed pulse to the 2027 annual
  emissions value.
- Calculate TCRE as mean warming during years 90-110 of `esm-flat10` divided
  by mean cumulative emissions over those years.
- Calculate the annual TIPMIP emission rate as `X = (0.2 / TCRE) / 10`.
- Branch each ensemble member at the first annual value meeting or exceeding
  the target warming level.
- Trim trailing spaces from the supplied experiment names.

## 1. Scenario registry and shared helpers

Add a canonical registry that records, for every experiment:

- Parent experiment or experiments
- Driving mode
- Start and end years
- Required protocol output variables
- Branching rule
- Execution strategy

Replace the diagnostic-only `sys.exit(4)` in `main()` with dispatch through this
registry.

Generalize ensemble handling so it:

- Loads sampled configurations once, keyed by `run_id`.
- Raises an explicit error when a parent output and sampled configuration do
  not match.
- Deep-copies mutable scenario data and configuration before modification.
- Aligns annual time series on explicit year indices.
- Preserves `run_id` in every derived output.
- Groups scenarios that share parents and prepared member data, including the
  three `esm-hist-ext` variants, the two carbon-climate variants, the two
  abrupt-2xCO2 companions, and the TIPMIP branch variants.
- Runs independent ensemble-member tasks in a bounded process pool rather than
  traversing every scenario serially.

## 2. Present-day CO2 impulse-response experiments

### `esm-hist-ext`

For each ensemble member:

1. Read the `hist-ext` atmospheric CO2 concentration and temperature.
2. Back-calculate compatible CO2 emissions with
   `CarbonCycleModel.back_calculate_emissions`.
3. Replace only the CO2 emissions; retain all fixed post-2022 `hist-ext`
   forcings.
4. Run in emissions-driven mode.
5. Check that simulated atmospheric CO2 approximately reproduces `hist-ext`.

### `esm-hist-ext-CO2pulse`

Use the member-specific compatible emissions from `esm-hist-ext` and add
`100 Pg C` to the 2027 annual emissions value.

### `esm-hist-ext-cdr-pulse`

Use the same compatible emissions and add `-100 Pg C` to the 2027 annual
emissions value.

## 3. Carbon-sink climate-sensitivity experiments

### `hist-ext-carbon`

Use the `hist-ext` atmospheric CO2 and member-specific climate variables as
prescribed inputs to the carbon-cycle component. Save the relevant carbon
pools and fluxes. This is the offline control for the climate-step experiment.

### `hist-ext-climstep-carbon`

Use the same prescribed inputs as `hist-ext-carbon`, but add `0.1 C` to
prescribed global mean temperature from 2027 onward. Apply a consistent
adjustment to any additional supported carbon-cycle climate variables.

The plan interprets `hist-ext-clim-control` in the supplied description as
the `hist-ext-carbon` control specification.

## 4. C4MIP experiments

- `abrupt-2xCO2-bgc`: prescribe the abrupt-2xCO2 CO2 trajectory while
  suppressing temperature feedback into the carbon cycle.
- `abrupt-2xCO2-rad`: hold carbon-cycle CO2 at its background value while
  retaining the abrupt-2xCO2 temperature response.
- `hist-co2-bgc`: prescribe historical CO2 while suppressing climate feedback
  into the carbon cycle. Its logical parent is `hist-co2`; the BGC child
  consumes only that parent's prescribed historical CO2 driver, not its
  non-CO2 forcing or climate outputs.
- `esm-pi-pulse500-bgc`: prescribe the member-specific atmospheric CO2 from
  `esm-pi-pulse500` and suppress temperature feedback.

Reuse and validate the existing pattern for `1pctCO2-bgc` and
`1pctCO2-rad`.

## 5. TIPMIP experiments

For every ensemble member, derive `X` from `esm-flat10`:

1. Average warming over simulation years 90-110.
2. Average cumulative CO2 emissions over the same years.
3. Compute TCRE from their ratio.
4. Compute the annual rate `X = (0.2 / TCRE) / 10`.

Construct the six trajectories as follows:

- `esm-up2p0`: emit at `X` for 500 years.
- `esm-up2p0gwl2p0`: emit at `X` until the first 2 C crossing, then use zero
  emissions through year 1000.
- `esm-up2p0gwl4p0`: emit at `X` until the first 4 C crossing, then use zero
  emissions through year 1000.
- `esm-up2p0-gwl2p0-50y-dn2p0`: emit at `X` to 2 C, use zero emissions for 50
  years, emit at `-X` until the first return to 0 C, then use zero emissions
  through year 1000.
- `esm-up2p0-gwl4p0-50y-dn2p0`: apply the same construction with a 4 C peak and
  a return to 0 C.
- `esm-up2p0-gwl4p0-50y-dn2p0-gwl2p0`: apply the same construction with a 4 C
  peak and a return to 2 C.

Descending experiments require a provisional run to locate each member's
temperature return, followed by a final run with emissions zeroed after that
member-specific branch year.

## 6. Output and resumability

Configure `SCENARIOS_TO_RUN`, `MAX_WORKERS`, and `LIMIT_RUNS` near the top of
`run_branch_and_special_experiments_extras.py`, then invoke the script without
arguments. By default, `SCENARIOS_TO_RUN` contains all 15 experiments and
`LIMIT_RUNS` is `None`.

Write each complete result to:

`out_file_dump/<scenario>_rcmip_<CONFIG_NAME>.csv`

Before running an experiment, check its expected output path. If the file
exists, skip that experiment. For the long TIPMIP runs, completed experiments
can therefore be resumed by rerunning the script unchanged.

## 7. Tests and validation

Add focused tests for:

- Scenario-name normalization and registry completeness
- Compatible-emissions year alignment
- Exact signed pulse in 2027
- Exact `0.1 C` climate step beginning in 2027
- Per-member TCRE and `X`
- First-crossing branch-year selection
- Emissions zeroing after stabilization or return
- BGC and RAD coupling semantics
- Preservation of `run_id` and year columns

Run validation in this order:

1. Helper and unit tests
2. One-member smoke tests for each execution strategy
3. Compare `esm-hist-ext` CO2 with `hist-ext`
4. Compare `hist-ext-carbon` fluxes with `hist-ext`
5. Check that all 15 expected output files can be produced
6. Run the full ensemble only after smoke tests pass
