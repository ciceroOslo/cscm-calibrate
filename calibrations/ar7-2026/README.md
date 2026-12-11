# AR7-2026 calibration

One 2M-member CICERO-SCM ensemble, weighted two ways:

| Set | Use | History targets | Then |
|---|---|---|---|
| history-only | RCMIP phase 3 submission | RCMIP3 v3.0.3 (`rcmip3_targets_v3.0.3.csv`), land sink not fitted | 500-member draw |
| metric-reweighted | IPCC AR7 assessment | AR7 history targets (not public) | × AR7 Ch5 chain joint ECS/TCR/TCRE density ratio (not public), 500-member draw |

## Design

- **Prior.** Latin hypercube over the box ranges in `config.json`. The thermal response parameters (lambda, rlamdo, akapa, cpi, W, beto, mixed, ocean_efficacy) are then replaced by draws from per-ESM CICERO-SCM fits to 50 CMIP6/7 models. Each model gets an equal number of samples, and 15% of samples stay in the box. Each sample's source model and model weight go to `output/configs_*__cmip_prior.csv`.
- **No PDO.** No PDO index series and no PDO parameters: the pattern effect is the aerosol term `delta_lambda_aero` only.
- **History.** 1750–2023 with RCMIP3 historical forcing; ciceroscm ≥ 2.1.5 (true total aerosol ERF).
- **Pruning.** 0.17 K RMS to observed GMST.
- **ECS, TCR, TCRE.** Computed on GSAT ("Surface Air Temperature Change"). ECS is the Gregory regression over 150 years of abrupt-4xCO2, TCR is the 1pctCO2 value at doubling, and TCRE is esm-flat10 at year 100.
- **Observational history targets.** Use blended GMST.

## Inputs outside the repository

A private `inputs.json` (path in `CALIB_INPUTS`) pins each one by sha256:
- the CMIP response prior;
- the AR7 history targets (not public);
- the Ch5 chain samples (not public).

`run.py check` and `weight.py` stop if a file doesn't match its pin. `inputs.template.json` shows the format.

`forcing_untracked.sha256` pins the forcing files run 1 used. Run 1's commit predates #28, which committed these files: before it, some were only symlinks into an untracked `temp_indata/` and the idealised ones were missing. `setup_run.sh` fills them in from a pinned copy. Runs from later commits don't need this.

## Regenerate

```bash
calibrations/ar7-2026/setup_run.sh <commit> <run_dir>
cd <run_dir>
CALIB_INPUTS=<inputs.json> PYTHONPATH=src:<ciceroscm export>/src python calibrations/ar7-2026/run.py check prior prune idealised history
```

`check` writes `output/provenance.json`, which records the export commit, the ciceroscm commit, and the sha256 of the config, targets, inputs and forcing files.

Then weight and draw both sets. This is post-processing on `output/` and takes minutes:

```bash
CALIB_INPUTS=<inputs.json> PYTHONPATH=<checkout>/src python calibrations/ar7-2026/weight.py <run_dir>
```

It writes the following into `<run_dir>/output/`:
- `draw_rcmip_history_only_500.json` and `draw_ipcc_metric_reweighted_500.json`, each with weights and a manifest;
- `member_targets.h5`;
- `weighting_summary.txt`.

Each manifest names the weighting code commit, the sha256 of every input (including the run's `provenance.json` and the private inputs), the fitted constraints, and the draw seed (10099). `verify_draw` must pass for both sets.

- **RCMIP (history-only).** Rakes the CMIP-prior weights to the RCMIP3 targets: GMST, OHC, aerosol ERF, CO₂ and the ocean sink. The land sink is evaluated, not fitted. The model's ocean/land partition is off (ocean about 1.9, land about 4.4 Pg C/yr against 3.1 / 2.7), and fitting both collapses the weights onto about 120 effective members.
- **IPCC (metric-reweighted).** Rakes the CMIP-prior weights to the AR7 history targets, then applies `density_ratio_reweight` to the Ch5 chain's joint ECS/TCR/TCRE at bandwidth 0.25.

## Runs

| Run | Commit | ciceroscm | Directory |
|---|---|---|---|
| 10 Dec 2026 | 4e7dfce | de2a84e (2.1.5) | `/storage/no-backup-nac/users/bensan/cscm-esm-runs/ar7_2026` |

**Run 1** (10–11 Dec 2026). The steps took 4.9 h (prior), 1 min (prune), 7.2 h (idealised) and 1.3 h (history). Pruning kept 596,595 of 2M members. The history rerun reproduced the prior step's temperatures exactly. `verify_draw` passes for both sets.

History-only (RCMIP) set, medians [5–95%] of the weighted ensemble. Kish ESS is 1422.

| ECS (K) | TCR (K) | TCRE (K/1000 PgC) | ERFaer (W/m²) | OHC (ZJ) | Ocean sink (PgC/yr) | Land sink (PgC/yr, not fitted) |
|---|---|---|---|---|---|---|
| 4.84 [2.57, 8.12] | 2.28 [1.67, 3.09] | 1.84 [1.29, 2.54] | −1.25 [−1.76, −0.58] | 435 [317, 561] | 3.1 [2.28, 3.92] | 3.75 [2.87, 4.63] |

The metric-reweighted (IPCC) results depend on inputs that aren't public, so they aren't recorded here.
