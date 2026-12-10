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

`inputs.json` pins each one by sha256:
- the CMIP response prior;
- the AR7 history targets (not public);
- the Ch5 chain samples (not public).

`forcing_untracked.sha256` pins the forcing files that the repository tracks only as symlinks into an untracked `temp_indata/`.

## Regenerate

```bash
calibrations/ar7-2026/setup_run.sh <commit> <run_dir>
cd <run_dir>
PYTHONPATH=src:<ciceroscm export>/src python calibrations/ar7-2026/run.py check prior prune idealised history
```

`check` writes `output/provenance.json`, which records the export commit, the ciceroscm commit, and the sha256 of the config, targets, inputs and forcing files.

Weighting and draws are post-processing on `output/` and take minutes. Each draw has a manifest naming its weights, inputs and code commit (`reproducible_draw`, seed 10099).

## Runs

| Run | Commit | ciceroscm | Directory |
|---|---|---|---|
| 10 Dec 2026 | 4e7dfce | de2a84e (2.1.5) | `/storage/no-backup-nac/users/bensan/cscm-esm-runs/ar7_2026` |
