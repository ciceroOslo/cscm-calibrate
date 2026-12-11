"""Run the model steps of the AR7-2026 calibration (CMIP-informed prior, no PDO).

    python calibrations/ar7-2026/run.py <step> [<step> ...]     steps: check prior prune idealised history
    CALIB_CONFIG=<other.json> to run a smoke test with a smaller config
    CALIB_INPUTS=<inputs.json> the sha256 pins of the inputs kept outside the repository (needed by check)

Run from a `git archive` export of the commit you want to cite, with ciceroscm on the path. The package writes
to <export>/output (fixed by the package), so each export is one run.

    check      record the code and inputs (commits, sha256) in output/provenance.json; stops if an input's
               sha256 differs from $CALIB_INPUTS
    prior      2M prior ensemble (CMIP prior for the response parameters, defensive fraction 0.15), history
               1750-2023 with RCMIP3 historical forcing
    prune      keep members within 0.17 K RMS of observed GMST
    idealised  abrupt-4xCO2, 1pctCO2, esm-flat10 for pruned members: ECS (Gregory), TCR, TCRE on GSAT
    history    rerun history for pruned members, saving annual 1850-2023 series of every variable the
               RCMIP3 and AR7 targets and the perfect-model test need -> output/history_series/chunk_{c}.npz;
               checks the blended temperature against the prior step's saved series

Weighting and draws (RCMIP, IPCC) are post-processing on these outputs: see README.md.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CONFIG = Path(os.environ.get("CALIB_CONFIG", HERE / "config.json")).resolve()  # override for smoke tests
TARGETS = HERE / "rcmip3_targets_v3.0.3.csv"
HIST_VARS = {"gmst": "Surface Air Ocean Blended Temperature Change", "gsat": "Surface Air Temperature Change",
             "ohc": "Heat Content|Ocean", "erfaer": "Effective Radiative Forcing|Anthropogenic|Aerosol",
             "co2": "Atmospheric Concentrations|CO2", "ocean_flux": "Carbon Flux|Ocean",
             "land_flux": "Carbon Flux|Land"}
Y0, Y1 = 1850, 2023


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pipeline():
    from cscm_calibrate.cscm_calibrate import CSCMCalibrationPipeline
    return CSCMCalibrationPipeline(config_file=str(CONFIG), constraints_to_read_separately=str(TARGETS))


def output_dir():
    from cscm_calibrate.shared_functions import get_project_root
    d = Path(get_project_root()) / "output"
    d.mkdir(exist_ok=True)
    return d


def check():
    import ciceroscm
    import cscm_calibrate
    if "CALIB_INPUTS" not in os.environ:
        sys.exit("set CALIB_INPUTS to the inputs.json that pins the inputs outside the repository")
    inputs = json.load(open(os.environ["CALIB_INPUTS"]))
    pc = json.load(open(CONFIG))["prior_configs"]
    found = {"cmip_prior": pc["cmip_prior"]["file"]}
    bad = {k: v for k, v in found.items() if sha256(v) != inputs[k]["sha256"]}
    if bad:
        sys.exit(f"input sha256 differs from $CALIB_INPUTS: {bad}")
    data = Path(cscm_calibrate.__file__).parents[2] / "data" / "calibration_data_RCMIP"
    prov = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cscm_calibrate": str(Path(cscm_calibrate.__file__).parent),
        "ciceroscm": str(Path(ciceroscm.__file__).parent),
        "ciceroscm_version": getattr(ciceroscm, "__version__", None),
        # a `git archive` export of ciceroscm carries its commit in COMMIT next to src/
        "ciceroscm_commit": (Path(ciceroscm.__file__).parents[2] / "COMMIT").read_text().strip()
        if (Path(ciceroscm.__file__).parents[2] / "COMMIT").exists() else None,
        "export_commit": (Path(cscm_calibrate.__file__).parents[2] / "COMMIT").read_text().strip()
        if (Path(cscm_calibrate.__file__).parents[2] / "COMMIT").exists() else None,
        "config_sha256": sha256(CONFIG), "targets_sha256": sha256(TARGETS),
        "inputs": {k: {"file": v, "sha256": sha256(v)} for k, v in found.items()},
        "forcing_data_sha256": {p.name: sha256(p) for p in sorted(data.glob("*")) if p.is_file()},
        "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
    }
    json.dump(prov, open(output_dir() / "provenance.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in prov.items() if k != "forcing_data_sha256"}, indent=1))


def history():
    """Rerun history for the pruned members and save the series (resumable, chunk by chunk)."""
    from ciceroscm.parallel.distributionrun import DistributionRun
    from cscm_calibrate.set_up_calibration_configs_and_run import define_scendata_for_scm
    from cscm_calibrate.shared_functions import make_config_distro_json

    pipe = pipeline()
    pc = pipe.configs["prior_configs"]
    out = output_dir()
    dest = out / "history_series"
    dest.mkdir(exist_ok=True)
    scen = define_scendata_for_scm(
        test_data_dir=pc["input_dir"], gaspam=pc["gases"], df_nat_ch4=pc["nat_ch4"], df_nat_n2o=pc["nat_n2o"],
        df_conc=pc["conc"], df_emis=pc["emis"], nystart=pc["nystart"], emstart=pc["emstart"], nyend=pc["nyend"],
        sunvolc=pc.get("sunvolc", 0), rf_volc_file=pc.get("rf_volc_file"), rf_solar_file=pc.get("rf_solar_file"),
        rf_luc_file=pc.get("rf_luc_file"), pdo_timeseries=pc.get("pdo_timeseries_path"))
    ids = np.load(out / "valid_sample_ids_all_chunks.npy", allow_pickle=True).astype(str)
    with pd.HDFStore(out / "data_all_targs_paramats.h5", "r") as st:
        par = st["parammat"].reset_index(drop=True).apply(pd.to_numeric)
    assert len(par) == len(ids)
    n_prior, chunk = pc["distnums"], pc["chunk_size"]
    workers = pc["max_workers"]

    def prior_temp(idlist):
        o = np.full((len(idlist), Y1 - Y0 + 1), np.nan, np.float32)
        ch = np.array([int(s.split("_")[1]) for s in idlist])
        for c in np.unique(ch):
            sid = np.load(out / f"sample_ids_{n_prior}_chunk_{c}.npy", allow_pickle=True).astype(str)
            ts = np.load(out / f"temp_{n_prior}_chunk_{c}_{Y0}-{Y1}.npy")
            pos = pd.Series(np.arange(len(sid)), index=sid)
            m = ch == c
            o[m] = ts[pos.loc[idlist[m]].to_numpy()]
        return o

    nchunk = -(-len(ids) // chunk)
    print(f"history: {len(ids)} pruned members, {nchunk} chunks, {workers} workers", flush=True)
    for c in range(nchunk):
        f = dest / f"chunk_{c}.npz"
        if f.exists():
            continue
        rows = np.arange(c * chunk, min((c + 1) * chunk, len(ids)))
        make_config_distro_json(par.iloc[rows].to_numpy().transpose(), par.columns, f"hist_{c}.json",
                                index_list=ids[rows], output_dir=str(dest))
        res = DistributionRun(None, json_file_name=str(dest / f"hist_{c}.json"),
                              numvalues=len(rows)).run_over_distribution(scen, list(HIST_VARS.values()),
                                                                         max_workers=workers)
        (dest / f"hist_{c}.json").unlink()
        ycols = [y for y in res.columns if isinstance(y, (int, np.integer)) and Y0 <= y <= Y1]
        assert len(ycols) == Y1 - Y0 + 1
        o = {"rows": rows, "ids": ids[rows]}
        for k, v in HIST_VARS.items():
            sub = res.loc[res["variable"] == v].set_index("run_id")
            assert len(sub) == len(rows), (v, len(sub))
            o[k] = sub.loc[ids[rows], ycols].to_numpy(np.float32)
        d = np.nanmax(np.abs(o["gmst"] - prior_temp(o["ids"])))
        assert d < 1e-3, f"chunk {c}: history rerun does not reproduce the prior step ({d})"
        np.savez(f, **o)
        print(f"history chunk {c + 1}/{nchunk} done (max |blended - prior| {d:.1e})", flush=True)


def main(steps):
    for s in steps:
        t0 = time.time()
        print(f"STEP {s} start {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        if s == "check":
            check()
        elif s == "prior":
            pipeline()._run_prior_ensemble(continue_from_existing=True)
        elif s == "prune":
            pipeline().prune_distribution()
        elif s == "idealised":
            pipeline().run_additional_experiments_post_pruning(continue_from_existing=True)
        elif s == "history":
            history()
        else:
            raise ValueError(f"unknown step {s}")
        print(f"STEP {s} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
