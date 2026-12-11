"""Weight the AR7-2026 ensemble and draw the RCMIP and IPCC sets.

    CALIB_INPUTS=<inputs.json> PYTHONPATH=<checkout>/src python calibrations/ar7-2026/weight.py <run_dir> [<n_draw>]
    (n_draw 500; smaller for smoke tests)

Reads <run_dir>/output (from run.py). Writes into the same folder, so verify_draw finds every input:
    member_targets.h5                     per pruned member: RCMIP3 and AR7 target quantities, ECS/TCR/TCRE
    draw_rcmip_history_only_500{.json,_weights.npz,_manifest.json}
    draw_ipcc_metric_reweighted_500{.json,_weights.npz,_manifest.json}
    weighting_summary.txt

Both sets start from the CMIP-prior importance weights (CMIP members: model weight; box members: 1).

RCMIP (history-only): rake to the RCMIP3 v3.0.3 targets (rcmip3_targets_v3.0.3.csv, 5-95% bounds, sampled by
    the package's add_entry_to_sample_distributions). The land sink is reported, not fitted: the model's
    ocean/land sink partition is off, and fitting both collapses the weights.
IPCC (metric-reweighted): rake to the AR7 history targets (GMST 2004-23, OHC 1971-2020, aerosol ERF 2005-14,
    CO2 2023; skew-normal through 5/50/95), then multiply by the density ratio to the AR7 Ch5 chain's joint
    ECS/TCR/TCRE (log space, bandwidth 0.25 chain sd). The AR7 targets and the chain are not public: their
    paths and sha256 are in $CALIB_INPUTS (kept outside the repository), and they are symlinked into the
    output folder, not copied.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import cscm_calibrate.weigth_ensemble_from_constraints_and_draw as W
from cscm_calibrate.reproducible_draw import file_sha256, verify_draw, weighted_draw, write_weights_and_manifest
from cscm_calibrate.shared_functions import make_config_distro_json, make_constraints_config_from_RCMIP_csv
from cscm_calibrate.weighting import density_ratio_reweight, kish_ess, rake, skewnorm_through

HERE = Path(__file__).resolve().parent
RCMIP_CSV = HERE / "rcmip3_targets_v3.0.3.csv"
NDRAW, SEED, Y0 = 500, 10099, 1850
RCMIP_FIT = ["GMST", "OHC", "ERFaer", "CO2conc", "Oceancarbon"]
RCMIP_EVAL = ["Biocarbon"]
AR7_FIT = ["GMST_ar7", "OHC", "ERFaer", "CO2_ar7"]
AR7_ROW = {"GMST_ar7": "Global Mean Surface Temperature (GMST)", "OHC": "Ocean Heat Content|Global|Total",
           "ERFaer": "Effective Radiative Forcing|Aerosols", "CO2_ar7": "Atmospheric Concentrations|CO2"}
CHAIN_BANDWIDTH = 0.25
METRICS = ["ECS", "TCR", "TCRE"]


def mean(a, y0, y1):
    return a[:, y0 - Y0:y1 - Y0 + 1].mean(1)


def member_targets(out, ids):
    parts = []
    for f in sorted((out / "history_series").glob("chunk_*.npz"), key=lambda f: int(f.stem.split("_")[1])):
        z = np.load(f, allow_pickle=True)
        parts.append(pd.DataFrame({
            "row": z["rows"], "id": z["ids"].astype(str),
            "GMST": mean(z["gmst"], 2014, 2023) - mean(z["gmst"], 1850, 1900),
            "GMST_ar7": mean(z["gmst"], 2004, 2023) - mean(z["gmst"], 1850, 1900),
            "OHC": z["ohc"][:, 2020 - Y0] - z["ohc"][:, 1971 - Y0],
            "ERFaer": mean(z["erfaer"], 2005, 2014),
            "CO2conc": mean(z["co2"], 2014, 2023), "CO2_ar7": z["co2"][:, 2023 - Y0],
            "Oceancarbon": mean(z["ocean_flux"], 2014, 2023), "Biocarbon": mean(z["land_flux"], 2014, 2023),
            "GSAT": mean(z["gsat"], 2014, 2023) - mean(z["gsat"], 1850, 1900)}))
    d = pd.concat(parts).sort_values("row").reset_index(drop=True)
    if len(d) != len(ids) or not (d.id.to_numpy() == ids).all():
        sys.exit(f"history_series covers {len(d)} of {len(ids)} pruned members: run.py history not finished")
    with pd.HDFStore(out / "data_all_targs_paramats_include_idealised.h5", "r") as st:
        targ = st["targ"].reset_index(drop=True)
    for k in METRICS:
        d[k] = pd.to_numeric(targ[k]).to_numpy()
    return d.drop(columns=["row", "id"])


def private_input(name, out):
    """Check a non-public input against $CALIB_INPUTS and symlink it next to the draws."""
    if "CALIB_INPUTS" not in os.environ:
        sys.exit("set CALIB_INPUTS to the inputs.json that pins the inputs outside the repository")
    rec = json.load(open(os.environ["CALIB_INPUTS"]))[name]
    src = Path(rec["file"])
    if file_sha256(src) != rec["sha256"]:
        sys.exit(f"{name}: {src} does not match the sha256 in $CALIB_INPUTS")
    link = out / src.name
    if not link.exists():
        link.symlink_to(src)
    return link


def wq(x, w, q=(0.05, 0.5, 0.95)):
    o = np.argsort(x)
    return np.interp(q, np.cumsum(w[o]) / w.sum(), x[o])


def main(run_dir, ndraw=NDRAW):
    out = Path(run_dir).resolve() / "output"
    ids = np.load(out / "valid_sample_ids_all_chunks.npy", allow_pickle=True).astype(str)
    with pd.HDFStore(out / "data_all_targs_paramats.h5", "r") as st:
        par = st["parammat"].reset_index(drop=True).apply(pd.to_numeric)
    side_file = next(out.glob("configs_*__cmip_prior.csv"))
    side = pd.read_csv(side_file, index_col="Index", dtype={"Index": str}).loc[ids]
    box = (side.source == "box").to_numpy()
    w0 = np.where(box, 1.0, side.model_weight.to_numpy(float))
    data = member_targets(out, ids)
    data.to_hdf(out / "member_targets.h5", key="targ", mode="w")

    # RCMIP3 targets, as the package reads them
    cc = make_constraints_config_from_RCMIP_csv(str(RCMIP_CSV))
    cc = {k: list(cc[k]) for k in cc.columns}
    ts_rcmip = {}
    for j in range(len(cc["Varname_short"])):
        ts_rcmip = W.add_entry_to_sample_distributions(samples=ts_rcmip, constraint_config=cc, varnum=j)
    w_rcmip = rake({k: data[k].to_numpy() for k in RCMIP_FIT}, ts_rcmip, w0)

    # AR7 targets and the chain (not public)
    ar7_file = private_input("ar7_targets", out)
    chain_file = private_input("ch5_chain_joint", out)
    ar7 = pd.read_csv(ar7_file).set_index("Variable")
    ar7_q = {k: ar7.loc[row, ["5th", "50th", "95th"]].astype(float).tolist() for k, row in AR7_ROW.items()}
    ts_ar7 = {k: skewnorm_through(*q).rvs(size=10**5, random_state=43178 + i) for i, (k, q) in enumerate(ar7_q.items())}
    w_hist_ar7 = rake({k: data[k].to_numpy() for k in AR7_FIT}, ts_ar7, w0)
    chain = pd.read_csv(chain_file)[["ecs", "tcr", "tcre"]].to_numpy()
    w_ipcc, uncovered = density_ratio_reweight(data[METRICS].to_numpy(), w_hist_ar7, chain,
                                               bandwidth=CHAIN_BANDWIDTH)

    sets = {
        "rcmip_history_only": (w_rcmip, {
            "set": "RCMIP phase 3 submission (history-only)",
            "start_weights": f"CMIP-prior importance weights ({side_file.name}: model_weight; box 1)",
            "targets": f"{RCMIP_CSV.name} via make_constraints_config_from_RCMIP_csv (5-95% bounds)",
            "fitted": RCMIP_FIT, "evaluated_not_fitted": RCMIP_EVAL,
            "raking": "cscm_calibrate.weighting.rake, 100 bins, 60 iterations"},
            {"rcmip3_targets": RCMIP_CSV}),
        "ipcc_metric_reweighted": (w_ipcc, {
            "set": "IPCC AR7 assessment (metric-reweighted)",
            "start_weights": f"CMIP-prior importance weights ({side_file.name}: model_weight; box 1)",
            "targets": {k: ar7_q[k] for k in AR7_FIT}, "target_samples": "skewnorm_through 5/50/95, "
            "1e5 draws, random_state 43178 + i", "fitted": AR7_FIT,
            "raking": "cscm_calibrate.weighting.rake, 100 bins, 60 iterations",
            "metric_reweighting": f"density_ratio_reweight to {chain_file.name} (log ECS/TCR/TCRE on GSAT), "
            f"bandwidth {CHAIN_BANDWIDTH}, 72^3 grid over +-5 chain sd",
            "chain_mass_uncovered": uncovered},
            {"ar7_targets": ar7_file, "chain_samples": chain_file}),
    }
    rows, checks = {}, {}
    for name, (w, config, extra_inputs) in sets.items():
        stem = out / f"draw_{name}_{ndraw}"
        drawn = weighted_draw(ids, w, ndraw, SEED)
        write_weights_and_manifest(
            str(stem), ids, w, drawn, SEED, constraint_config=config,
            inputs={"member_targets": out / "member_targets.h5", "sample_ids": out / "valid_sample_ids_all_chunks.npy",
                    "paramat": out / "data_all_targs_paramats.h5", "cmip_prior_sidecar": side_file,
                    "run_provenance": out / "provenance.json",
                    **{k: out / Path(v).name for k, v in extra_inputs.items() if k != "rcmip3_targets"}},
            extra={"recipe_rcmip3_targets_sha256": file_sha256(RCMIP_CSV)})
        make_config_distro_json(par.iloc[drawn, :].to_numpy().transpose(), par.columns, f"{stem.name}.json",
                                index_list=ids[drawn], output_dir=str(out))
        checks[name] = verify_draw(f"{stem}_manifest.json")
        r = {"kish_ess": round(kish_ess(w)), "top_member": round(w.max(), 4), "box_share": round(w[box].sum(), 3)}
        for c in data.columns:
            q = wq(data[c].to_numpy(), w)
            r[c] = f"{q[1]:.3g} [{q[0]:.3g}, {q[2]:.3g}]"
        rows[name] = r
    rows["prior (pruned, CMIP weights)"] = {c: "{1:.3g} [{0:.3g}, {2:.3g}]".format(*wq(data[c].to_numpy(), w0))
                                            for c in data.columns}
    tab = pd.DataFrame(rows).T
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    with open(out / "weighting_summary.txt", "w") as fh:
        for f in (sys.stdout, fh):
            print(f"{len(ids)} pruned members ({box.sum()} box); chain mass uncovered {uncovered:.3f}", file=f)
            for cols in (["kish_ess", "top_member", "box_share"], ["GMST", "GMST_ar7", "OHC", "ERFaer"],
                         ["CO2conc", "CO2_ar7", "Oceancarbon", "Biocarbon"], ["GSAT", *METRICS]):
                print(tab[cols].to_string(), file=f)
            for k, v in checks.items():
                print(f"verify_draw {k}: {v}", file=f)
    if not all(all(v.values()) for v in checks.values()):
        sys.exit("verify_draw failed")


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:3]))
