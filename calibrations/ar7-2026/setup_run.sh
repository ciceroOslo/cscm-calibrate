#!/bin/bash
# Make a run directory for the AR7-2026 calibration from one commit of this repository.
#
#   calibrations/ar7-2026/setup_run.sh <commit> <run_dir> [<forcing_dir>]
#
# <run_dir> gets a `git archive` of <commit> (the package writes to <run_dir>/output) and a COMMIT file. The
# forcing files are checked against forcing_untracked.sha256. Commits before PR #28 track some of them only as
# symlinks into an untracked temp_indata/ directory; those are copied from <forcing_dir> (default: the pinned
# copy on the CICERO disk). Then, from <run_dir>, with ciceroscm on the path:
#
#   PYTHONPATH=src:<ciceroscm>/src python calibrations/ar7-2026/run.py check prior prune idealised history
set -euo pipefail
commit=$1
run=$2
forcing=${3:-/storage/no-backup-nac/users/bensan/cscm-esm-runs/inputs/calibration_data_RCMIP_untracked}
repo=$(git rev-parse --show-toplevel)
full=$(git -C "$repo" rev-parse --verify "$commit^{commit}")
mkdir -p "$run"
git -C "$repo" archive "$full" | tar -x -C "$run"
echo "$full" > "$run/COMMIT"
data="$run/data/calibration_data_RCMIP"
while read -r _ f; do
  if [ -L "$data/$f" ] || [ ! -e "$data/$f" ]; then
    cp --remove-destination "$forcing/$f" "$data/$f"
  fi
done < "$run/calibrations/ar7-2026/forcing_untracked.sha256"
(cd "$data" && sha256sum --quiet -c "../../calibrations/ar7-2026/forcing_untracked.sha256")
echo "run directory $run ready at $full"
