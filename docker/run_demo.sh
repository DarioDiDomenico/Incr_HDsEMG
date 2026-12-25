#!/usr/bin/env bash
# Default command of the image: the experiments of the paper on the mounted DELTA data.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1  # one per worker
SUBJECTS=${SUBJECTS:-P07}
if [ ! -d /data/DELTA ]; then
  echo "[demo] /data/DELTA is not mounted: running the synthetic check only"
  exec python3 /opt/demo/synthetic_check.py
fi
read -r -a subjects <<< "$SUBJECTS"
for s in "${subjects[@]}"; do
  [ -f "/data/DELTA/$s/5/${s}_05.h5" ] || { echo "[demo] /data/DELTA/$s is not complete: see docker/README.md"; exit 2; }
done
args=(--subjects "${subjects[@]}" --perms "${N_PERMS:-36}" --workers "${WORKERS:-3}")
if [ "${EXTRAS:-0}" = 1 ]; then args+=(--extras); fi
exec python3 /opt/demo/demo.py "${args[@]}"
