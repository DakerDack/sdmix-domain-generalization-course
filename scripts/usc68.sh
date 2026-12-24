#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
action=${1:-check}
case "$action" in
  stop) touch STOP; echo "Pause requested. Wait for checkpoints and export."; exit 0 ;;
  check|train|resume|export) ;;
  *) echo "Use check, train, stop, resume or export"; exit 1 ;;
esac
exec 9>.usc68.lock
flock -n 9 || { echo "USC68 already active"; exit 1; }
if [[ -d ../SDMixCloud && $action != check && $action != export ]]; then
  exec 8>../SDMixCloud/.runner.lock
  flock -n 8 || { echo "Finish IID, scan or position first."; exit 1; }
fi
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INDEX=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
unset PYTHONHOME PYTHONPATH
[[ $(uname -m) == x86_64 ]] || { echo "Need x86_64 Linux"; exit 1; }
sha256sum --quiet -c SHA256SUMS
if [[ ! -f runtime.ready ]]; then
  tar -xzf runtime/cpython-*.tar.gz --no-same-owner
  ./python/bin/python3 -m pip --isolated install --no-index --no-cache-dir --no-compile --no-deps runtime/*.whl
  ./python/bin/python3 -m pip --isolated check
  touch runtime.ready
fi
if [[ $action == resume && -f STOP ]]; then mv STOP "STOP.$(date +%s%N)"; fi
./python/bin/python3 -B -u scripts/cloud_usc68.py "$action" 2>&1 | tee -a usc68.log
