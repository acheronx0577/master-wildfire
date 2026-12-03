#!/usr/bin/env bash
# Deterministic ingest entrypoint: pinned env (env/pixi.lock, --frozen) + fixed thread count.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 GDAL_NUM_THREADS=1 PYTHONHASHSEED=0
exec ~/.pixi/bin/pixi run --frozen --manifest-path env/pixi.toml python scripts/ingest_master_l1b.py "$@"
