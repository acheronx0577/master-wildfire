#!/usr/bin/env bash
# Ingest all 19 tracks of 26-681-00 (never 26-691-00) and warp each full track to the Fire-D grid.
set -euo pipefail
cd /workspace/mf
export OMP_NUM_THREADS=1 GDAL_NUM_THREADS=1 PYTHONHASHSEED=0
P="$HOME/.pixi/bin/pixi run --frozen --manifest-path env-cpu/pixi.toml python"
one() {
  g=$1; s=$(basename $g .hdf); case $s in *2669100*) echo "REFUSE $s"; return 1;; esac
  d=ingest/$s; mkdir -p $d
  /usr/bin/time -v $P scripts/ingest_master_l1b.py $g --out-dir $d --split dev --incident "Sand Creek (MT)" > logs/ingest_$s.log 2>&1
  n=$(python3 -c "import json;print(json.load(open(\"$d/$s.manifest.json\"))[\"shape\"][\"lines\"])")
  /usr/bin/time -v $P scripts/swath_to_fired_grid.py $d/$s.radiance.tif $d/$s.geoloc.tif 0 $n $d/${s}_firedgrid.tif > logs/warp_$s.log 2>&1
  echo "done $s"
}
export -f one; export P
ls data/MASTERL1B_2668100_*.hdf | xargs -P 6 -I{} bash -c "one {}"
