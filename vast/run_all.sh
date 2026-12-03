#!/bin/bash
# Sequential GPU pipeline: t11 crop parity, PCA basis fit on track 11, then all 19 tracks. Refuses Sept 8 (2669100).
set -u
cd /workspace/mf
export PYTHONPATH=/workspace/mf/upstream/SIT_FUSE/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SITFUSE_MP_NORM=batch
PY=/workspace/mf/env-gpu/.pixi/envs/default/bin/python
PYC=/workspace/mf/env-cpu/.pixi/envs/default/bin/python
export PROJ_DATA=/workspace/mf/env-gpu/.pixi/envs/default/share/proj PROJ_LIB=/workspace/mf/env-gpu/.pixi/envs/default/share/proj GDAL_DATA=/workspace/mf/env-gpu/.pixi/envs/default/share/gdal
T11=MASTERL1B_2668100_11_20260811_2310_2320_V01
echo "start $(date -u +%FT%TZ)" >> logs/run_all.log
# 1) crop parity input
mkdir -p runs/parity_t11_crop
$PYC scripts/swath_to_fired_grid.py ingest/$T11/$T11.radiance.tif ingest/$T11/$T11.geoloc.tif 1400 2100 runs/parity_t11_crop/${T11}_L1400-2100_firedgrid.tif > logs/parity_t11_crop_warp.log 2>&1
sha256sum runs/parity_t11_crop/${T11}_L1400-2100_firedgrid.tif >> logs/run_all.log
/usr/bin/time -v $PY scripts/run_track.py runs/parity_t11_crop/${T11}_L1400-2100_firedgrid.tif runs/parity_t11_crop/gpu --device cuda --no-embed > logs/parity_t11_crop_gpu.log 2>&1; echo "crop gpu rc=$?" >> logs/run_all.log
# 2) PCA fit on track 11 (embedding stats too)
/usr/bin/time -v $PY scripts/run_track.py ingest/$T11/${T11}_firedgrid.tif runs/_pcafit_t11 --device cuda --fit-pca runs/pca_basis_track11.npz > logs/pcafit_t11.log 2>&1; echo "pcafit rc=$? $(date -u +%FT%TZ)" >> logs/run_all.log
# 3) all tracks
for f in ingest/*/MASTERL1B_2668100_*_firedgrid.tif; do
  case "$f" in *2669100*) echo "REFUSED $f" >> logs/run_all.log; continue;; esac
  s=$(basename $f _firedgrid.tif)
  /usr/bin/time -v $PY scripts/run_track.py $f runs/tracks/$s --device cuda --pca runs/pca_basis_track11.npz > logs/track_$s.log 2>&1
  echo "track $s rc=$? $(date -u +%FT%TZ)" >> logs/run_all.log
done
echo "ALLDONE $(date -u +%FT%TZ)" >> logs/run_all.log
