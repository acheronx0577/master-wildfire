# master-wildfire

Private checkpoint repo for the MASTER wildfire project. We use NASA MASTER airborne imagery of the **Sand Creek (MT)** fire, flight **26-681-00** (11 August 2026), and the published SIT-FUSE fire/smoke model to map **land, fire, smoke, and cloud** as separate layers.

The working tree lives at `/workspace/master-fire/` on the project machine. This repository is a lean checkpoint: code, pins, manifests, logs, and figures. It does **not** contain raw granules, the SIT-FUSE encoder weights, or large rasters. The v5 portable folder includes only the small MLP head (`head_state.pt`, `head.onnx`, about 80 KB each).

Checkpoint 1 (`cp1-gpu-inference`) is **Phase 1 setup + frozen GPU inference on all 19 tracks of 26-681-00 + result figures**. Checkpoint 2 (`cp2-layers4-v0`) adds the **provisional v0 four-layer map** (LAND, FIRE, SMOKE, CLOUD), the cluster-to-class table, overview figures, and a simple HTML viewer with on/off toggles. Checkpoint 3 (`checkpoints/v5_2026-12-03/`) adds the **v4 SIT-FUSE head + v5 v0-plume blend**, a portable CPU/GPU/auto runner (small MLP weights and ONNX, not the frozen SIT-FUSE encoder), build/eval scripts, metrics, and comparison figures. Later work and anything under `phase3/` stay out of this repo until they are frozen. The public website (`wildfire-showcase`) is a separate project and is never copied here.

For the current model, see the next section. `STATUS.md` and `RESULTS.md` cover the early checkpoints.

## Current state (5 December 2026): start here

The current work is the rebuild in [`rebuild/2026-12-03/`](rebuild/2026-12-03/README.md): **model v2 with the per-pixel column rule**. It replaces the SIT-FUSE-based layers below for smoke and cloud.

- **What it is:** a physics-taught gradient-boosting classifier on 65 MASTER features that maps fire, column smoke, detached cloud, thin cloud, smoke, land and water. No hand labels in training.
- **How it was graded:** independent public instruments, not clicks: CPL lidar (odd passes kept hidden), GOES-18 smoke, cloud, fire and cloud-top height, and VIIRS 375 m fire.
- **Headline:** 68.3 % lidar agreement on hidden Sand Creek passes (was 61.4 %). Beats SIT-FUSE overall (64.4 vs 62.6 %) and balanced (67.1 vs 54.1 %); SIT-FUSE is better on thin cloud.
- **Strong:** smoke plumes over active fire, fire, clear ground and water, thick and high cloud.
- **Weak:** thin cloud (45–52 % on the lidar), old high smoke with no fire, high cloud on smoky days.
- **Decision log:** [`rebuild/2026-12-03/FINDINGS.md`](rebuild/2026-12-03/FINDINGS.md). Model weights are not in git; `rebuild/2026-12-03/code/selflearn.py` retrains them.

Everything below this section describes the earlier checkpoints (2–3 December) and is kept as history. `STATUS.md` and `RESULTS.md` describe those checkpoints too, not the current model.

## 3 December 2026 handoff (v0–v9c review package)

A self-contained package of later work — what we did, what failed, the challenges, and every source cited on disk — is in [`handoff/2026-12-03/`](handoff/2026-12-03/MASTER_PROJECT_SUMMARY.md). Start at [`handoff/README.md`](handoff/README.md).

That package is the entry point for a new reader continuing the smoke/cloud work. It does not replace the earlier checkpoints in this repo, and it does not include L1B granules, class rasters, or model weights. (At the time, flight **26-691-00** was still off limits; see below.)


## What works, and what does not

- **Fire looks good.** On the Aug 11 flight, the model's fire pixels line up with the glowing fire front in every track (about 12 pixels on track 16 up to about 38,000 on track 10). GPU and CPU outputs on the test crop differ on only 3 of 884,069 pixels. This is not yet checked against independent ground-truth fire maps.
- **Smoke from the 2019 table is broken.** The original FIREX cluster-to-label list calls 98–100% of every Sand Creek track smoke, including clear green land.
- **v0 four-layer map is provisional.** A new cluster-to-class table labels LAND, FIRE, SMOKE, and CLOUD from spectral rules plus the upstream fire list. Thresholds were picked from the data and are not expert-validated. Cluster-level labels can mix thin smoke with land. Phase 3 expert spots are meant to replace this.

## Pinned versions

| Piece | Pin | Notes |
| --- | --- | --- |
| SIT-FUSE | [`nlahaye/SIT_FUSE`](https://github.com/nlahaye/SIT_FUSE) `@ e961d28fb0cade78b5d577c2d7750a53d7a459d4` | Apply `patches/sitfuse_e961d28_multiprototypes_batchnorm_compat.diff` and set `SITFUSE_MP_NORM=batch`. The 2019 checkpoint uses BatchNorm1d; unpatched e961d28 uses LayerNorm and will not load. |
| FIREX-AQ 2019 model | Hugging Face [`njlahaye/FIREX_AQ_2019_Fire_Smoke`](https://huggingface.co/njlahaye/FIREX_AQ_2019_Fire_Smoke) `@ da6b863aa994a3cf5b2c6692f3deb7698a5459c4` | `MASTER/` folder only. File hashes are in `logs/sha256_hf_master.txt` and `manifests/model_assets.json`. |
| CPU env | `env/pixi.toml` + `env/pixi.lock` | sha256 `664f501d7c69ac91b9593b5b8fbcf4c36e8152018ff3e2d82cc82bf82aaae613` (lock), `4eab489dbb6d9f1812edf1e1ab375c4b4702a0f02bdeca198610d762218b70a7` (toml) |
| GPU env | `env-gpu/pixi.toml` + `env-gpu/pixi.lock` | Used on the Vast.ai run (PyTorch 2.13, CUDA 12.9). Fresh solve; not frozen to the CPU lock. |

## The Sept 8 flight (26-691-00): used once, as a frozen test

Flight **26-691-00** (8 September 2026, archive `MASTERL1BV01_20260908.tgz`) was the locked test set. On 4 December 2026, with Hades's go, the frozen model was run on it **once**; nothing was trained or tuned on it, and the result is in `rebuild/2026-12-03/results/f691/`. Never train or tune on it. The early ingest scripts still refuse granules whose flight number is `26-691-00` (or filename `*2669100*`) unless `--split locked` is passed; the rebuild code needs `HADES_GO_691` to open it.

## Rebuild the environment

CPU (this machine):

```bash
cd env
pixi install --frozen
```

GPU (a CUDA 12 machine, for example a future 5090 rental):

```bash
cd env-gpu
pixi install --frozen
```

Do not run `pixi install` without `--frozen` unless you intend to retie the lockfile.

## Re-download data and code

Create the same directories the working tree uses (`data/`, `ingest/`, `models/`, `upstream/`). None of these are in git.

**1. SIT-FUSE + compat patch**

```bash
git clone https://github.com/nlahaye/SIT_FUSE.git upstream/SIT_FUSE
git -C upstream/SIT_FUSE checkout e961d28fb0cade78b5d577c2d7750a53d7a459d4
git -C upstream/SIT_FUSE worktree add ../SIT_FUSE_e961d28_bncompat e961d28fb0cade78b5d577c2d7750a53d7a459d4
git -C upstream/SIT_FUSE_e961d28_bncompat apply ../../patches/sitfuse_e961d28_multiprototypes_batchnorm_compat.diff
export SITFUSE_MP_NORM=batch
export PYTHONPATH="$PWD/upstream/SIT_FUSE_e961d28_bncompat/src${PYTHONPATH:+:$PYTHONPATH}"
```

**2. Model weights (Hugging Face)**

```bash
pixi run --frozen --manifest-path env/pixi.toml \
  huggingface-cli download njlahaye/FIREX_AQ_2019_Fire_Smoke \
  --revision da6b863aa994a3cf5b2c6692f3deb7698a5459c4 \
  --include "MASTER/**" \
  --local-dir models/hf_da6b863
(cd models/hf_da6b863 && sha256sum -c ../../logs/sha256_hf_master.txt)
```

**3. Sand Creek MASTER L1B, flight 26-681-00 only**

```bash
mkdir -p data/inspyre
# 3,821,902,302 bytes
# sha256 ceb0b990338cf2ea5037ff27ff914275b97047e2a85eba0069de92e053e815f0
curl -L --fail -o data/inspyre/MASTERL1BV01_20260811.tgz \
  https://asapdata.arc.nasa.gov/share/INSPYRE/MASTERL1BV01_20260811.tgz
# Then tar -tf / extract the 19 track granules. Inventories: manifests/ and inventory/.
# Do NOT download https://asapdata.arc.nasa.gov/share/INSPYRE/MASTERL1BV01_20260908.tgz
```

**4. Fire-D v5 reference scene (engineering only; labels are not independent ground truth)**

From [Zenodo 10.5281/zenodo.15428368](https://doi.org/10.5281/zenodo.15428368), download only:

- `MASTER_Radiances.tgz` (archive md5 `1b088c5ded2cb55cd70d9acdb7b9ab39`)
- `MASTER_Labels.tgz` (archive md5 `e3a812c4ddfff0c8d4aee1111429aa35`)

Keep the FIREX-AQ 2019 scene `MASTERL1B_1981725_02_20190817_0025_0026_V01`.

**5. Ingest and run**

Commands are in the original working-tree notes and in `scripts/` / `vast_run_26-681-00/scripts/`. A typical CPU ingest of one granule:

```bash
scripts/ingest.sh data/inspyre/MASTERL1B_2668100_11_20260811_2310_2320_V01.hdf \
  --out-dir ingest/sandcreek_2668100_11 --split dev --incident "Sand Creek (MT)" --warp
```

The 19-track GPU pipeline is `vast_run_26-681-00/scripts/run_all.sh` (chunked frozen inference, refuses `2669100`).

## Figures in this checkpoint

Fire-tracking figures under `figures/`, built by `figures/src/make_figures.py` (numbers also in `figures/figure_stats.json`):

- `overview.png` — all 19 tracks, fire in red
- `closeup_track09.png`, `closeup_track10.png`, `closeup_track11.png`
- `smoke_problem.png` — upstream mapping calling nearly everything smoke
- `parity.png` — GPU vs CPU check

Four-layer v0 (LAND / FIRE / SMOKE / CLOUD), provisional:

- `figures/layers4_overview.png`, `figures/layers4_track11.png`
- Mapping table and counts: `vast_run_26-681-00/layers4/cluster_to_class4_v0.json`, `class4_pixel_counts.json`
- Build scripts: `vast_run_26-681-00/layers4/src/`
- Toggleable viewer: `vast_run_26-681-00/viewer/index.html` (open locally; per-track `.tif` masks are not in git)

## How to make the next checkpoint

The working tree at `/workspace/master-fire` is not a git repo. Leave `phase3/`, any `*_v1*` / `*-v1*` files, per-track `.tif` masks, and `/workspace/wildfire-showcase` out until they are ready to freeze in their own place.

1. Get an explicit OK from Hades (one change per commit; no commit/push without OK).
2. On the project machine:

```bash
cd /workspace/master-wildfire-repo
./sync.sh /workspace/master-fire
git status
# Confirm no phase3/, no files over 50 MB, no raw rasters, no secrets.
git add -A
git commit -m "checkpoint-N: <short description>"
git tag cpN-<slug>
git push origin main --tags
```

`./sync.sh` copies scripts, patches, env locks, manifests, inventories, logs, QA previews under 2 MB, official figures (including `layers4_*.png`), the v0 four-layer table and source, the viewer if it is under ~5 MB, and selected Vast-run logs/stats. It skips `phase3/`, `*_v1*` files, rasters, and the showcase site. It does **not** overwrite `README.md`, `.gitignore`, or the sync scripts, and it never writes back to `/workspace/master-fire`.
