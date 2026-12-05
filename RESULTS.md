> **Historical (2 Dec 2026).** Technical log of the early SIT-FUSE checkpoints. The current model is in [`rebuild/2026-12-03/`](rebuild/2026-12-03/README.md).

# MASTER fire/smoke prototype — Phase 1 + Phase 2.1 (CPU), run 2026-12-02 PST

Workspace: `/workspace/master-fire/`. Env: `env/pixi.toml` + `env/pixi.lock` (sha256 in `logs/sha256_env.txt`); the
installed env lives in `env/.pixi/` (dot cache, 4.7 GB, rebuild with `cd env && ~/.pixi/bin/pixi install --frozen`).
Sept 8 (26-691-00) was not downloaded or opened.

## Measured (each line -> evidence)
1. **Sand Creek inventory.** `MASTERL1BV01_20260811.tgz` (3,821,902,302 B, sha256 ceb0b990…15f0) streamed once; all 19
   track granules for 26-681-00 listed with size/sha256/start-end. Track 11 = `MASTERL1B_2668100_11_20260811_2310_2320_V01.hdf`,
   383,125,732 B, sha256 0689587129cd…ad9f, 23:10:02-23:20:06 UTC (flight index overpass 23:13-23:15). ->
   `manifests/sandcreek_26-681-00_granule_inventory.json`, `logs/stream_20260811.log`, `inventory/*.html`.
2. **Granule metadata.** Level-1b software 11.4.5 UR, calibration INSPYRE_091526_091626 "Version 1.0", granule_version 1,
   data_quality Good, comment "Smoke; Scattered cumulus", 3781 lines x 716 px x 50 bands, int16 x per-band scale,
   W m-2 sr-1 um-1, fill -999 (0 fill pixels), geolocation MasterGeo 3.0-D / Applanix POSAV 510, 0 invalid lat/lon. ->
   `logs/inspect_inspyre_hdf.log`, ingest manifest.
3. **Deterministic ingest.** `scripts/ingest.sh` (pinned env, `--frozen`, single-thread) -> radiance.tif, geoloc.tif, utm.tif
   (EPSG:32612, 3889x1200, ~33.8 m). Two independent runs byte-identical for all three files. 34-44 s, peak RSS 1.7 GB. ->
   `logs/ingest_determinism_sha256.txt`, `logs/ingest_determinism_a.log`, `logs/ingest_sandcreek_t11.log`,
   `ingest/sandcreek_2668100_11/*.manifest.json`. (First multithreaded warp was NOT reproducible; fixed.)
4. **QA preview.** False color B21/B12/B1 (2.16/1.60/0.46 um), BT 3.90 um and 11.26 um, BT difference, NoData/sat overlay.
   Fire front visible; BT3.9 max 808 K, 10,201 px > 400 K; 0 NoData px; 608 repeated-max px (mostly SWIR B24/B25).
   Pyrocumulus/cloud is cold in LWIR and bright in MWIR (large MWIR-LWIR difference) = daytime reflected-solar failure case.
   -> `qa/sandcreek_2668100_11/*.qa.png`, `*.qa_utm.png`, `*.qa.json`.
5. **Fire-D v5 reference case.** Smallest MASTER scene `MASTERL1B_1981725_02_20190817_0025_0026_V01` (FIREX-AQ, 2019-08-17
   00:25-00:26 UTC): 68 MB GeoTIFF, EPSG:4326, 634x538, 50 float32 bands, NoData -9999, 53.8 % valid. Archive streamed once
   (2.39 GB), only this member kept; archive md5 1b088c5d… = Zenodo md5; labels tgz md5 OK. Masks uint8 0/1, same grid,
   smoke 25,128 px / fire 4,486 px. -> `inventory/fired_MASTER_Radiances.inventory.json`, `logs/md5_master_labels.txt`,
   `logs/gdalinfo_fired_1981725_02.txt`, `logs/inspect_fired_1981725_02.log`.
6. **Pinned code/model.** SIT_FUSE at e961d28fb0ca… (`upstream/SIT_FUSE`); HF `njlahaye/FIREX_AQ_2019_Fire_Smoke@da6b863`
   MASTER folder: 4 LFS files' sha256 = HF lfs.oid; yaml byte-identical to repo config. Encoder DBN 450->2000->1000 (50 bands x 3x3),
   StandardScaler (50 features, 10.29 M samples), deep-cluster head 800, 38 hierarchical child heads x 100. ->
   `manifests/model_assets.json`, `logs/sha256_hf_master.txt`, `logs/inspect_hf_assets.log`.
7. **Checkpoint/code incompatibility found.** Unpatched e961d28 fails strict load: `Unexpected key(s) … mlp_head.batch_norm0.running_mean…`
   (code uses LayerNorm since 04658c7, 2024-09-10; checkpoint trained with BatchNorm1d). Fixed with an opt-in patch
   (`SITFUSE_MP_NORM=batch`) in a separate worktree. -> `patches/sitfuse_e961d28_multiprototypes_batchnorm_compat.diff`,
   `upstream/SIT_FUSE_e961d28_bncompat/`.
8. **Historical inference on CPU — ran.** Upstream `sit_fuse.inference.generate_output` on Fire-D 1981725_02: 181,141 samples,
   85 heir clusters present, 25.4 s CPU (user 17.6 + sys 7.8, single thread), peak RSS 1.7 GB. Single-thread runs bit-identical; 6-thread run differs on
   14 px of cluster IDs. -> `runs/ref_1981725_02_det1/` (canonical), `logs/ref_1981725_02_det1.log`, `logs/ref_1981725_02_determinism.txt`.
9. **Upstream mapping applied (engineering check, NOT independent).** FIREX context mapping vs Fire-D masks on 1981725_02:
   fire P 0.996 / R 0.935 / IoU 0.932; smoke P 0.555 / R 0.910 / IoU 0.526 (18,361 extra smoke px). Mapping class lists overlap
   (background&smoke share 743 IDs). -> `runs/ref_1981725_02_det1/mapped/mapping_metrics.json`, `qa/overlays/ref_1981725_02_overlay.png`.
10. **Sand Creek crop (track 11, scan lines 1400-2100) through the frozen model — ran.** Warped to Fire-D grid (nearest), 884,069
    samples, 177 clusters, 1 m 42 s, peak RSS 3.6 GB. Upstream mapping does NOT transfer: smoke = 98.7 % of valid pixels; fire = 27,775 px,
    of which only 59 % have BT3.9 > 400 K (pyrocumulus cloud flagged as fire); 99.4 % of BT3.9 > 400 K pixels are inside predicted fire.
    -> `runs/sandcreek_t11_crop/`, `logs/sandcreek_t11_crop_inference.log`, `qa/overlays/sandcreek_t11_L1400-2100_overlay.png(.json)`.

## Assumptions (not verified)
- Model band order = Fire-D GeoTIFF band order = L1B `CalibratedData` channel order (release has no wavelength table).
- Fire-D GeoTIFFs were made from L1B by scale-factor calibration + regridding to EPSG:4326 ~0.00027 deg; their resampling method is
  unknown, so INSPYRE input used nearest neighbour on the same grid.
- The FIREX context mapping (master_geotiff_gen_precise_annotation_firex.yaml) belongs to this checkpoint: supported by ID encoding
  (parent*100+child, 38 heads, "79199clusters"), not proven.
- Patching BatchNorm1d back reproduces the network that produced the checkpoint (keys/shapes match exactly; outputs not yet compared
  with any upstream output).
- sklearn 1.2.2 -> 1.9.1 StandardScaler unpickle is numerically identical (warning only).
- INSPYRE V01 calibration is comparable to 2019 FIREX-AQ calibration (ASAP still says L1B processing underway).

## Open items
- No upstream cluster output/figure for 1981725_02 to compare -> "inference compatibility" established, **not paper reproduction**.
- Fire-D masks lack NoData; outside-swath is 0. Scoring used the radiance valid mask.
- Band 26 metadata reports the same wavelengths as band 32 (4.065 um) but very different radiances -> wavelength table suspect for B26.
- Registration residual (landmark check) not measured; Phase 1 alignment exit evidence for INSPYRE is incomplete.
- Raster/mask alignment check done only for Fire-D (identical grids); INSPYRE has no masks yet.
- Full Sand Creek track inference needs ~8 GB for the 450-feature matrix on the Fire-D grid; box only did a 700-line crop. Needs chunking or a bigger machine.
- Cloud-obscuration flags per class not produced yet.
- Development-only mapping (Phase 3) needs expert seeds; the upstream mapping is unusable on Sand Creek as-is.
- Thermal comparator (Phase 2.2) not started.

## Exact next step that needs a GPU / bigger box
Run the frozen reference (`runs/ref_*` config, `SITFUSE_MP_NORM=batch`) on all of Sand Creek track 11 and the other 18 tracks of 26-681-00
(chunked), saving raw heir cluster IDs + embeddings, so Phase 3 seed-to-cluster purity can be computed. CPU-feasible with chunking but slow; on
an NC4as_T4_v3 (16 GB VRAM, 28 GB RAM) it is a one-session job. Phase 4 U-Net training is the first step that truly needs the GPU.

## Vast.ai GPU run: 26-681-00 (Aug 11 2026), all 19 tracks (Dec 2 2026, PST)
Instance 63806712 (1x Quadro RTX 6000, Xeon E5-2699 v4 AVX2-only, $0.156/hr). Sept 8 26-691-00 never downloaded or touched; the scripts refuse `2669100`.
Everything is in `vast_run_26-681-00/`: 227 files, 864 MB. `sha256sum -c SHA256SUMS_copyback.txt` passes on all files, and each runlog's output hashes also match.
### Measured
- Archive downloaded from ASAP straight onto the instance; its sha256 matches the box inventory (ceb0b990…). See `logs/stream_20260811.log` and `inventory/`.
- Environment:
  - `env-gpu/pixi.toml` + `pixi.lock`: pytorch 2.13.0 cuda129 build, plus the same gdal 3.12.3, numpy 2.4.6 and sklearn 1.9.1 as the box.
  - `env-cpu`: the box lock, frozen.
  - Code: SIT-FUSE e961d28 plus the BN compat patch. Model: HF da6b863, hashes verified.
- Ingest + Fire-D-grid warp: 19/19 done (`logs/ingest_all.log`, `logs/ingest_*.log`, `logs/warp_*.log`). The instance's t11 L1400-2100 crop sha256 (0d71116a…) is identical to the box crop.
- Inference (`scripts/run_all.sh`, `scripts/run_track.py`, chunk 1000, 2-px halo, deterministic flags):
  - 19/19 tracks rc=0, from 05:08 to 05:53 UTC = 21:08 to 21:53 PST.
  - Sum of per-track time is 2253 s; per track 29–224 s. Peak RSS ≤ 24.8 GB; peak VRAM 550 MB.
  - 63,149,679 valid pixels in total. Per-track table: `runs/tracks/*/*.runlog.json`.
- Outputs per track: `heir_id.tif` (int32, -1 NoData), `heir_prob.tif`, `pca8.tif` (int16 = round(1000·z) on the basis `runs/pca_basis_track11.npz`), `cluster_stats.npz` (count/sum/sumsq of the 1000-d embedding per heir id).
  - PCA basis: 8 components fit on 120k track-11 samples, explaining 98.6% of variance (`runs/_pcafit_t11/*.runlog.json`).
- Chunking is exact: the single-chunk and 300-col-chunk runs give an identical sha256 (`runs/parity_fired_gpu*`). `run_track.py` matches upstream `generate_output` on the same device with 0 px differing (Fire-D ref scene).
- Parity:
  - Instance CPU (1 thread) vs instance GPU:
    - t11 crop: 3/884,069 px differ.
    - Fire-D ref: 0 px.
  - Box CPU (AVX512) vs instance (AVX2 CPU or GPU):
    - t11 crop: 1,999 heir / 967 parent px differ (0.23% / 0.11%).
    - Fire-D ref: 419 / 218 px.
    - Mapped classes: IoU ≥ 0.9985 (fire 4 px and 1 px disagree). See `parity_box/*_mapped.json`.
    - Cause: a CPU kernel / float rounding difference flipping near-tie argmaxes. Evidence: instance CPU == instance GPU while both differ from the box.
- Upstream FIREX mapping per track (`mapped_class_pixel_counts.json`): "smoke" is 98–100% of valid pixels on every track. The upstream smoke cluster list overlaps the others and is not a usable mask here, which confirms the need for Phase 3. "Fire" ranges from 12 px (t16) to 37.8k px (t10).
### Assumptions / open
- The determinism reference is now per-hardware. Bit-exact repeats require the same CPU ISA or the GPU. Use the GPU outputs as canonical.
- The `env-gpu` lock is a fresh solve (not frozen to the box lock); only the pytorch build differs on the key packages.
- Per-pixel 1000-d embeddings were not saved (~17 GB/track). Phase 3 seed-point embeddings can be recomputed on CPU from the firedgrid tif (deterministic, crop-exact).
### Figures (box CPU only, no GPU), in `vast_run_26-681-00/figures/`
- Backgrounds: I re-streamed the ASAP archive to the box. The archive and all 19 members match the instance inventory by sha256 (`manifests/box_restream_20260811.inventory.json`). Six bands per track were warped onto the exact heir_id grid (`figures/src/bg_bands.py` writes `bg_26-681-00/*.bg6.tif`).
- `figures/src/make_figures.py` computes every number shown in the figures; the values are saved to `figure_stats.json`.
### Four-layer map v0 (LAND / FIRE / SMOKE / CLOUD), PROVISIONAL. Hades decision, Dec 2, 2026, 10:05 PM PT
- `layers4/src/cluster_spectra.py`: pooled per-cluster mean reflectance proxy, πL/(E0·cos SZA), at 0.46/0.54/0.65/0.87/2.21 µm, over 519 clusters (`layers4/cluster_spectra.json`). SZA ranges from 32.9° (track 01) to 73.4° (track 19).
- `layers4/src/classify4.py`: one class per cluster, rules applied in this order:
  - FIRE = upstream fire list.
  - CLOUD = ρ.87 ≥ 0.45, ρ2.21 ≥ 0.25 and ρ.46 ≥ 0.35.
  - SMOKE = ρ.46 ≥ 0.20 and ρ.46/ρ2.21 ≥ 1.5.
  - Everything else is LAND (code 11 = burn scar from the upstream list).
  - I picked the thresholds by looking at the data; they are NOT expert-validated. The per-cluster table is in `layers4/cluster_to_class4_v0.json`.
- Outputs per track (`layers4/tracks/<stem>/`): `.class4.tif` (codes 10/11/20/30/40, 255 NoData) and four masks, `.LAND/.FIRE/.SMOKE/.CLOUD.tif` (1 in layer / 0 not / 255 NoData). Counts are in `layers4/class4_pixel_counts.json`.
- Viewer: `viewer/index.html` has a track selector, 4 toggles, a combined overlay and an opacity slider. I checked it renders in headless Chrome. Figures: `figures/layers4_track11.png` and `figures/layers4_overview.png`.
- Known limits:
  - Cluster-level only, so a cluster that mixes thin smoke and land gets one label. Example: cluster 39604 is the clear conifer forest in track 11 (LAND), but it also covers some smoky dark forest in low-sun track 18.
  - No atmospheric correction.
  - CLOUD catches pyrocumulus tops but only partly covers their edges.
  - Phase 3 expert spots replace all of this.
- sha256 manifest: `SHA256SUMS_layers4_viewer_figures.txt`.
