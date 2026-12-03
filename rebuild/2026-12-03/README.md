# Checkpoint: self-learning smoke / cloud / veil model, 3 December 2026

Flight **26-681-00** (Sand Creek, MT) only. Flight 26-691-00 was never downloaded or touched.

**FIRE is an INTERIM physics hot-pixel mask, not the official v0 product** (Hades, 3 Dec 2026). The v0 rasters can't be used because their grid's georeference is lost. Swap it for v0 when the GeoTIFFs turn up.

## What this is
A per-pixel model that learns from **physics, not hand labels**:
1. **Teacher.** Physics tests label only pixels where independent tests agree. Edges and ambiguous pixels stay unlabelled, about 30–70 % per track.
   - TOP (cold top): BT 11.2 µm < 278 K and 1.93 µm reflectance > 0.02.
   - VEIL (thin cloud): BT11−BT12 > 1.8 K, 1.93 µm > 0.018, 280–290 K.
   - SMOKE, thick: 0.65/2.16 µm > 1.6 and blue/red < 1.25.
   - SMOKE, thin: blue excess over a per-track clear-land baseline (dark-target idea) > 0.045, with view-angle correction.
   - LAND: 0.65/2.16 µm < 1.35, blue/red > 1.3, blue excess < 0.02.
2. **Student.** Gradient boosting on 68 features per pixel: 50 bands as reflectance or brightness temperature, ratios, blue excess, and 5×5 / 15×15 texture.
3. **Physics gate.** The model may only call TOP or VEIL where the pixel is cold or shows a water signal.
4. **Hades's rule.** A TOP connected to fire becomes COLUMN SMOKE; a detached TOP becomes CLOUD.
5. **Interim FIRE** (`fire_mask`, modelled on MODIS): BT3.9 > 360 K, or BT11 > 320 K, or a contextual hot pixel (BT3.9 > 330 K, BT3.9 − BT11 > 25 K, BT11 > 285 K, more than 15 K above its 15×15 median). Fire overrides every other class.

Self-training (learning from its own guesses) was tested and rejected: it drifted thin smoke into land. This model is round 0.

## Decisions it encodes (Hades, 3 Dec 2026)
- The fire-connected column, turret tops included, is smoke.
- The track 09 outlines of the column, detached puffs and veil are accepted.
- Thin haze over land is smoke.
- Track 18's dark bluish area is thin smoke, accepted after the repeat-pass test (`figures/repeat_pass_test.png`).
- The 8 CLOUD clicks on the column are relabelled SMOKE in labels v2. The labels are not in git (see below).

## Results
Held-out tracks 05, 09, 13 and 18 were never trained on. Share of each track (%):

| track | fire (interim) | column smoke | detached cloud | veil | smoke | land |
|---|---|---|---|---|---|---|
| 05 | 0.6 | 2.7 | 5.6 | 3.1 | 43.7 | 44.3 |
| 09 | 0.8 | 2.8 | 2.2 | 4.8 | 44.4 | 45.1 |
| 13 | 0.7 | 1.3 | 2.8 | 5.0 | 56.4 | 33.8 |
| 18 | 0.6 | 0.0 | 0.4 | 0.2 | 76.1 | 22.7 |

All 19 tracks are in `results/flight_summary.json`. Low-confidence pixels are 0.3–1.4 % per track.

Key negative result: even with perfect naming, SIT-FUSE clusters cannot draw the cloud edges. The best possible IoU against the 11 µm cold mask is 0.36 for parent clusters and 0.55 for fine clusters (`results/sitfuse_cluster_oracle_t09.json`).

## Known gaps
- No WATER class: the rule found 1 pixel across 15 tracks.
- VEIL has few teacher pixels and is the weakest class.
- Hades's 52 clicks are on the old class4 grid, whose georeference is lost, so they cannot be scored. A lat/lon click tool (`code/make_labeler.py`) is parked.
- B31 (3.9 µm) is clipped at 299.92 K on 24 % of track 09, so it is not used for edges.

## Reproduce
Inputs are public, and their hashes are in `repo/manifests/`:
- L1B `asapdata.arc.nasa.gov/share/INSPYRE/MASTERL1BV01_20260811.tgz`, all 19 SHA-256 values verified.
- SIT-FUSE `nlahaye/SIT_FUSE@e961d28` and HF `njlahaye/FIREX_AQ_2019_Fire_Smoke@da6b863`, used only for the cluster test.

```
python -m venv venv && venv\Scripts\pip install -r requirements.lock.txt
venv\Scripts\python -I code\selflearn.py        # trains on 15 tracks (~2 min CPU), writes out/selflearn/
venv\Scripts\python -I code\predict_all.py      # maps all 19 tracks to out/final/
```
`SHA256SUMS` covers the local checkpoint, including the class maps, which are not in git.
