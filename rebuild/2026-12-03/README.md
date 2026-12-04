# Checkpoint: self-learning smoke / cloud / veil model, 3 December 2026

Flight **26-681-00** (Sand Creek, MT) only. Flight 26-691-00 was never downloaded or touched.

**FIRE is an INTERIM physics hot-pixel mask, not the official v0 product** (Hades, 3 Dec 2026). The v0 rasters can't be used because their grid's georeference is lost. Swap it for v0 when the GeoTIFFs turn up.

## What this is
A per-pixel model that learns mainly from **physics**, plus Hades's clicks for faint haze that physics cannot label (option A, 4 Dec 2026):
1. **Teacher.** Physics tests label only pixels where independent tests agree. Edges and ambiguous pixels stay unlabelled, about 30–70 % per track.
   - TOP (cold top): BT 11.2 µm < 278 K and 1.93 µm reflectance > 0.02.
   - VEIL (thin cloud): BT11−BT12 > 1.8 K, 1.93 µm > 0.018, 280–290 K.
   - SMOKE, thick: 0.65/2.16 µm > 1.6 and blue/red < 1.25.
   - SMOKE, thin: blue excess over a per-track clear-land baseline (dark-target idea) > 0.045, with view-angle correction.
   - LAND: 0.65/2.16 µm < 1.35, blue/red > 1.3, blue excess < 0.02.
   - WATER: the handoff v3 lake rule (dark NIR/SWIR, NDWI ≥ 0, ≥ 14 K cooler than local land, ≥ 30 px). It finds one lake, at 45.54 N 113.62 W.
   - Near plumes: no physics LAND within 30 px of physics smoke or top. There, the model and Hades's clicks decide.
   - Hades's clicks: a 3×3 patch around each click, at weight 100 per pixel. They are local only, never in git.
2. **Student.** Gradient boosting on 68 features per pixel: 50 bands as reflectance or brightness temperature, ratios, blue excess, and 5×5 / 15×15 texture.
3. **Physics gate.** The model may only call TOP or VEIL where the pixel is cold or shows a water signal. WATER is allowed only within 3 px of a physics-confirmed water body. Veil specks under 25 px are removed. Smoke more than 100 px from any physics plume, and with no smoke signal of its own, falls back to its second-best class (the plume guard).
4. **Hades's rule.** A cold top with any part within 200 px (about 6.6 km) of a hot pixel becomes COLUMN SMOKE. Other cold tops become DETACHED CLOUD. The radius was 15 px until 4 Dec 2026.
5. **Interim FIRE** (`fire_mask`, modelled on MODIS): BT3.9 > 360 K, or BT11 > 320 K with BT3.9 − BT11 > 10 K (added 4 Dec 2026: hot ground without a 3.9 µm excess is not fire), or a contextual hot pixel (BT3.9 > 330 K, BT3.9 − BT11 > 25 K, BT11 > 285 K, more than 15 K above its 15×15 median). Fire overrides every other class.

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
| 05 | 0.6 | 2.9 | 5.7 | 2.4 | 46.1 | 42.4 |
| 09 | 0.8 | 2.8 | 3.0 | 3.5 | 46.3 | 43.6 |
| 13 | 0.7 | 1.5 | 3.0 | 3.9 | 60.0 | 30.9 |
| 18 | 0.6 | 0.1 | 0.3 | 0.1 | 79.5 | 19.3 |

Water is about 100 px per track on tracks 02–08 (under 0.01 %).

All 19 tracks are in `results/flight_summary.json`. Low-confidence pixels are 0.5–3.1 % per track.

Key negative result: even with perfect naming, SIT-FUSE clusters cannot draw the cloud edges. The best possible IoU against the 11 µm cold mask is 0.36 for parent clusters and 0.55 for fine clusters (`results/sitfuse_cluster_oracle_t09.json`).

## Outputs
- `out/final/tNN_classes.npz`: raw swath grid.
- `out/geotiff/tNN_classes.tif` and `tNN_conf.tif`: EPSG:4326, about 33 m, nearest neighbour, made by `code/write_geotiff.py`.
- `out/clicktool/index.html`: a blind click labeller on the swath grid (`code/make_click_tool.py`). Score with `code/score_clicks.py <export.json>`.

## Check against Hades's clicks (4 Dec 2026)
67 clicks, all on track 01, an in-sample track. They are now **training data**, so agreeing with them (98.5 %) proves nothing.

The honest check is a line split: train on the clicks above line 950, test on the 40 below.

| class | before clicks | after |
|---|---|---|
| THIN_SMOKE | 9/15 | 12/15 |
| SMOKE | 11/13 | 12/13 |
| COLUMN_SMOKE | 11/12 | 11/12 |

A real score needs clicks on held-out tracks 05/09/13/18.

## Known gaps
- Faint haze: improved by the clicks (option A), but checked only within track 01. Track 13 picked up some new smoke speckle on bright ground at its top left, which is unverified.
- **The column radius margin is thin.** The track 01 column top is 188 px from the fire; the nearest accepted detached puff on track 09 is 236 px. Track 04's downwind blobs that became column are unverified.
- No held-out click score yet. It needs clicks on tracks 05, 09, 13 and 18, and on the LAND, CLOUD and VEIL classes.
- The lake on track 09 is missed. VEIL is the weakest class.
- The interim FIRE mask flags large warm areas on track 01 (2 %), probably hot burn scar. Not yet checked.
- B31 (3.9 µm) is clipped at 299.92 K on 24 % of track 09.

## Reproduce
Inputs are public, and their hashes are in `repo/manifests/`:
- L1B `asapdata.arc.nasa.gov/share/INSPYRE/MASTERL1BV01_20260811.tgz`, all 19 SHA-256 values verified.
- SIT-FUSE `nlahaye/SIT_FUSE@e961d28` and HF `njlahaye/FIREX_AQ_2019_Fire_Smoke@da6b863`, used only for the cluster test.

```
python -m venv venv && venv\Scripts\pip install -r requirements.lock.txt
venv\Scripts\python -I code\selflearn.py        # trains on 15 tracks (~2 min CPU), writes out/selflearn/
venv\Scripts\python -I code\predict_all.py      # maps all 19 tracks to out/final/
venv\Scripts\python -I code\write_geotiff.py     # out/geotiff/
venv\Scripts\python -I code\make_click_tool.py   # out/clicktool/index.html (serve the folder, e.g. python -m http.server)
venv\Scripts\python -I code\score_clicks.py labels\<clicks>.json
```
`SHA256SUMS` covers the local checkpoint, including the class maps, which are not in git.
