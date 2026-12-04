# MASTER Sand Creek rebuild from raw data — 2026-12-03

Flight 26-681-00 only. Nothing touches 26-691-00. FIRE stays frozen to official v0 (the `fire` class here is a diagnostic only). No commits or pushes.

## Provenance (all verified)
- L1B tracks 09, 13 and 18 were streamed from the public `asapdata.arc.nasa.gov/share/INSPYRE/MASTERL1BV01_20260811.tgz`. All 3 SHA-256 values match `repo/manifests/sandcreek_26-681-00_granule_inventory.json`.
- SIT-FUSE code is `nlahaye/SIT_FUSE@e961d28`. The weights are HF `njlahaye/FIREX_AQ_2019_Fire_Smoke@da6b863`, and all 5 file hashes match `repo/manifests/model_assets.json`.
- The pickled assets were loaded with a restricted unpickler (`code/safe_load.py`), so no code from the downloads runs.
- The encoder chain was re-implemented from the source (`code/encode_track.py`) and runs on CPU in about 60–70 s per track. Track 09 uses 240 fine clusters; the handoff figure reports 238.

## Finding 1: SIT-FUSE clusters cannot draw the cloud edges, even with perfect naming
Each cluster was named by majority against the 11.2 µm cold mask (Otsu 278 K) on track 09, rows 1500–3635. This is an upper bound on any naming scheme.

| level | clusters | best IoU | edge pixels within 1 px |
|---|---|---|---|
| parent | 25 | 0.36 | 9 % |
| fine (parent·100+child) | 205 | 0.55 | 23 % |

The fine level helps but is not enough. The thin bottom-left veil is missed completely. Plan "name the subclusters with Hades polygons" therefore **cannot reach fine edges on its own**.

## Finding 2: the instrument separates the targets directly
Track 09 box medians:

| target | BT11 K | refl 1.93 µm | BTD 11−12 K |
|---|---|---|---|
| column top | 252 | 0.107 | 0.3 |
| detached puff | 264 | 0.060 | 2.0 |
| puff near line 2350 | 277 | 0.039 | 3.0 |
| veil, bottom-left | 285 | 0.021 | 1.8 |
| thick smoke | 298 | 0.011 | 0.8 |
| clear land | 292–299 | 0.004–0.011 | ~1 |

Smoke is warm at 11 µm and dark at 1.93 µm, the same as land. Every cloud type is cold, bright at 1.93 µm, or both.

## Finding 3: B31 (3.9 µm) is clipped
24 % of the track 09 pixels sit at exactly 299.92 K. Do not use B31 for edges.

## Prototype: physics-first mask (`code/physics_mask.py`), with no model or labels
- opaque = BT11 < 280 K
- column = an opaque component within 15 px of fire, which becomes **smoke** (Hades's rule)
- detached opaque → **cloud**
- veil = BTD11−12 > 1.5 K, refl 1.93 > 0.016 and BT11 < 292 K, outside the opaque area

Results with fixed thresholds:
- **Track 09**: the column follows the turrets; the right-hand puffs are separate clouds with sharp edges; the bottom-left veil is caught.
- **Track 13**: works with the same thresholds.
- **Track 18** (SZA 71°): almost nothing is flagged as cloud. The bright tops are warm (292–296 K) and dark at 1.93 µm, which reads physically as sunlit smoke. **Needs Hades.**

Open questions for review:
- Small cold patch on track 09 at lines 1850–1950, px 50–120 (looks like land).
- Cyan at the left swath edge on track 18.
- The veil rims around the puffs.

## Recommended path to 14 Dec
1. Physics mask as the label generator: column/cloud/veil edges come from BT11, 1.93 µm and BTD.
2. Hades reviews the outlines on 09, 13 and 18 (accept or reject per object). That is faster than drawing polygons.
3. Optionally, train a per-pixel classifier (all 50 bands plus physics features) on the accepted masks so the method extends to other tracks. Edges stay full-resolution, and it runs on CPU.
4. Use SIT-FUSE for land, burn scar and water if wanted. Do not use it for the cloud/smoke edge.
5. A GPU U-Net is not needed for the edges.

## Run
```
venv\Scripts\python -I code\encode_track.py l1b\<granule>.hdf out\tNN
venv\Scripts\python -I code\physics_mask.py out\tNN
venv\Scripts\python -I code\fig_physmask.py out\tNN [row0 row1]
venv\Scripts\python -I code\cluster_oracle.py out\tNN row0 row1
```
Figures are in `out/`: `*_overview.png`, `*_physmask_*.png` and `t09_zoom_1700_2950.png`.

## Decisions by Hades (user), 2026-12-03
- Track 18: the bright warm tops are **smoke**, so the mask is right. Keep the thresholds.
- Track 09 physics outlines (column, puffs, veil) are **accepted** as the target level of detail, and are approved as training labels.
- The 8 "cloud" clicks on the column are to be **relabelled as smoke** in a dated v2 label file; the original is kept.
- Thermal (11 µm) work: **continue**.

## Notes from re-reading the handoff, after the decisions
- The clicks file `hades_labels_1126pm.json` is not in git and not on this machine. `code/make_labels_v2.py` is ready and keeps v1 unchanged.
- Click coordinates come from the old class4 raster grid (e.g. `c=4452`), not this rebuild's swath grid (3635 × 716). Scoring needs that grid's georeference, or the clicks as lat/lon, so they can be mapped back.
- Sorenson et al. 2024 (cited in the handoff): dense smoke can cool 11 µm by 20–25 K. The column is protected by connectivity. A *detached* cold body is called cloud only by BT11 < 280 K, but the track 09 puffs also show the water signature (bright at 1.93 µm, BTD 2–3 K), so they look safe. A detached dense-smoke blob is still a possible false cloud; check for it.
- The handoff's UNSURE class for the bottom-left veil corresponds to the `veil` class here.

## Labels v2 (built 2026-12-03)
- v1 copied from Hades's export (`Downloads/sandcreek_26-681-00_labels.json`, byte-identical) to `labels/hades_labels_1126pm.json`.
- `labels/hades_labels_v2_2026-12-03.json`: the 8 CLOUD clicks (t09-0001 to 0008) are now SMOKE. Counts: SMOKE 30, LAND 17, BURN_SCAR 5.
- **Not scored yet.** The click row/col are on the old class4 grid, and its georeference is unknown. I tried two reconstructions: (a) the Fire-D EPSG:4326 grid with its origin at the full-swath NW corner, and (b) the same grid with a fitted line crop. Neither is trustworthy: at best 17/25 column/LAND clicks land on matching physics. Mapping needs the georeference of the track 09 class4.tif (`gdalinfo` output is enough).
- (c) Free affine fit (row/col scale and offset) on the 8 column + 17 LAND clicks: **not unique**. At least 8 very different parameter sets score 25/25 (column offset from 50 to 800 px). The held-out SMOKE (0.86) and BURN (0.60) checks are only moderate. Rejected. The clicks are too few and too coarsely tested to pin down 4 unknowns. The georeference is still required.

## Self-learning model (2026-12-03), `code/selflearn.py`. No hand labels used.
- All 19 tracks of 26-681-00 downloaded from ASAP; every SHA-256 matches the manifest.
- The teacher is physics auto-labels. A pixel is labelled only where the independent tests agree; edges, ambiguous pixels and fire-adjacent pixels stay unlabelled (~65–80%).
  - TOP: BT11 < 278 K and 1.93 µm > 0.02.
  - VEIL: BTD > 1.8, 1.93 µm > 0.018, 280 < BT11 < 290 K.
  - SMOKE: 0.65/2.16 ratio > 1.6, blue/red < 1.25, 0.65 µm > 0.18, warm.
  - LAND: 0.65/2.16 ratio < 1.35, blue/red > 1.3, 0.65 µm < 0.2.
  - WATER rule found 1 pixel across 15 tracks, so it was dropped (gap).
- The student is gradient boosting on 66 per-pixel features: 50 bands as reflectance/BT, ratios, and 5×5/15×15 texture. Trained on 15 tracks; 05, 09, 13 and 18 held out. CPU, ~2 min.
- A physics gate means the model may only call TOP or VEIL where the pixel is cold or shows a water signal.
- Hades's rule on top: TOP connected to fire becomes column smoke, detached TOP becomes cloud.
- **Self-training was tested and rejected.**
  - Ungated, veil grew to ~20% of the track (confirmation bias).
  - Gated, each round turned thin smoke into land (track 09: smoke 25 → 20%, land 65 → 70%; 10% of pixels changed). See `out/selflearn/t09_round0_vs_round2.png`.
  - The shipped model is round 0, the physics teacher only.
- Held-out shares (%):
  - 09: column 2.8, cloud 1.9, veil 5.1, smoke 25.4, land 64.9
  - 05: column 2.7, cloud 5.6, veil 3.2, smoke 26.2, land 62.4
  - 13: column 1.3, cloud 2.7, veil 5.0, smoke 34.7, land 56.3
  - 18: column 0, cloud 0.4, veil 0.2, smoke 42.8, land 56.6
- What works on held-out tracks: the column outline, the detached puffs (including ones the teacher only half-labelled), and the bottom-left veil on track 09.
- **Remaining weakness: thin smoke over land is called LAND** (track 05 left half, track 09 left edge). The smoke teacher needs 0.65 µm > 0.18, so faint smoke is never taught. Where thin smoke ends is a definition call for Hades.

## Thin smoke = SMOKE (Hades, 2026-12-03)
- New teacher test, the dark-target idea: smoke is ~transparent at 2.16 µm, so blue excess = r046 − (A·r216 + B), with the line fit per track on the lower quartile of clear-land candidates. Haze on track 05's left half: +0.06. Clear land: −0.01 to +0.03. Thick smoke: +0.18.
  - Thin SMOKE: excess > 0.045, warm, no 1.93 µm water signal.
  - LAND now also requires excess < 0.02. Before this, the land teacher contained haze (land-pixel p90 excess 0.038).
  - The excess value and its 15×15 mean are now model inputs.
- **View-angle artefact found and corrected.** Clear-ground excess curves across the swath (edges +0.03, nadir −0.02 on track 18), a swing as large as the threshold. Removed by a per-column baseline. Afterwards: ±0.01 on 05/09, ±0.02 on 18 except the far-left 80 px (+0.046).
- Held-out smoke share before → after:
  - 05: 26 → 44 %
  - 09: 25 → 45 %
  - 13: 35 → 57 %
  - 18: 43 → 76 %
  - Column, cloud and veil are unchanged.
- **Open for Hades:** 76 % smoke on track 18. The handoff recorded ~75 % on 18 (v3) as an over-call against v0's 24 %. That judgement came before the "track 18 bright tops are smoke" and "thin haze is smoke" calls.
- **Decided (Hades, 2026-12-03, after the repeat-pass test):** the dark bluish area on track 18 is **thin smoke**. The 76 % smoke share on track 18 is accepted and supersedes the handoff's "v3 ~75 % on 18 = over-call".

## Repeat-pass test for the track 18 dark bluish area (2026-12-03)
Median blue excess over the same ground on all 19 passes (warm, no water signal). The control is clear terrain to the south-west.
- Target: +0.09 at 20:37Z, rising to +0.16/+0.17 around 21:37–23:36Z (the pyroCb passes 05, 09, 12, 13), then falling to +0.07 at 00:46Z (track 18).
- Control: −0.004 to +0.015 throughout, so the baseline is stable.
- Reading: the excess **rises and falls with the fire's activity** and the area lies downwind (east) of the fire. That points to smoke. A bright surface would give a roughly constant excess.
- Caveat: the area is never clear on any pass, so its true clear-land baseline can't be measured directly. Evidence leans smoke; it is not proof. Plot: `out/final/repeat_pass_test.png`.

## Whole-flight run (`code/predict_all.py`)
All 19 tracks: class maps on the raw swath grid with lat/lon in `out/final/tNN_classes.npz`, plus `out/final/summary.json` and `out/final/flight_contact_sheet.png`. Low-confidence pixels (< 0.6) are 0.3–1.4 % per track. FIRE is not produced; it stays the official v0 product.

## Fire layer decision (Hades, 2026-12-03)
The official v0 fire rasters cannot be used because their grid's georeference is lost. **Use a physics hot-pixel mask as an interim FIRE layer.** It is labelled "interim, not official v0" in every output. This relaxes the "FIRE frozen to v0" rule until the v0 GeoTIFFs with georeference turn up.
- Implemented in `selflearn.fire_mask`, modelled on MODIS:
  - absolute: BT3.9 > 360 K or BT11 > 320 K;
  - contextual: BT3.9 > 330 K, BT3.9 − BT11 > 25 K, BT11 > 285 K, and more than 15 K above the 15×15 median.
- B31 is usable at the hot end (1 pixel at its maximum on track 09). B32 saturates near 484 K, so it is not used.
- Sunlit cold cloud tops reach ~336 K at 3.9 µm; the BT11 > 285 K test excludes them. Overlap with cold tops: 05 → 1 px, 13 → 66, 18 → 0. On 09, 714 px at the column base are the fire front seen through the thin column edge.
- Fire overrides every class in `out/final` (code 1). Held-out shares: 05 0.64 %, 09 0.79 %, 13 0.68 %, 18 0.63 %.
- Column connectivity still uses the original BT11 > 320 K hot seed, so the accepted column outlines are unchanged.

## "Finish it all" batch (Hades, 2026-12-03, evening)
- **WATER is back.** The handoff v3 water rule was ported as `selflearn.water_mask`. Its tests: NDWI >= 0; 0.87 um <= 0.09; 2.2 um <= 0.035; 1.6 um <= 0.07; at least 14 K cooler than the local land; area >= 30 px. It finds one lake at 45.54 N, 113.62 W, about 100 px on each of tracks 02-08. The same body on every pass suggests a real lake and not noise.
  - Without a constraint, the model put water on tracks 13 and 18 (0.1-0.5 %), probably in shadow or burn scar. WATER is now allowed only within 3 px of a physics-confirmed body (`predict(..., b)`).
  - The track 09 pass of the lake (69 physics px) was not kept by the model. This is a known gap.
- **VEIL teacher.**
  - Widening the thresholds (BTD 1.5, 1.93 um 0.016, 279-291 K) was tried and **reverted**. It sprayed veil speckle through the southern smoke, and track 09 low-confidence pixels rose from 1.4 to 4.2 %.
  - What was kept:
    - Erosion of 1 px (not 2) for VEIL and WATER, so the teacher keeps more of them.
    - `despeckle`: veil blobs under 25 px take their second-best class.
  - Held-out veil is now 2.8 / 4.0 / 3.9 / 0.1 % on tracks 05 / 09 / 13 / 18.
- **GeoTIFFs.** `code/write_geotiff.py` writes `out/geotiff/tNN_classes.tif` (uint8, colour table) and `tNN_conf.tif` for all 19 tracks.
  - Grid: EPSG:4326, about 33 m cells, nearest neighbour.
  - Cells more than 1.5 swath pixels from data are nodata.
  - `index.json` holds bounds and per-class pixel counts.
- **Click tool, so the model can finally be scored.** Run `code/make_click_tool.py`, then open `out/clicktool/index.html`.
  - It has three views (true colour, SWIR false colour, 11 um thermal) and 9 classes.
  - It is **blind**: the model output is never shown.
  - Clicks are stored in raw swath (line, px), which is the model's own grid, so there is no georeference problem.
  - `code/score_clicks.py <export.json>` adds lat/lon and reports exact and within-1px agreement, per-class scores and a confusion table.
  - **No score exists yet. It needs Hades's clicks.**

## First click score (Hades, labels/hades_swath_clicks_2026-12-04.json; 55 clicks, all on track 01, which was a TRAINING track)
- SMOKE: 14/16 exact (88 %), 94 % within 1 px. THIN_SMOKE: 23/39 exact (59 %), 72 % within 1 px. The 16 misses all go to LAND, most at confidence 1.0.
- The cause is that the misses look like clear land to the physics:

  | clicks | blue excess | 0.65 / 2.16 µm ratio |
  |---|---|---|
  | thin-smoke misses | 0.011 | 0.84 |
  | thin-smoke hits | 0.063 | 1.40 |
  | clear land on track 01 (10th–90th percentile) | -0.009 to 0.014 | |

  The teacher labelled 4 of the missed pixels LAND. Either this smoke is below the blue-excess detection limit, or those clicks sit on clear ground. This needs Hades's call before any change.
- Not yet a fair score: one in-sample track and two classes. Held-out tracks 05/09/13/18 and the other classes are still needed.
- **Hades (2026-12-04): the missed clicks ARE smoke, thick and thin. The land is only what lies beneath.** So the 16 misses are model errors.
- The cause is not the view-angle correction, which accounts for only about 0.01.
  - Raw blue excess at the misses is 0.020, inside the clear-land range of -0.013 to 0.017.
  - The misses are brighter than teacher LAND in every band, 2.16 µm included (0.105 vs 0.066), with the same blue/SWIR ratio.
  - So it is faint smoke over brighter ground, and no single spectral test separates it from land.
  - The strongest separator is spatial: the 15×15 mean of 0.65 µm reflectance (0.098 vs 0.059). The misses sit in bright neighbourhoods next to the plumes.
- Conclusion: the physics teacher cannot label this haze. A fix needs either Hades's clicks as extra teacher labels or a new spatial (context) rule.
- **Hades (2026-12-04): the 12 thermal-view clicks t01-0056..0067 are COLUMN_SMOKE.** They were tagged THIN_SMOKE because the wrong key was selected. Corrected in `labels/hades_swath_clicks_2026-12-04_v2.json`; the original file is kept unchanged.
- **Column rule changed (Hades approved, 2026-12-04).** A cold top counts as column smoke if any part of it is within **200 px (about 6.6 km)** of a hot pixel, measured as straight-line distance. Before it was 15 px. `selflearn.COLUMN_RADIUS_PX`.
  - Rejected alternative: linking tops to the fire through the bright plume. It turned track 09's accepted detached puffs into column (cloud 2.6 % -> 0.7 %).
  - The 200 px figure is bounded by two numbers: the track 01 column top at 188 px and the nearest accepted track 09 puff at 236 px. **The margin is thin.**
  - Track 04 has cold blobs at lines 1300-1800, well downwind inside the plume, that are now column. They are unverified. See `out/final/column_radius_test.png`.
  - Track 09 is unchanged.
- **Score after these changes** (67 clicks, v2 labels, all on track 01, which is in-sample): 71.6 % exact, 82.1 % within 1 px.

  | class | exact |
  |---|---|
  | SMOKE | 88 % |
  | COLUMN_SMOKE | 92 % (11/12; 1 called veil) |
  | THIN_SMOKE | 59 % (16 called land, still unfixed: the haze A/B decision is open) |

## Option A: Hades's clicks used as training labels (Hades, 2026-12-04)
- Clicks enter training as weighted samples: a 3x3 patch around each click, **W_CLICK = 100**, mapped THIN_SMOKE/SMOKE -> SMOKE and COLUMN_SMOKE -> TOP (the column rule then makes it column).
- **Clicks alone did not generalise.** In a line split (train on clicks above line 950, test on the 40 clicks below it), thin smoke went 9/15 before -> 10/15 (W 20) -> 9/15 (W 100) -> 10/15 (W 500).
  - Cause: the physics teacher labels thousands of look-alike pixels near plumes as LAND, which contradicts the clicks.
- **Fix 1: LAND_PLUME_GAP = 30.** The teacher no longer labels LAND within 30 px of physics smoke or top.
  - Gap + clicks (W 100): **12/15** thin smoke on the unseen clicks.
  - Gap alone: 10/15.
  - SMOKE 12/13 and COLUMN 11/12 were unchanged.
- **Fix 2: plume guard (PLUME_REACH_PX = 100).**
  - Problem: trained on all clicks, the model turned 12.3 % of track 01 to smoke, including the bright clear valley in the north (lines 0-500). It had learned "bright ground = haze".
  - Rule: SMOKE more than 100 px from physics plume (holes filled) **and** with no smoke signal of its own (blue excess < 0.045 and 0.65/2.16 um < 1.6) takes its second-best class.
  - All thin-smoke clicks are within 97 px of the plume.
  - A first version without the signal test turned a smoke patch inside the track 13 plume into land. The patch was unlabelled because its 1.93 um value is 0.020. That version was fixed.
- **Result** (`out/final/clicks_change_map.png`, compared with the pre-click maps):

  | track | land -> smoke | smoke -> land | note |
  |---|---|---|---|
  | 01 | 5.9 % | 0 % | |
  | 09 | 1.4 % | 0 % | held out |
  | 13 | 2.3 % | 0 % | held out; plume edges plus some speckle on bright ground at the top left, unverified |
  | 18 | 2.3 % | 0 % | held out |

- **The 98.5 % click agreement now means nothing:** all 67 clicks are training data. A real score needs clicks on tracks 05/09/13/18. The honest number so far is the line-split check: 12/15 thin, 12/13 smoke, 11/12 column, on unseen clicks of an in-sample track.
- Pre-click maps are kept in `out/final_pre_clicks/` and `out/selflearn_pre_clicks/`.

## Picture archive and project record (Hades, 2026-12-04: "do not lose a single one"; "track everything so we have something to talk about")
- `pictures/` is an append-only, content-addressed archive with 327 distinct pictures. `pictures/MANIFEST.csv` records every source (disk path or `git:<commit>:<path>`) and every version.
- 26 images viewed during the working session, some of them versions later overwritten, were recovered from the session transcript into `pictures/recovered_from_session/`.
- Every drawing script now imports `code/keep_pictures.py`, which archives existing pictures before anything is overwritten.
- `code/build_record.py` writes `RECORD.md` and `pictures/RECORD.html`: a dated timeline of every step, number and decision, with 27 pictures.

## Interim fire mask: false fire on hot ground (found 2026-12-04; Hades approved the fix the same day; applied)
- Track 01's fire share (1.99 %) is mostly the `BT11 > 320 K` test alone: 1.39 % of the track. Track 02: 0.74 %.
- Those pixels have BT3.9 - BT11 of only about 4.6 K; real fire on track 09 runs about 32 K. They are sun-heated ground or burn scar, not fire.
- Proposed fix: the BT11 > 320 K test also needs BT3.9 - BT11 > 10 K.
  - Fire share: track 01 1.99 -> 0.61 %, track 02 1.22 -> 0.48 %, track 09 unchanged (0.79 %).
  - Figure: `out/final/fire_mask_fix_test.png`.
- The column rule's `hot` mask (BT11 > 320 K) is separate and would not change.
- **Applied (Hades, 2026-12-04).** `fire_mask`: BT11 > 320 K now also needs BT3.9 - BT11 > 10 K. All 19 tracks were remapped.
  - Fire is now 0.48-0.80 % on every track (before: 0.5-2.0 %).
  - Track 01: 1.99 -> 0.61 %. Track 02: 1.22 -> 0.48 %. Track 03: 1.05 -> 0.58 %.
  - Held-out tracks 09, 13 and 18 are unchanged; track 05 went 0.64 -> 0.62 %.
