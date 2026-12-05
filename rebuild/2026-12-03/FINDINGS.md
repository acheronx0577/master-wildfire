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

## Stability test (2026-12-04, `code/stability_test.py`, `out/stability/stability.json`)
Hades asked whether the model is stable enough for large-scale / GPU training.
- **Seeds:** 3 retrains with different training samples. Held-out maps agree on 99.0-99.3 % of pixels with the shipped model. Class IoU 0.95-0.99 for smoke, land, veil and column smoke.
- **Least stable class: detached cloud on track 09.** IoU 0.88-0.91, and 0.80 when the land gap is 40 px. Its edges move the most.
- **Rule sensitivity:**
  - Column radius 150 / 250 px changes <= 0.16 % of pixels.
  - Plume guard reach 75 / 125 px changes <= 0.05 %.
  - Land gap 20 / 40 px: agreement 98.8-99.3 %.
- **Verdict:** stable, but not yet shown to be accurate. There is no held-out click score.
- **Not yet ready for GPU scaling.** Compute is not the bottleneck: the model trains in 2 min on CPU. A context (U-Net) model is the right later step, once the referee exists.

## Autonomous improvement loop (2026-12-04, `code/autoloop.py`)
Hades: "train by itself and improve, and you watch it".
- Each iteration changes one setting of the champion (model settings, click weight, land gap, plume reach, sample size, veil despeckle), retrains and scores it.
- **Referee (fixed, never trained on):**
  - track 01 clicks at line >= 950;
  - every click on held-out tracks 05/09/13/18. These join automatically as soon as a new export appears in labels/ or Downloads/, with the known t01-0056..0067 COLUMN_SMOKE correction applied.
- **Guardrails** against the champion:
  - track 09 column and cloud within ±0.5 points;
  - land and smoke within ±3 points;
  - no class halves;
  - low-confidence pixels <= 5 %;
  - teacher agreement >= 0.995.
- **Accept** only if the candidate is strictly better and passes the guardrails.
- **Not tuned:** Hades-fixed rules (column radius, fire mask, class definitions). Self-training on the model's own guesses is not used.
- **Safety:** never touches 26-691-00; never overwrites the shipped model; never commits or pushes. The champion becomes the shipped model only with Hades's OK.
- **Loop run 1 (2026-12-04) aborted while scoring its baseline:** a Windows file lock on deleting a .npz it still had open. Nothing changed.
- **Then redesigned (Hades: "I'm not an expert, my input may be unsure").** The 40-click referee was smoke-only (it rewards calling smoke) and too small (one click is 2.5 %). Grading now comes from instruments, not from Hades.

## CPL lidar as an independent referee (2026-12-04, `code/cpl_referee.py`)
- **Source:** the CPL 'Feature Type' quicklook (same ER-2 flight; processed data not public).
  - Decoded from the image: 4998 columns at about 3.5 s each. Top layer per column: smoke (11), other aerosol (5-10, 12, 13), water cloud (2), unknown cloud (3), ice cloud (4).
- **Time match checked:** at 6 axis checkpoints, CPL's printed lat/lon falls on MASTER's centre pixel (357-358 of 716), 0.06-0.46 km away.
- **Comparison:** each CPL column against the majority class of MASTER's nadir window (the lines it spans x 7 centre pixels). 3068 columns fall inside passes.
- **Current model (shipped maps):** 59.2 % agreement (62.9 % balanced over CPL classes).

  | CPL on top | columns | model agrees | model's main other answer |
  |---|---|---|---|
  | clear | 335 | 90 % | |
  | aerosol | 1734 | 72 % | clear 429 |
  | cloud | 999 | 27 % | smoke 708 |

- **Aerosol -> model clear (429):** a smoke layer at 4.5-5.6 km, mostly on tracks 01-07. This independently confirms the faint-haze miss: Hades's thin-smoke clicks were right.
- **Cloud -> model smoke (708):** water cloud at about 6-7 km and ice cloud at about 9 km over smoke. This is optically thin cloud, the VEIL target, mostly called smoke. VEIL is the weakest class.
- **Caveat:** the lidar sees layers too thin for any passive imager, so 100 % is not reachable. A layer-strength filter from the 1064 nm backscatter quicklook is a later refinement.
- **Rule to avoid grading with training data:** CPL may guide changes using even-numbered passes only; the score is reported on odd-numbered passes.

## Multi-pass clear-ground background (2026-12-04, `code/multipass.py`): negative for the haze
- **What was built:** a common grid of 66 m cells (1.31 M cells with a background, 94-99 % pixel coverage). Background = 2nd-lowest blue over usable passes (warm, not shadowed). Each pass's excess is calibrated per view-angle bin.
- **Track 01 check:**

  | pixels | multi-pass excess | single-pass excess |
  |---|---|---|
  | Hades's haze misses (16) | **0.002** | 0.011 |
  | haze hits | 0.019 | 0.068 |
  | far clear land (median) | 0.002 | |
  | far clear land (p90) | 0.006 | |

  - At any threshold it catches 1/16 misses.
  - It is clean on clear land (0 % flagged) and on the north valley.
- **Why it fails:** the haze is a persistent elevated layer. CPL shows smoke at 4.5-5.6 km through tracks 01-07, so it sits over those spots in nearly every pass and contaminates the background. Repeat passes within 4.5 h cannot remove smoke that never leaves.
- **What would work:** a truly smoke-free surface background from a clear day before the fire, at the same spot. Sentinel-2 L2A surface reflectance (public on AWS, no login) or NASA HLS / MODIS (Earthdata login). Needs Hades's OK, since it is not NOAA/NASA without a login.
- The multi-pass excess is kept (`out/multipass/`) as a clean clear-ground check, but it is not used in training.

## GOES-18 referee (2026-12-04, `code/goes_fetch.py`, `code/goes_referee.py`, `out/goes/goes_score.json`)
- **Data:** NOAA GOES-18 ABI L2 CONUS products on AWS (`noaa-goes18`, public, no login): ADP smoke flag, ACM cloud mask, FDC fire mask. The scan nearest each track's mid-time was used (all within 5 min). 57 files, 76 MB, in `data/goes18/` (not in git).
- **Method:** MASTER pixels mapped to the ABI fixed grid (GOES-R PUG projection). Per ABI pixel (about 3 x 3.5 km), the fraction of MASTER pixels in each class is compared with the GOES flags.
- **Results over 19 tracks:**

  | check | result |
  |---|---|
  | GOES smoke pixels where the model has >= 25 % smoke | **98.6 %** (714/724) |
  | model >= 90 % clear but GOES smoke | **0.2 %** (4/2204) |
  | model >= 50 % detached cloud confirmed cloudy by GOES | 82.8 % (135/163) |
  | model >= 50 % smoke: GOES smoke / GOES cloudy / neither | 698 / 1606 / 2813 |
  | GOES fire pixels with model fire inside | 54.6 % |
  | model fire within 1 ABI pixel of GOES fire | 54.5 % |
  | model clear but GOES cloudy | 6.4 % (mostly tracks 01-07) |

- **Reading:** GOES ADP is conservative (daytime, clear-sky smoke only) and ACM calls the thick plume "cloudy". So GOES cannot judge how much smoke there is, but it strongly confirms the smoke the model finds and finds almost no smoke the model calls clear. Fire agreement is limited by the 3 km pixels: GOES misses small or cool fires, and its detections are offset about 1 pixel. Model-clear / GOES-cloudy on tracks 01-07 is partly parallax (high cloud shifts about 10-15 km on the GOES grid at this viewing angle) and partly the thin high cloud the lidar also found.
- **Use:** guardrails in the instrument loop (GOES smoke found, clear-but-GOES-smoke, cloud confirmed). Not a training target.

## Instrument-refereed loop (2026-12-04, `code/instrument_loop.py`, `out/instloop/`)
- Replaces the click-refereed `code/autoloop.py`, which crashed at its baseline (Windows file lock on an open .npz) and depended on Hades grading.
- Each round changes one setting, retrains, predicts all 19 tracks and scores. The setting can be a model setting, the click weight (0 = no clicks) or a physics-teacher threshold (`selflearn.TEACH`; the defaults are the shipped rule).
- **Decision:** accept only if CPL balanced agreement on EVEN passes improves by > 0.5 points AND the guardrails pass:
  - GOES smoke found within 2 points;
  - clear-but-GOES-smoke within +0.5 points;
  - GOES cloud confirmation within 5 points;
  - CPL-even clear agreement within 3 points;
  - no class collapse;
  - low-confidence share <= 5 %;
  - teacher agreement >= 0.99.
- ODD passes are a hidden test: if an accepted change drops them more than 2 points below baseline, it is logged as possible overfitting.
- Clicks are reported as an opinion only. The first try is training without them.
- Fixed by Hades and not tuned: column radius, fire mask, class definitions.

## Sentinel-2 clear-day background (2026-12-04, `code/s2_fetch.py`, `code/s2_background.py`, `out/s2bg/`)
- **Approved by Hades:** "Yes, get Sentinel-2".
- **Source:** Element 84 Earth Search STAC, Sentinel-2 L2A COGs on AWS (public, no login). Only the flight box was read, by range requests. Stored in `data/sentinel2/` (566 MB, not in git).
- **Choosing smoke-free dates by aerosol (L2A AOT band, median over the box):**

  | date | AOT | note |
  |---|---|---|
  | 06-18 | 0.115 | |
  | 06-23 | 0.133 | |
  | 07-11 | **0.087** | cleanest, 0 % cloud |
  | 07-31 | 0.139 | |
  | 08-02 | 0.161 | p90 0.21: smoke arriving |
  | 08-05 | 0.136 | |
  | 08-10 | **0.349** | smoky, the day before the flight |

  - Composite: 07-11 first, gaps filled from 07-31 and 06-23 (SCL vegetation / bare / water only).
- **Registration check (a by-product):** MASTER NIR vs S2 NIR on teacher land correlates 0.75 (track 01) and 0.89 (track 09). The best shift is 1 S2 pixel (20 m). MASTER geolocation is good to about 20 m.
- **Haze test, track 01:** the 17 smoke/thin-smoke clicks the pre-click model called land. Each row is a different background for the fit; the far clear land is > 100 px from any plume.

  | background in the fit | weight on S2 blue | far-land p90 | misses above it |
  |---|---|---|---|
  | swath-column baseline only (no S2) | - | 0.0063 | 16/17 |
  | + MASTER r216 | - | 0.0042 | 16/17 |
  | + S2 blue | 0.167 | 0.0054 | 16/17 |
  | + S2 blue + MASTER r216 | 0.031 | 0.0041 | 16/17 |

- **Conclusion: Sentinel-2 adds nothing measurable.** Surface blue is dark and uniform, so blue at the aircraft is dominated by path radiance and haze, not by the ground. The haze misses sit about 0.03 above clear land (median 0.028-0.030) whatever background is used. The old teacher missed them because its thin-smoke cut is 0.045, not because of a bad background. The multi-pass background failed for a different reason: the haze contaminated it.
- **Action:** the instrument loop now tries thin-smoke cuts 0.03, 0.025 and 0.02 first. CPL decides, and the GOES clear-but-smoke and CPL-clear guardrails stop it from over-calling. The Sentinel-2 data stay on disk as a geolocation check.

## Thin cloud over smoke (2026-12-04, `code/cloud_study.py`, `out/cloudstudy/`)
- **Question:** the lidar puts cloud on top in about 1000 columns, and the model called about 70 % of them smoke. What does MASTER see there?
- **Method:** for all 3068 CPL columns, the MASTER nadir window means of all 50 bands plus physics combinations. Signals were ranked on EVEN passes only (cloud on top vs aerosol on top).
- **Cloud tops:** 6.3-9.5 km (median 7.8). Water cloud about 6-7 km, ice about 9 km.
- **Best signals:**
  - BT 5.26 µm (band 39), colder in cloud: AUC 0.84.
  - r1.876 µm (band 16), the water-vapour band where low surfaces are hidden: AUC 0.83. Cloud median 0.025, aerosol 0.014.
  - Inside the columns the model calls smoke, r1.876 is the best: AUC 0.79.
  - The old VEIL rule uses r1.93 and only allows BT11 of 280-290 K, with a gate at 292 K. Half of these clouds have BT11 above 290 K.
- **Absolute BT5.26 cut rejected:** the track's clear-sky BT5.26 drifts from 276.0 K (track 01) to 271.1 K (track 19) over the afternoon, so an absolute cut partly encodes time of day. A relative signal (BT5.26 minus the track's clear-sky value per swath-column bin, `selflearn.bt526_depression`) was used instead.
- **Rule (fit on even passes):** VEIL if r1.876 > 0.018 and the BT5.26 depression < -0.17 K and BT11 > 280 K, and not a cold top. It also removes the smoke label there, and the gate lets VEIL through where r1.876 is high.
  - Odd passes, inside model-smoke columns: catches 61 % of the cloud, and wrongly moves 11 % of the smoke.
  - Edge check: no pile-up at the swath edges. Track 09 is 24 % VEIL, tracks 02/18 are 1-2 %.
- **Rejected along the way:** lower thin-smoke cuts.

  | thin-smoke cut | CPL even | CPL odd | note |
  |---|---|---|---|
  | 0.045 (kept) | 66.4 | 61.4 | |
  | 0.03 | 64.9 | 59.5 | failed the CPL-clear guardrail |
  | 0.025 | 62.0 | 55.4 | |

  The lidar does not support calling more faint haze smoke.

## Instrument loop result (2026-12-04, 15 rounds, `out/instloop/log.jsonl`)

| round | change | CPL even | CPL odd (hidden) | decision |
|---|---|---|---|---|
| 0 | shipped settings | 65.7 | 60.8 | baseline |
| 1 | no clicks in training | 66.4 | 61.4 | ACCEPT |
| 5 | thin-cloud rule, r1.876 > 0.018 | 76.5 | 72.1 | REJECT: GOES smoke found 98.5 -> 93.6 (limit -2) |
| 6 | thin-cloud rule, r1.876 > 0.022 | **73.3** | **67.1** | **ACCEPT** |
| 2, 7-10, 13-15 | model settings, stricter 5.26 µm cut, patch size, land gap | 72.9-73.3 | 67.1-68.7 | ties, rejected |
| 11 | clicks back in | 72.9 | 67.6 | rejected (clicks do not help) |
| 12 | rule off again | 66.4 | 61.4 | rejected (guardrail: VEIL collapses) |

- **Champion vs the shipped model, by CPL class (even / odd):**

  | CPL class | shipped | champion |
  |---|---|---|
  | cloud | 29 / 25 | 56 / 45 |
  | aerosol | 73 / 69 | 67 / 69 |
  | clear | 97 / 90 | 97 / 88 |

- **GOES with the champion:**
  - smoke found 96.7 % (98.5 % before);
  - clear but GOES smoke 0.2 %;
  - cloud confirmed 83 %.
- **Knob tuning has stalled:** 8 rounds tied at about 73.3. Further gains need new physics or new referee data, not compute.
- **Visible flaw:** a few VEIL specks over dark ground at the left swath edge of tracks 05 and 09 (`out/instloop/iter06_vs_iter01.png`).
- **Shipped (Hades: "whatever best"):**
  - `selflearn` defaults are now W_CLICK = 0 and TEACH veil2_on = 1, veil2_r188 = 0.022;
  - retrained, then out/final and the GeoTIFFs were regenerated;
  - backups in `out/final_pre_instloop`, `out/selflearn_pre_instloop` and `out/geotiff_pre_instloop`.

## New model vs SIT-FUSE, same referee (2026-12-04, `code/sitfuse_vs_model.py`, `out/sitfuse_compare/`)
- SIT-FUSE (pretrained FIREX-AQ DBN + cluster heads, `code/encode_track.py`) was run on all 19 tracks (`out/sitfuse/`).
- **Naming:** clusters have no names, so SIT-FUSE got the most generous naming possible. Each fine cluster (67 used) was named by the CPL lidar itself, on even passes.
- **Scoring:** both are scored on the 1571 odd-pass columns, which neither the naming nor the loop used.

| CPL on top (odd passes) | SIT-FUSE, named by the lidar | our model |
|---|---|---|
| thin cloud | **57.0** | 44.6 |
| smoke (aerosol) | **73.0** | 68.7 |
| clear | 32.4 | **88.1** |
| overall | 62.6 | **64.4** |
| balanced | 54.1 | **67.1** |

- **Reading:** ours is better overall and much better balanced, mainly because SIT-FUSE cannot tell clear ground from thin haze. SIT-FUSE clusters do carry thin-cloud information that our model misses, even though they got naming from the referee itself, which ours did not.
- In normal use SIT-FUSE has no names at all. Its edges are also limited (track 09 best-case IoU 0.55, Finding 1).
- **Next idea:** fuse the two. Use the SIT-FUSE cluster id as an extra feature, or as a thin-cloud hint in the teacher, judged by the loop.

## SIT-FUSE fusion (2026-12-04, `code/sitfuse_names.py`, `selflearn.sitfuse_cloudprob`, loop rounds 16-20)
- **Cluster meanings:** each SIT-FUSE cluster's cloud probability was learned from CPL even passes only (`out/sitfuse_compare/cluster_cloud_prob.json`; 67 fine clusters, prior 0.36, best clusters 0.70-0.78).
- **Two modes** (`TEACH.fuse_on`):
  - 1 = the probability is an extra model input;
  - 2 = it is also a VEIL teacher hint, where p >= fuse_p, r1.876 > 0.012 and BT11 > 280 K.

| round | change | CPL even (cloud / aerosol) | CPL odd (hidden) | GOES smoke found | decision |
|---|---|---|---|---|---|
| champion | | 73.3 (56.2 / 67.1) | 67.1 | 96.7 | |
| 16 | fusion as input only | 73.3 | 67.6 | 96.8 | tie |
| 17 | input + teacher hint, p >= 0.6 | 73.5 (59.4 / 64.6) | **70.1** | 96.4 | rejected: +0.2 < 0.5 bar |
| 18 | input + teacher hint, p >= 0.5 | 73.6 (73.1 / 51.0) | 70.4 | 94.5 | rejected: GA |
| 19-20 | old VEIL thresholds | 72.9-73.1 | 67.9-68.6 | | rejected |

- **Reading:**
  - The SIT-FUSE hint buys more thin cloud for less smoke, about one for one on even passes. So the steering score barely moves.
  - The hidden odd score rose 3 points with mode 2. Rejected rounds scatter 67.1-68.7 on odd passes, so +3 is above that noise.
  - Not adopted: the odd passes are the hidden test and must not decide. The loop's rule (even +0.5) holds.
- **Champion unchanged:** no clicks + thin-cloud rule (r1.876 > 0.022).
- **Fusion stays available but off** (`fuse_on = 0`). A third, independent referee (for example more lidar data, or CALIPSO-like products) could settle it.

## Last checks (2026-12-04, Hades: "just do it all")
- **Left-edge VEIL specks (tracks 05/09):** both the 1.88 µm reflectance and the 5.26 µm depression say thin high cloud. Real cloud, kept.
- **Lidar faint-layer filter** (`code/cpl_strength.py`, `out/cpl/strength_score.json`): 1064 nm backscatter decoded from the public CPL quicklook (registration checked by time shift).

| top layers kept | columns | overall | balanced | cloud | smoke | clear |
|---|---|---|---|---|---|---|
| all | 3067 | 64.9 | 69.9 | 50.9 | 67.9 | 91.0 |
| >= 0.003 /sr/km | 2326 | **73.6** | **76.2** | 52.4 | **85.2** | 91.0 |

  - Many smoke "misses" are layers too faint for MASTER. Thin-cloud misses are genuine: the remaining gap.
- **Third referee, GOES-18 ACHA cloud-top height** (`code/acha_referee.py`, `out/goes/acha_compare.json`; parallax for 7.5 km tops; never used for tuning):

| maps | ACHA high cloud (>= 5 km) called cloud | ACHA no-cloud called cloud |
|---|---|---|
| before the loop | 17/63 (27.0 %) | 0/142 |
| shipped (thin-cloud rule) | 32/63 (50.8 %) | 0/142 |
| fusion mode 2 | 33/63 (52.4 %) | 0/142 |

  - Confirms the thin-cloud rule independently. Fusion: one pixel, a tie. It stays off.
- **Fire vs GOES-18 FDC:** 87.7 % of GOES fire pixels have MASTER fire within one ABI pixel. The misses are GOES time-filtered detections with no MASTER heat.
- **AGU deck:** 12 slides from this record (Claude artifact, private until shared).

## One-time test on flight 26-691-00 (8 Sep 2026; Hades's go 2026-12-04: "Yes, run it")
- **What ran:** the shipped model, frozen (`code/run_f691.py`). No training, no tuning, nothing learned from this flight. L1B from the public ASAP share (`MASTERL1BV01_20260908.tgz`, 9 tracks, hashes in `l1b_691/SHA256SUMS`). The lock in `selflearn.load` opens only with `HADES_GO_691=2026-12-04`.
- **Scene:** very different from Sand Creek. The CPL lidar sees an aged smoke layer at 11-12 km over 81 % of columns. There is no active fire under the flight: GOES-18 has 0 fire pixels, and so does MASTER.
- **Referees** (`code/cpl_referee_691.py`, `code/goes_691.py`; same decoders and scores as for 26-681-00):

| referee | 26-681-00 (hidden passes) | 26-691-00 (all unseen) |
|---|---|---|
| CPL agreement, overall / balanced | 67.1 / 69.9 | **20.6 / 49.9** |
| CPL smoke on top called smoke | 68.7 | **13.5** (75 % called clear) |
| CPL cloud on top called cloud | 44.6 | 38.0 |
| CPL clear called clear | 88.1 | 98.2 |
| faint-layer filter (>= 0.003): overall / smoke / cloud | 73.6 / 85.2 / 52.4 | 60.2 / 5.4 / 52.9 (only 467 of 3390 columns left) |
| GOES smoke found | 96.7 | **11.6** |
| model clear where GOES sees smoke | 0.2 | **10.3** |
| model cloud confirmed by GOES cloud mask | | 87.5 |
| ACHA no-cloud pixels called cloud | 0 % | **27.8 %** (74 of 266) |
| teacher agreement (G5 bar 0.99) | >= 0.99 | 0.78-0.998 |

- **Reading:**
  - The model does not carry over. It learned plume smoke over an active fire. It does not see a thin, aged, high smoke layer: most of that layer is fainter than 0.003 at 1064 nm, which on 26-681-00 marked layers too faint for MASTER.
  - **New false cloud:** a bright strip along tracks 06/07 (the solar hot spot, sun behind the aircraft) is called thin cloud. ACHA false alarms went from 0 to 28 %. On 26-681-00 the thin-cloud rule never fired falsely.
  - **What carries:** clear ground (98 %), cumulus on track 01 (detached cloud), and cloud confirmed by GOES (87.5 %). No false fire.
- **Rule kept:** this was the one-time test, so nothing is tuned on it. Fixing the hot-spot false cloud, or detecting high aged smoke, would need new physics and a fresh test flight.

## Fixes after the 26-691-00 test, and two fresh flights (2026-12-04, Hades: "fix it so we can merge")
- **Diagnosis corrected:** the bright false cloud on 8 Sep tracks 06-09 is **not** a solar hot spot (the phase angle never gets below 34 deg). Those tracks were flown with the sun 76-91 deg from zenith; Sand Creek's training data spans 32.4-75.0 deg. Brightness rises toward both swath edges: a long slant path through a smoke layer.
- **Fix 1, sun-angle guard** (`selflearn.SZA_MAX = 75.1`, `out_of_domain`): pixels lit by a lower sun than in training get class **0 = not classified**. The limit is the training data's own maximum, not tuned. On Sand Creek it changes **0 pixels**, so all Sand Creek maps and scores are unchanged.
- **Fix 2, scene flag** (`TEACHER_OK = 0.95`): a track where the model agrees with its own physics teacher on < 95 % of labelled pixels is reported as `scene_unlike_training` in `summary.json`.
- **General tools:**
  - `code/run_flight.py` applies the frozen model plus guards to any flight.
  - `code/referee_flight.py` scores any flight with CPL (all / classified / faint-filtered columns), GOES ADP, ACM, FDC and ACHA.

| flight | role | CPL all (balanced) | CPL smoke / cloud / clear | GOES smoke found | clear but GOES smoke | ACHA hit / false alarm |
|---|---|---|---|---|---|---|
| 26-681-00 Sand Creek | training (hidden passes) | 67.1 (69.9) | 68.7 / 44.6 / 88.1 | 96.7 | 0.2 | 51 / 0 |
| 26-691-00 8 Sep, no guard | one-time test | 20.6 (49.9) | 13.5 / 38.0 / 98.2 | 11.6 | 10.3 | 100 (2 px) / 27.8 |
| 26-691-00 8 Sep, with guard | re-run, **not blind** | 13.4 (37.7); classified 16.2 (48.1) | 8.3 / 38.6 / 97.5 (classified) | 0 | **0** | 100 / **11.3** |
| 26-688-00 28 Aug | fresh, dev | 30.7 (63.2) | 25.0 / 74.6 / 90.0 | **80.3** | 0 | **93.5 / 0** |
| 26-692-00 10 Sep | fresh, test | 36.7 (46.0) | 6.0 / 40.7 / 91.4 | (no GOES smoke) | 0 | 62 / 1.0 |

- **Guard on 8 Sep:** tracks 06-09 are not classified. False cloud vs ACHA falls 27.8 -> 11.3 %, and clear-but-GOES-smoke 10.3 -> 0 %. What remains is track 03: aged smoke at 11-12 km reflects at 1.88 um like cirrus. Only 8 Sep has that kind of smoke (survey of 15 INSPYRE lidar curtains: at most 10 % elsewhere), so it cannot be fixed and tested honestly.
- **28 Aug (fresh fire flight):** the fire plumes of tracks 12-20 are mapped as smoke. GOES smoke is found 80 %, high cloud 94 % with no false alarms, and the guard catches track 21. CPL smoke agreement is low (25 %): the lidar's aerosol is mostly diffuse low haze (1064 filter: 42 %).
- **10 Sep (fresh test):** smoke-free. CPL "aerosol" here is non-smoke aerosol, and GOES flags no smoke, so the 6 % is not a smoke score. Clear 91 %, GOES cloud confirmed 88 %, ACHA false alarms 1 %.
  - **New failure:** open ocean and bright marine haze/stratus off California (tracks 06-09) are called land. Tracks 07/08 are flagged; 06/09 have no teacher labels, so they are not flagged.
- **Open, needs Hades** (not changed):
  - **Column rule on 28 Aug tracks 05-10:** cumulus fields become column smoke, because the interim fire mask finds 10-23 hot pixels per track there. GOES sees no fire, but track 06 shows smoke in true colour, so they may be small real fires. Tying "fire-connected" to the fire mask changes 2.7 % of Sand Creek cloud tops; dropping only sun-heated ground changes 1.2 % and barely helps 28 Aug. Column vs detached is Hades's policy, and FIRE is frozen to v0.
  - Ocean / marine stratus (needs water and cloud physics for open sea).
  - Aged high smoke (no honest test flight).

## Model v2 (2026-12-04/05; Hades: "merge and start steps 1 and 2")
- **Merged:** PR #2 into the handoff branch, then PR #1 into main (merge commits 72cbed1, d4f4455). Hades's go.
- **New fire referee: VIIRS 375 m** (`code/viirs_fire.py`). Source: NOAA enterprise I-band fire EDR, public buckets for S-NPP, NOAA-20 and NOAA-21. GOES-18 fire pixels are 2 km and miss small fires.
  - Sand Creek: 95.7 % of MASTER interim fire pixels have a VIIRS fire within 1 km, and MASTER finds 97.9 % of VIIRS fires.
  - 28 Aug: the GOES-only check had called most MASTER fire "unconfirmed". VIIRS confirms 95-100 % on 13 tracks. The false ones (tracks 04/05/11, most of 06) all come from one test: BT11 > 320 K with a 3.9 um excess > 10 K. That is bright sunlit ground reflecting sunlight at 3.9 um.
- **Three changes** (`selflearn.V2`), each graded on Sand Creek with the instrument-loop guardrails (`code/v2_eval.py`, `out/v2/`):
  1. `fire_ctx`: the warm-ground fire test must also stand out from its 15x15 surroundings at 3.9 um (> 15 K).
  2. `column_from_fire`: the column rule's "fire-connected" means near a fire-mask pixel, not near any ground hotter than 320 K.
  3. `open_water`: an open-sea branch in the teacher (r087 <= 0.03, r160 <= 0.015, r221 <= 0.015, NDWI >= 0.3, no cloud). The lake rule needs warmer land around the water, which open sea lacks.
  - Also tried: **multi-flight training** (teacher labels from 28 Aug + 10 Sep added). **Rejected:** it failed guardrail GD (CPL clear -3.5 on Sand Creek steering passes; even 73.3 -> 72.1).

| Sand Creek | CPL even / odd | even cloud / aerosol / clear | odd clear | GOES smoke found / clear-but-smoke / cloud confirmed | guardrails |
|---|---|---|---|---|---|
| v1 shipped (reproduced) | 73.3 / 67.1 | 56.2 / 67.1 / 96.6 | 88.1 | 96.7 / 0.2 / 83.0 | pass |
| + fire | 73.3 / 67.1 | same | 88.1 | same | pass |
| + column (= v2 with water) | 73.2 / **68.3** | 56.0 / 67.0 / 96.6 | **91.8** | 96.7 / 0.3 / 84.2 | pass |
| + multi-flight | 72.1 / 66.5 | 56.0 / 67.3 / 93.1 | 85.8 | 97.2 / 0.2 / 82.5 | **GD fail** |

- **VIIRS check of fire v2:** Sand Creek precision 95.7 -> 95.9 %, recall unchanged 97.9 %. 28 Aug precision 72.2 -> 95.2 %, recall unchanged 96.2 %.
- **Dev flights with v2:**
  - 10 Sep: the ocean becomes water (35 % of the flight, was 0); CPL clear 91.4 -> 99.2 %.
  - 28 Aug: column smoke -27 %. Column smoke left on tracks 07-20 is mostly next to a VIIRS fire.
- **Blind test**, once, flights never looked at before (`code/blind_test.sh`, `out/blind/`):

| flight | model | CPL agree (balanced) | CPL smoke / cloud / clear | GOES smoke found | ACHA hit / false alarm | fire px VIIRS-confirmed | column px near a VIIRS fire |
|---|---|---|---|---|---|---|---|
| 26-684-00 20 Aug (smoke 85 %) | v1 | 47.3 (49.3) | 51.9 / 5.1 / 90.9 | 77.5 | 0 of 16 / 0 | 84.9 % | 15.2 % |
| | **v2** | 46.4 (49.1) | 50.9 / 5.4 / 90.9 | 77.2 | 0 of 16 / 0 | **87.9 %** | 23.0 % |
| 26-687-00 26 Aug (cloud 91 %) | v1 | 71.0 (65.2) | 26.8 / 75.0 / 93.8 | (none) | 92.3 / 5.6 | 63.4 % | 25.7 % |
| | **v2** | 71.1 (64.7) | 25.2 / 75.3 / 93.8 | (none) | 92.3 / 5.6 | **85.8 %** | 29.2 % |

- **Reading:**
  - v2 ties v1 on smoke and cloud, and is clearly better on fire (fewer false fires, same real fires found).
  - The cloudy blind flight scores 71 % with the lidar and 92 % against GOES cloud height: the cloud physics carries.
  - The smoky blind flight finds 77 % of GOES smoke. Its few high clouds are missed (ACHA 0 of 16; CPL cloud 5 %). 27 % of it is unclassified because the sun was too low.
- **Shipped:** v2 (`out/selflearn/model.pkl`; v1 kept as `model_v1_2026-12-04.pkl`; maps `out/final_v1_2026-12-04`, `out/geotiff_v1_2026-12-04`). Sand Creek maps and GeoTIFFs regenerated.
- **Open for Hades:**
  - ~~**Column rule is per connected cloud body**~~: done 2026-12-05, see "Column rule per pixel" below.
  - High cloud on 20 Aug.
  - Aged high smoke (8 Sep only).

## Column rule per pixel (2026-12-05; Hades: "per-pixel")
- **Change:** `selflearn.apply_rule` with `V2["column_per_pixel"] = 1` (now the default). Cold-top pixels within `COLUMN_RADIUS_PX` (200 px) of the dilated fire mask are column smoke (6); every other cold-top pixel is detached cloud (7), even in the same connected body. Before: the whole body became column if any of its pixels was within 200 px.
- **Post-processing only:** the trained model (`out/selflearn/model.pkl`) is unchanged; so are the teacher, training and every other class. Check: `predict_all.py` with the new rule and `column_pp_apply.py` on the old maps give identical Sand Creek maps (0 of 48.6 M pixels differ).
- **Sand Creek** (`code/v2_eval.py column_pp`, `out/v2/column_pp/`): all guardrails pass. Lidar 73.2 / 68.3 % (unchanged: CPL scores column and detached both as cold top). GOES: smoke found 96.7 % (same), MASTER detached cloud confirmed by GOES 84.2 -> 83.4 %, clear-but-GOES-cloudy 5.8 % (same). Column pixels 1,001,649 -> 533,081 (47 % become detached cloud).
- **Other flights** (`code/column_pp_apply.py` on the saved v2 maps, `out/colpp/`; same model, re-runs, not blind):

| Flight | Column px v2 -> per pixel | Column px each with a VIIRS fire within radius | GOES |
|---|---|---|---|
| 20 Aug | 186,707 -> 107,529 | 23.0 -> 39.8 % | detached cloud confirmed 26.3 -> 25.0 % |
| 26 Aug | 5,870,313 -> 835,023 | 5.1 -> 31.8 % | MASTER smoke where GOES cloudy 1222 -> 229 ABI px; detached confirmed 91.6 -> 93.3 % |
| 28 Aug | 3,334,404 -> 824,346 | 16.3 -> 64.8 % | (no CPL panel times recorded; VIIRS only) |

  Lidar on 20/26 Aug unchanged (33.1 / 71.1 %). The rest of the column smoke is near MASTER fire pixels that VIIRS did not see at its overpass. 20 Aug has 27 % low-sun class 0, where hidden fire pixels could make the post-processed map move slightly more column than a full re-run.
- **Trade-off (open for Hades):** column tops that drift more than 200 px downwind are cut: their tails become detached cloud (Sand Creek tracks 01 and 06, `out/colpp/column_pp_compare.png`). Options if that is wrong: a larger radius, or distance measured along the cloud body from its fire-side end.
- **Shipped:** per-pixel default. v2 per-body maps kept as `out/final_v2_2026-12-05`, `out/geotiff_v2_2026-12-05`; set `column_per_pixel=0` to reproduce them.
