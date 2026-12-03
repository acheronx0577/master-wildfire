# v9b (flight 26-681-00 only)

Built 3 Dec 2026 after Hades's 10:43 AM PT call on official v9: the faint patch in the **bottom-right** of the track 09 plume crop (`v9_track09_plume.png`, cols 2500–3900) is cloud; the faint patch in the **bottom-left** of the same crop is **UNSURE** (he thinks it is probably cloud). Official v9 stays on disk unchanged. Fire is stamped from v0 and is pixel-identical to v0 on all 19 tracks. The fire-connected dense column and turret tops stay SMOKE. CPU only. No commit.

## Classes

Same five-layer scheme as v9, plus one new class:

| code | name | colour in figures | meaning |
|------|------|-------------------|---------|
| 10 | LAND | green (46,160,60) | |
| 11 | BURN | brown (139,90,43) | sub-code of land |
| 15 | WATER | blue | |
| 20 | FIRE | red | frozen to v0; never rewritten |
| 30 | SMOKE | tan (225,205,120) | fire-connected plume, turret tops included |
| 40 | CLOUD | white (250,250,250) | detached bright / faint-bright cloud |
| **45** | **UNSURE / probable-cloud** | **purple (180,80,220)** | **faint veil, not definite cloud and not smoke** |
| 0 | unlabeled | gray | below the rule floors, not land/fire/burn |
| 255 | nodata | black | |

Code 45 does not collide with 10/11/15/20/30/40/0/255.

## Flag raster

Besides the class value 45 in `tracks/{stem}.class5_v9b.tif`, a binary confidence/flag layer is written:

- `tracks/{stem}.v9b_unsure_flag.tif` — 1 where the pixel is UNSURE (class 45), 0 elsewhere (nodata 0).
- `diffs/{stem}.v9b_change.tif` — 1 = v9 SMOKE relabeled CLOUD; 2 = v9 unlabeled flagged UNSURE; 0 = unchanged.

Use class 45 or the flag; they cover the same pixels.

## Rules (applied to all 19 tracks)

Cuts were read off the two track-09 crop patches Hades pointed at, then applied everywhere. They were **not** fit on the 52 clicks.

Start from official v9 (`v9/tracks/{stem}.class5_v9.tif`).

**Dense core** = (v9 == SMOKE) AND (r65 ≥ 0.40). This is the bright column / turret body. Never rewritten.

### 1. Faint detached v9-smoke → CLOUD (40)

8-connected components of pixels that are v9 SMOKE, not v0 FIRE, and `0.18 ≤ r65 < 0.35`, kept as CLOUD when all of:

- area ≥ 200 px
- min distance to the dense core ≥ 80 px
- min distance to v0 FIRE ≥ 200 px
- median r65 < 0.32

This is the bottom-right puff: at the v9 floor (r65 ≥ 0.20) it sat only ~2 px from the giant plume component, so v9 merged it into smoke. Re-segmented on faint-only pixels it is 225 px from the dense core and 942 px from fire, r65 median 0.23. The main column's faint fringe has min distance to core = 1 px and is left as smoke.

After a component is accepted as CLOUD, any **hole** of remaining v9 SMOKE fully enclosed by that component (and not fire, not the dense r65≥0.40 core) is also written CLOUD. That is the slightly brighter core of the same bottom-right puff (595 px, r65 median 0.37). Land inside a hole is left as land.

### 2. Faint unlabeled veil → UNSURE (45)

8-connected components of pixels that are v9 unlabeled (0), not v0 FIRE, and `0.12 ≤ r65 < 0.20`, flagged UNSURE when all of:

- area ≥ 500 px
- min distance to the dense core ≥ 50 px
- min distance to v0 FIRE ≥ 150 px

This is the soft gray-blue haze over the dark hills in the bottom-left of the crop (component area 21,285, r65 median 0.14, 139 px from the dense core, 331 px from fire). It is **not** turned into CLOUD. Neighbour same-veil components that pass the same cuts are flagged the same way.

Smoke is never rewritten to 45. Land, water, burn, and fire are never rewritten by either rule.

## Files

- `tracks/{stem}.class5_v9b.tif` — official v9b class map (19 tracks).
- `tracks/{stem}.v9b_unsure_flag.tif` — binary UNSURE flag.
- `diffs/{stem}.v9b_change.tif` — change layer vs official v9.
- `src/build_v9b.py` — the builder.
- `figures/v9b_track09_plume.png` — true colour | v9 | v9b of track 09 cols 2500–3900, with a cyan outline on the new CLOUD (bottom-right) and a magenta outline on UNSURE (bottom-left), plus a legend.
- `v9b_metrics.json` — per-track and crop pixel counts, 52-click scores, bright-column shares.

## What changed vs v9 (pixel counts)

Only the two transitions above occur (`unexpected == 0` on every track). Fire is identical to v0 everywhere. Track 09 bright column (r65 ≥ 0.40, cols 2500–3900): **0 pixels changed**.

| region | SMOKE → CLOUD (40) | unlabeled → UNSURE (45) |
|--------|--------------------:|------------------------:|
| track 09 crop (cols 2500–3900) | 21,181 | 31,567 |
| track 09 whole swath | 65,798 | 47,654 |
| all 19 tracks | 711,491 | 1,940,699 |

The rule is global, so faint detached puffs and faint unlabeled veils outside the crop, and on other tracks, are relabeled the same way. The dense column and turret tops are not in those counts.

## Scores (52 official clicks; bright column)

v9b does not claim a 52-click win over v5. The 8 cloud clicks still sit on the fire-connected column, so cloud accuracy on those 8 stays 0/8.

| | acc | smoke recall | cloud acc on 8 | bright column (t09 crop, r65≥0.40) |
|--|----:|-------------:|---------------:|------------------------------------|
| v9 | 0.712 | 0.773 (17/22) | 0/8 | 99.8% smoke / 0% cloud / 0.2% fire |
| v9b | 0.712 | 0.773 (17/22) | 0/8 | 99.8% smoke / 0% cloud / 0.2% fire |

One of the 52 moved: SMOKE click r=574, c=4452 (outside the crop) was already unlabeled in v9 (a miss) and is now UNSURE 45 (still a miss). Accuracy is unchanged. The two clicks in the lower crop (SMOKE r=583 c=3628, LAND r=610 c=3116) did not change.
