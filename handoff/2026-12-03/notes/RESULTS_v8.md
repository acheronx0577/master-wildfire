# v8 bake-off (Dec 3 2026, CPU only, nothing committed, 26-691-00 untouched)

Hades asked for a bake-off of five label sources on the same small head, after a dense GOES/HMS mask, a MASTER physics mask, and a temporal check. The 52 track-09 clicks are a check set (or CV only for C and E). Fire is frozen to v0 on every map.

Outputs: `v8/masks/*.dense_label.tif` (GOES+HMS), `v8/masks/*.physics_label.tif`, `v8/tracks/*/…class5_v8` is not a single winner map; heads are `head_state_{A,B,C,D,E}.pt`, `bakeoff_metrics.json`, `physics_stats.json`, `mask_stats.json`, figure `figures/bakeoff_track09_plume.png`. Code: `src/build_dense_masks.py`, `src/bakeoff.py`.

The portable runner was **not** updated: no new head independently beats v5/v6/v7 on the 52 labels.

## Head and features
Same architecture for every candidate: 1 seed, 15 epochs, batch 8192, MLP 23-64-64-5, Adam 1e-3, class-balanced CE, Gaussian spectral noise (0.02 in reflectance, 1 K in BT) each step. Cap 3000 pixels per class per track.

Inputs are the existing 23 features (15 band/derived + 8 PCA components of the frozen 1000-d SIT-FUSE embedding). The embedding already saw all 50 MASTER radiance bands (see the band audit in the agent report). Full 50-band reflectance/BT cubes were not rebuilt (the 50-band firedgrid GeoTIFFs are no longer on the box; L1B HDFs are). AirHARP-2, CPL, CRS and EXRAD were not on the stack (see instruments, below).

## A. GOES-18 + HMS dense 50 m masks
Rasterization (`v4_plan/src/refs.py` method, now on every pixel not stride-8):
- GOES-18 ABI L2 ACMC (cloud mask, CONUS ~2 km) and ADPC (smoke/cloud flags, ~2 km) resampled **nearest** in the GOES geostationary fixed grid. **No parallax correction.** Categorical fields are nearest, not bilinear. ABI L1b/CMI radiances were not on the box, so BT11 / BTD 11-12 / 3.9-11 thresholds from resampled ABI *bands* were not used; the mask uses the official L2 products.
- Scan timing is the nearest ACM/ADP to each track mid (12-192 s off; see `v4_plan/refs/refs_manifest.json`).
- HMS smoke polygons (EPSG:4326, Density Light/Medium/Heavy) rasterized to the MASTER grid, **inside=smoke, no buffer or feather** (`ALL_TOUCHED=FALSE`). One analysis window per track: the window that contains mid-time, else the nearest **non-degenerate** window (zero-length 2330-2330 stubs dropped). All afternoon tracks 01-12 use 11 Aug 20:10-23:30 UTC (gap 0). Tracks 13-19 are after that window ends; they still use it, with a gap from the window end of about 10 min (track 13, mid 23:40) to about 94 min (track 19, mid 01:04). The next official HMS window is 12:00 UTC on 12 Aug, 11 hours later. Binary: any density counts as smoke.

**Conflict rule (documented, not hidden):** “inside HMS = smoke” at 50 m is unusable here. The 20:10-23:30 analysis covers **~99% of every swath**. Smoke is therefore the **intersection** HMS AND ADP-smoke. Else ACM==3 → CLOUD. Else ACM<=1 and ADP smoke==0 → LAND. Else unlabeled. Fire from v0, nodata from v0. Water/burn are not produced by GOES/HMS.

Risk, which showed up: GOES ACM calls the bright convective column CLOUD. The raw GOES+HMS mask on the 52 clicks is only 0.404 accurate and has smoke recall 0.045 (1 of 22). On the bright part of the track 09 crop (r65≥0.4) the mask is 63.9% cloud and 0.2% smoke.

## B. Physics + temporal masks
Thresholds were set from histograms on validation tracks 03/10/16 (not from the 52 clicks) plus Sorenson et al., ACP 2024 (dense smoke can cool 11 µm by 20-25 K, so cold alone is not cloud).

| rule | bands | threshold | label |
|---|---|---|---|
| vis-bright + SWIR-dark | B5 0.65 µm (`r65`), B22 2.21 µm (`r221`) | r65≥0.25 and r221≤0.12 | SMOKE |
| vis-bright + SWIR-bright + cold 11 µm | B5, B22, B48 11.22 µm (`dT` = local clear 11 µm − BT11) | r65≥0.25 and r221≥0.15 and dT≥25 K | CLOUD |
| dark, not cold | B5, dT | r65≤0.15 and dT<15 K, not smoke/cloud/fire | LAND |
| MWIR fire anchor | B31 3.91 µm radiance in `bg6` → BT39; plus v0 fire | BT39≥320 K and BT39−BT11≥15 K, or v0 fire; dilated 60 px. Vis-bright components that touch this prior and are not already cloud → SMOKE. Never writes FIRE. | smoke prior |
| unlabeled | everything else | — | 0 |

The 0.12-0.15 gap in r221 is left unlabeled on purpose. Fire pixels stay v0.

**Track 09 coverage** (of valid pixels): LAND 48.94%, SMOKE 16.77%, CLOUD 3.89%, FIRE 0.76%, **unlabeled 29.64%**. Vis-bright+SWIR-dark: 303615 px; vis-bright+SWIR-bright: 449974; cold+SWIR-bright: 186315; MWIR-hot: 80995.

**Temporal:** no other MASTER L1B over Sand Creek is on the box. Flight 26-682-00 (12 Aug, same fire) now has a public tarball `MASTERL1BV01_20260812.tgz` on the ASAP share (dated 20 Nov 2026, 4.3 GB) but it was not downloaded here; an earlier inventory had listed that flight as Level-0 only (missions page, 16 Nov). It was not used. Sept 8 26-691-00 was not touched. The temporal branch is a GOES-18 ACM/ADP scan 30-90 min before the overpass, nearest-resampled at 2 km, no parallax. Where an earlier ADP file matched, stable-clear pixels could reinforce LAND and new ADP smoke could reinforce SMOKE, but only on pixels the physics mask left unlabeled. Track 09 used an ACM/ADP scan 63 min earlier and added 970k land and 62k smoke reinforcements. Several tracks found an earlier ACM but not a same-time ADP (ADP start times do not always line up) and got no temporal extra. This is a coarse 2 km signal, not 50 m change detection.

Physics mask vs the 52 clicks (no training): acc 0.673, smoke recall 0.545 (12/22). On the bright column, 47.6% smoke / 51.0% cloud (mixed; better than GOES).

## C–E and the bake-off
A, B, D never see the 52 clicks (they may use track 09 *masks*). C and E train on the clicks; their **table scores are 13-fold CV** (4 points/fold) over the same 52, all on track 09 — **not a fully independent test**. The C and E *maps* in the figure were trained on all 52 for display only.

| candidate | 52 acc | 52 smoke recall | white-column (r65≥0.4) smoke / cloud | referee 05/13/18 balanced | train s | fire = v0 |
|---|---|---|---|---|---|---|
| v5 | 0.865 | 0.864 (19/22) | 33.2 / 65.9 | 0.672 | — | yes |
| v6 | 0.865 | 0.864 | 33.8 / 65.9 | 0.687 | — | yes |
| v7 | 0.865 | 0.864 | 28.6 / 71.2 | 0.658 | — | yes |
| A GOES+HMS only | 0.538 | 0.136 (3/22) | 4.2 / 95.5 | **0.755** | 2.9 | yes |
| B physics+temporal only | **0.712** | **0.591** (13/22) | **46.6 / 53.2** | 0.523 | 1.9 | yes |
| C 52 clicks only (CV) | 0.885* | 0.909* (20/22) | 37.7 / 62.0 (display map) | 0.621 | 0.1 | yes |
| D A+B, no clicks | 0.692 | 0.500 (11/22) | 42.7 / 57.1 | 0.525 | 2.0 | yes |
| E A+B+clicks (CV) | 0.192* | 0.000* | 0.0 / 98.6 | 0.280 | 26.3 | yes |

\*C and E are cross-validated on the same 52 track-09 points.

**White-column verdict:** A (and E) call the billowing mass CLOUD — the error Hades flagged. B is the only new head that treats a large share of those bright pixels as SMOKE (about half). Even B, C, v5 and v7 still leave the very brightest turret tops as cloud. Nobody fully follows his call on the whole column.

**Winner:** among heads that never saw the 52 labels, **B** wins on those 52 (acc 0.712, smoke recall 0.591) and is the least wrong on the column. C has the highest 52 numbers but they are CV on the same 52 and are not an independent win over v5. E collapsed (the coarse GOES cloud labels drowned the clicks despite a 10× click weight). A wins the GOES/HMS referee on 05/13/18 (0.755) because it is trained on the same family of labels as the referee — that is not an independent second view. **No new head independently beats v5/v6/v7 (0.865 / 0.864) on the 52.**

## Instruments on flight 26-681-00 (public sources only; nobody contacted)
ASAP flight page lists additional sensors: AirHARP-2, BBR, CPL, CRS, EXRAD, iSTORM, LIP, Mavo Edge, MVIS. S-HIS, CFI and the GSFC IR camera are not named on that line.
- **MASTER:** all 50-band L1B on the box (19 HDFs). Imager swath, ~50 m on the Fire-D grid. Used.
- **CPL:** nadir curtain. Browse images for 11 Aug 2026 exist at the Iowa CPL INSPYRE-26 site. The same site says processed data files are **not yet public** (“preliminary… we will not post the actual processed data files until post-mission”). Not on the box, not used. Would be encoded as a nadir-column + `has_nadir_data` mask, not a fake 2-D field.
- **AirHARP-2, CRS, EXRAD, BBR, iSTORM, LIP, Mavo Edge, MVIS:** listed as flying; no public downloadable granules for this flight were found on the box or in the earlier v4 inventory, and this pass did not obtain any. CRS/EXRAD would also be nadir curtains if they appear later.
- **26-682-00 (12 Aug):** same fire, possible temporal MASTER pair. L1B tarball is now listed on asapdata.arc.nasa.gov/share/INSPYRE/ but is not on the box and was not downloaded.

## Figure
`figures/bakeoff_track09_plume.png` — true colour | v5 | v7 | A | B | C | D | E, same track 09 cols 2500-3900 crop, panel labels on the panels. C and E maps are the all-52 display models.

## Water-content signal and candidate F (added 10:01–10:25 AM PT, 3 Dec 2026)

Amendment: split cloud (droplets) from smoke (dry) with a water-content signal, then add candidate F. Nothing earlier was replaced. A later correction: MASTER **does** have 1.9 µm water-absorption channels. The real 11 Aug 2026 L1B band table (track 09 ingest manifest, from `Central100%ResponseWavelength`) was used, not the earlier “no 1.88–1.9 / SWIR starts at 1.609” statement.

### (1) Bands and wavelengths
Exact centres from the L1B metadata (`vast_run_26-681-00/ingest/MASTERL1B_2668100_09_20260811_2239_2249_V01/…manifest.json`):

| MASTER band | centre (µm) | 50% edges (µm) | solar irradiance | role |
|---|---|---|---|---|
| B9 | 0.866 | 0.845–0.887 | 929.003 | R0.87 |
| B11 | 0.946 | 0.926–0.968 | 782.870 | R0.94 column-vapour proxy vs B9 |
| B12 | 1.602 | **1.576**–1.631 | 234.795 | R1.6. SWIR starts here at 1.576, not 1.609 |
| B17 | 1.876 | 1.854–1.893 | 137.483 | 1.9 µm (already `r188` in the 23-d features) |
| B18 | 1.928 | 1.900–1.951 | 126.129 | 1.9 µm (newly warped, `v8/b18/*.b18.tif`) |
| B22 | 2.210 | 2.185–2.234 | 78.009 | R2.2 |

**There is still no 1.38–1.4 µm band** (gap from B11 0.946 to B12 1.602). B17 and B18 **do** exist. B13 (1.660 µm) is also present and was not required; B12 already sits in the 23-d cache as the 1.6 µm window. Reflectance is πL / (E0 cos SZA) with the SSI in the table. Low-sun / shadow caveat: later tracks (16, 18, 19) have large SZA; 1.9 µm radiance is very low and 11 µm dT contrast shrinks.

### (2) Index formulas, thresholds, and why
Droplet / particle-size indices (the label rule):

- nd16 = (R0.866 − R1.602) / (R0.866 + R1.602)
- nd22 = (R0.866 − R2.210) / (R0.866 + R2.210)  (same as the existing `nbr` feature)
- rat  = R2.210 / R1.602   (phase / effective-radius style)

Column vapour (feature only, B11 vs B9):

- wvp = (R0.866 − R0.946) / (R0.866 + R0.946)

1.9 µm index (feature only, Hades’s original absorption idea; B17/B18 vs a nearby window):

- r19 = 0.5 × (R1.876 + R1.928)
- nd19_16 = (R1.602 − r19) / (R1.602 + r19)
- nd19_22 = (R2.210 − r19) / (R2.210 + r19)

**Thresholds were frozen from detached cloud vs thin downwind smoke on tracks 01/03/08/10/14/16. They were not fit on the 52 clicks and were not retuned on track 09.** On those calibration tracks, detached cloud (vis-bright, SWIR-bright, dT≥25 K, far from fire) has nd16 p50 ≈ 0.07–0.17 and rat p50 ≈ 0.78–0.83. Thin/downwind smoke (vis-bright, SWIR-dark, dT<25 K, far from fire) has nd16 p50 ≈ 0.29–0.40 and rat p50 ≈ 0.50–0.62. Clear land is dark in the visible, so it is left unlabeled by construction.

Water-rich (cloud candidate): r65 ≥ 0.25 **and** nd16 ≤ 0.20 **and** rat ≥ 0.72  
Water-poor (smoke candidate): r65 ≥ 0.25 **and** nd16 ≥ 0.26 **and** rat ≤ 0.66  
Else unlabeled. The 0.20–0.26 nd16 / 0.66–0.72 rat gap is deliberate.

Why this works for 1.6/2.2: liquid/ice condensate absorbs only modestly at 1.6 and 2.1–2.25 µm, so cloud stays relatively bright in SWIR (low nd16, high R2.2/R1.6). Dense smoke is bright in the visible but drops fast toward SWIR because of small particles (high nd16, low ratio). The 1.9 µm index was **not** used to write the pseudo-labels: it is dominated by water **vapour** (Hook et al. 2001). A high plume top looks bright at 1.9 µm because there is less vapour above it, whether the top is smoke or cloud, and the signal is low.

### (3) Agreement with the 52, and the plume vs cloud vs land
Water channel vs the 52 (thresholds not fit on them): only 13 of 52 pixels are labeled, because land/burn and thin smoke with r65 < 0.25 are unlabeled by design. Accuracy on those 13 is 0.769; treating unlabeled as a miss is 0.192 (4 of 22 smoke hits).  

- SMOKE (22): 4 water-poor, 2 water-rich, 16 unlabeled. nd16 p50 = 0.228, rat p50 = 0.709 (in the gap), wvp p50 = 0.171, nd19_16 p50 = 0.806.  
- CLOUD (8): 6 water-rich, 1 water-poor, 1 unlabeled. nd16 p50 = 0.093, rat p50 = 0.827, wvp p50 = 0.085, nd19_16 p50 = 0.636.  
- LAND (17) and BURN_SCAR (5): all unlabeled. nd19_16 p50 = 0.911 (land) / 0.864 (burn).

Track 09 distributions (held out; p50):

| region | n | nd16 | rat | wvp | nd19_16 | r19 | water-rich % | water-poor % |
|---|---|---|---|---|---|---|---|---|
| clear land, far from fire | 2,044,693 | 0.178 | 0.620 | 0.251 | 0.903 | 0.008 | 0.0 | 0.0 |
| detached cloud, far from fire | 175,515 | 0.110 | 0.807 | 0.098 | 0.669 | 0.094 | 78.9 | 0.4 |
| crop cols 2500–3900 | 1,252,982 | 0.221 | 0.689 | 0.190 | 0.782 | 0.018 | 12.1 | 18.7 |
| bright plume (crop, r65≥0.4) | 252,007 | 0.220 | 0.677 | 0.114 | 0.732 | 0.052 | **41.1** | **39.3** |
| crop r65 0.40–0.55 | 152,107 | 0.297 | 0.563 | 0.127 | 0.758 | 0.032 | 16.5 | **61.8** |
| crop r65 0.55–0.70 | 40,900 | 0.112 | 0.784 | 0.097 | 0.678 | 0.104 | 62.9 | 11.6 |
| crop r65 ≥0.70 (turret tops) | 59,000 | 0.091 | 0.827 | 0.091 | 0.644 | 0.173 | **89.4** | 0.7 |
| crop west cols 2500–2966, r65≥0.4 | 90,099 | 0.106 | 0.823 | 0.099 | 0.681 | 0.121 | 76.7 | 5.1 |
| crop mid / east, r65≥0.4 | 86,222 / 75,686 | 0.311 / 0.281 | 0.556 / 0.573 | 0.127 / 0.118 | 0.748 / 0.749 | 0.033 / 0.035 | 29.3 / 12.1 | 57.0 / 59.9 |

**Honest plume read:** the big white mass is **mixed, not uniformly water-poor smoke and not uniformly water-rich cloud.** The very brightest turret tops (r65≥0.70, and the west side of the crop) are water-rich at 1.6/2.2 and look like condensate — possible pyroCu or a condensed core. The moderately bright body and the mid/east downwind side are water-poor and look like dry smoke. The 1.9 µm index agrees that the turret tops resemble high detached cloud (nd19_16 p50 0.644 vs cloud 0.669 vs land 0.903 vs thin smoke ~0.80–0.85), but that is the Hook vapour/height effect: high tops are bright at 1.9 µm whether they are smoke or cloud. The 1.9 µm channel does **not** by itself split phase. Hades’s visual call that the column is the smoke plume still stands for the mass as a whole; the water indices say the brightest tops are the part most consistent with condensate.

### (4) Candidate F, A–E with water features, and ranking
F = D labels (GOES+HMS ∪ physics) **plus** the 1.6/2.2 water channel (water wins vis-bright smoke↔cloud disagreements and fills unlabeled vis-bright pixels) **plus** 29-d features: the original 23 + nd16, rat, wvp, nd19_16, nd19_22, r193. E had collapsed, so F was built on D, not E. Aw/Bw/Dw/Cw/Ew are the same label sources as A–E with the six extra features added (cheap; all CPU, a few seconds per head, ~27 s for Ew CV). The 1.9 µm index is a feature in all of these heads; it is not in the water pseudo-label rule. Fire is stamped from v0; the head cannot emit FIRE. Fire identity holds on the scored tracks (09, 05, 13, 18) for every new head.

| candidate | 52 acc | 52 smoke recall | white-column r65≥0.4 smoke / cloud | referee 05/13/18 balanced | train s | fire = v0 |
|---|---|---|---|---|---|---|
| v5 / v6 / v7 | 0.865 | 0.864 (19/22) | 33.2 / 65.9 ; 33.8 / 65.9 ; 28.6 / 71.2 | 0.672 / 0.687 / 0.658 | — | yes |
| A  GOES+HMS, 23-d | 0.538 | 0.136 (3/22) | 4.2 / 95.5 | 0.755 | 2.9 | yes |
| Aw same + water+1.9 features | 0.558 | 0.227 (5/22) | 4.0 / 95.5 | 0.764 | 2.9 | yes |
| B  physics+temporal, 23-d | **0.712** | **0.591** (13/22) | **46.6 / 53.2** | 0.523 | 1.9 | yes |
| Bw same + water+1.9 features | **0.712** | **0.591** (13/22) | 46.4 / 53.5 | 0.521 | 2.0 | yes |
| D  A+B, 23-d | 0.692 | 0.500 (11/22) | 42.7 / 57.1 | 0.525 | 2.0 | yes |
| Dw same + water+1.9 features | **0.712** | **0.591** (13/22) | 46.0 / 53.9 | 0.544 | 2.1 | yes |
| **F** D labels + water channel + 29-d | 0.615 | 0.364 (8/22) | 47.0 / 52.9 | 0.516 | 2.2 | yes |
| C  52 only, 23-d (CV) | 0.885* | 0.909* (20/22) | 37.7 / 62.0 (display) | 0.621 | 0.1 | yes |
| Cw 52 only, 29-d (CV) | 0.654* | 0.227* (5/22) | 28.5 / 70.4 (display) | 0.468 | 0.1 | yes |
| E  A+B+clicks, 23-d (CV) | 0.192* | 0.000* | 0.0 / 98.6 | 0.280 | 26.3 | yes |
| Ew same + 29-d (CV) | 0.250* | 0.000* | 0.0 / 99.0 | 0.234 | 27.4 | yes |
| water channel only (no head) | 0.192 | 0.182 (4/22) | 39.3 / 40.9 (19.6 unlabeled) | — | — | — |
| F labels only (no head) | 0.558 | 0.273 (6/22) | 40.9 / 49.8 (9.1 unlabeled) | — | — | — |

\*C/Cw/E/Ew table scores are 13-fold CV on the same 52 track-09 clicks, not a fully independent test. Adding 6 features hurt C (29-d on ~48 training points). E and Ew still collapse.

**Updated ranking (independent heads, never trained on the 52):** B, Bw and Dw tie on the 52 (acc 0.712, smoke recall 0.591). Dw is a small lift over original D and has the best of those three on the GOES referee (0.544). F is worse on the 52 than B/Dw because the water channel labels the brightest tops as cloud, which conflicts with Hades’s smoke-column call. Aw is a small lift over A but still paints the column as cloud. **No new head, including F, independently beats v5/v6/v7 (0.865 / 0.864) on the 52.** The portable runner was therefore still not updated. Nobody fully labels the brightest turret tops as smoke; the water indices say those tops are the water-rich part.

New artifacts: `v8/src/bakeoff_water.py`, `v8/src/warp_b18.py`, `v8/b11/*.b11.tif`, `v8/b18/*.b18.tif`, `v8/masks/*.water_label.tif`, `v8/head_state_{Aw,Bw,Dw,F,Cw,Ew}.pt`, `v8/water_stats.json`, `v8/bakeoff_water_metrics.json`, figure `v8/figures/bakeoff_track09_plume_water.png` (true colour | 1.6/2.2 water channel | v5 | v7 | Bw | Dw | F | Aw, same track 09 cols 2500–3900 crop, labels on the panels). Nothing was committed. Nobody was contacted. CPU only. 26-691-00 was not touched.
