# v9c labels + small CPU U-Net (flight 26-681-00 only)

Built 3 Dec 2026 after Hades's 10:55 AM PT notes on official v9b:

- `/workspace/master-fire/feedback/hades_v9b_cloud_incomplete.png` — the cyan CLOUD outline around the bright white puff in the **lower-right** of the track 09 crop (`v9b_track09_plume.png`, cols 2500–3900) was too tight and jagged. The white puff and its soft wispy halo extend beyond the line (left/upper-left lobe around the brightest core, lower edge between cyan and magenta, notches/holes inside).
- `/workspace/master-fire/feedback/hades_v9b_unsure_incomplete.png` — the same problem on a **magenta UNSURE** patch: jagged, holes, haze outside the outline. This is the **bottom-left veil of the same track 09 crop** (v9b component bbox rows 707–898, cols 2739–2963), not a different track.

Hades also said the end goal is a **model** that can mask this in very fine detail. Fire stays v0. No commit. CPU only; no GPU was rented.

Two products:

1. **v9c grow labels** — region-grow + close + hole-fill of existing v9b CLOUD and UNSURE components, used as clean training labels. Applied to all 19 tracks, scoped to those detached components, with a gap so they do not connect into the fire-connected smoke column.
2. **Tiny U-Net** — trained on v9c labels from the training tracks only (05/09/13/18 held out; 03/10/16 validation). Inference on held-out track 09 uses **no post-hoc grow**. Fire is stamped from v0.

## v9c grow rules (training labels)

Start from official v9b. **Dense core** = (v9b == SMOKE) AND (r65 ≥ 0.40). **Main column** = 8-connected v9b SMOKE components that touch the dense core or v0 fire. A 6 px gap around the main column, plus fire and the dense core, is forbidden.

For each existing v9b CLOUD (area ≥ 50) or UNSURE (area ≥ 200) component:

- Local clear-ground background `bg` = p25 of r65 on LAND in a ring 25–80 px (cloud) or 20–80 px (unsure) around the component.
- Candidates: pixels within `max_dist` of the seed, r65 ≥ min(max(bg + margin, thresh_min), thresh_max), not forbidden.
- Cloud: margin 0.030, thresh in [0.175, 0.190], max_dist 18 px, close radius 3.
- Unsure: margin 0.025, thresh in [0.105, 0.125], max_dist 48 px, close radius 5; LAND must also exceed thresh + 0.012 (unlabeled uses thresh alone).
- Then morphological close + hole fill, clipped so closing cannot jump the gap and attach the main column.
- Where grown cloud overlaps unsure (the haze directly under the puff), **CLOUD wins**. The separate bottom-left veil stays UNSURE.

Cuts were read off the two track-09 patches, then applied to every detached v9b CLOUD/UNSURE component. They were not fit on the 52 clicks. Fire is pixel-identical to v0. The dense column and turret tops stay SMOKE. Track 09 bright column (r65 ≥ 0.40, cols 2500–3900): **0 pixels changed**.

### Pixel counts (v9b → v9c)

| transition | track 09 crop (cols 2500–3900) | all 19 tracks |
|------------|-------------------------------:|--------------:|
| unlabeled (0) → CLOUD (40) | 44 | 331,803 |
| unlabeled (0) → UNSURE (45) | 13,322 | 134,867 |
| LAND (10) → CLOUD (40) | 10,629 | 313,308 |
| LAND (10) → UNSURE (45) | 19,753 | 778,093 |
| UNSURE (45) → CLOUD (40) | 1,977 | 247,764 |
| any change | 45,725 | (sum of the above) |

No other transitions. Main-column pixels changed: 0 on every track.

### 52-click scores (v9c labels, diagnostic only)

v9c is a label-cleanup, not a claimed 52 win. The 8 cloud clicks still sit on the fire-connected column, so cloud accuracy on those 8 stays 0/8.

| | acc | smoke recall | cloud acc on 8 | t09 bright column |
|--|----:|-------------:|---------------:|-------------------|
| v9b | 0.712 | 0.773 (17/22) | 0/8 | 99.8% smoke / 0% cloud / 0.2% fire |
| v9c labels | 0.692 | 0.773 (17/22) | 0/8 | 99.8% smoke / 0% cloud / 0.2% fire |

One click moved: LAND r=823, c=3966 (just outside the crop) was LAND in v9b and is CLOUD in v9c.

### Label figures (viewed)

- `figures/v9c_track09_puff_zoom.png` and `figures/v9c_track09_puff_v9b_vs_v9c.png` — the cyan outline now covers the bright core, the left/upper-left lobe, the lower edge of the puff (CLOUD took the overlapping unsure), and filled interior notches. A gap to the main column is kept. Soft gray haze well to the right of the puff is *not* swallowed (an earlier unbounded grow did, and was rejected).
- `figures/v9c_track09_veil_zoom.png` and `figures/v9c_track09_veil_v9b_vs_v9c.png` — holes in the bottom-left veil are filled and the outline is smoother and larger. A faint rightward haze tail is still slightly short of Hades's full wash; going much lower in r65 started eating dark land.
- `figures/v9c_track09_plume.png` — true colour \| v9b \| v9c of the crop; column and turret tops stay smoke.

Maps: `tracks/{stem}.class5_v9c.tif`, `tracks/{stem}.v9c_unsure_flag.tif`, `diffs/{stem}.v9c_change.tif` (1 = new cloud, 2 = new unsure, 3 = unsure→cloud). Class 45 and the flag layer are documented the same way as in v9b.

## Tiny U-Net (held-out model)

**Split:** train 01, 02, 04, 06, 07, 08, 11, 12, 14, 15, 17, 19. Val 03, 10, 16. **Held out (never trained on, no grow at inference): 05, 09, 13, 18.**

**Input (29 channels, full 50 m grid):** the cached 23-d stack (key vis / SWIR / BT / derived + pca8) plus the 6 v8 water-content features. Full 50-band MASTER cubes were not pre-cached; warping them on this 1-CPU / 15 GB box would have dominated the budget.

**Model:** 2-pool U-Net, base 16 channels, 121,224 parameters. Patch 128×128, batch 4, AdamW 1.2e-3, weighted CE + Dice on smoke/cloud/unsure. 16 epochs × 200 steps. Best val at epoch 11 (val 1.237). **Train time: 6.0 minutes (361 s) on 1 CPU.** Inference ~2.5 minutes for all 19 tracks. Fire is forced on from v0 and is never invented (argmax over the other classes, then stamp). No post-hoc region-grow, close, or hole-fill on held-out tracks.

Maps: `model/{stem}.class5_v9c_unet.tif`, `model/unet_best.pt`, `model/unet_metrics.json`.

### Scores on held-out track 09 (U-Net)

| | acc | smoke recall | cloud acc on 8 | t09 bright column |
|--|----:|-------------:|---------------:|-------------------|
| v9b | 0.712 | 0.773 (17/22) | 0/8 | 99.8% smoke / 0% cloud / 0.2% fire |
| U-Net | 0.596 | 0.727 (16/22) | 0/8 | 99.8% smoke / 0% cloud / 0.2% fire |

Bright-column pixels changed vs v9b: **0**. Fire identical to v0 on all 19 tracks. The 8 official cloud clicks stay SMOKE (they sit on the fire-connected column; that is consistent with the 10:26 AM call). Crop class share shifts vs v9b: LAND 35.2% → 20.9%, UNSURE 2.5% → 17.7%, CLOUD 1.8% → 6.9%, SMOKE 53.2% → 54.0%. The model over-calls UNSURE on dark land.

### Edge quality on the two 10:55 AM patches (viewed; held-out 09)

The U-Net does **not** yet meet the visual bar Hades set.

- **Puff** (`figures/v9c_unet_track09_puff_zoom.png`, `figures/v9c_unet_track09_puff_compare.png`): the bright core is marked CLOUD, but the outline is still tight and jagged. The left/upper-left lobe and much of the soft halo sit outside the cyan line or are painted fragmented UNSURE. The lower edge is only partly taken. Many small cyan/magenta islands are sprinkled through the surrounding haze. The v9c *label* outline hugs the puff; the model does not.
- **Veil** (`figures/v9c_unet_track09_veil_zoom.png`, `figures/v9c_unet_track09_veil_compare.png`): the mask is holed and broken into many blobs, and magenta is over-predicted on ordinary dark terrain. It does not hug the coherent haze the way the v9c labels do.
- **Column** (`figures/v9c_unet_track09_plume.png`): the dense bright column and turret tops stay tan smoke (99.8%, 0 bright pixels changed). Faint margins of the plume are sometimes tagged UNSURE or CLOUD.

`figures/v9c_unet_track09_plume.png` is true colour \| v9b \| U-Net, with the model's outlines on the true-colour panel.

## GPU

A GPU is needed for the model Hades asked for — a deeper full-resolution U-Net (or equivalent) on the 50 MASTER bands plus derived SWIR/water/BT/pca8, larger tiles, and enough training to produce smooth, hole-free, edge-following masks on held-out tracks without post-hoc growing. This box is 1 CPU / 15 GB and has no GPU; none was rented. The 121k-parameter CPU net is a first attempt, not that model.
