# Zero-shot CLIP / CLIPSeg on MASTER track 09 (flight 26-681-00)

No fine-tuning and no task-specific training labels. CPU only. Fire is not a predicted class (true colour only). Nothing was committed. Flight 26-691-00 was not touched.

True-colour RGB uses the same recipe as the v5–v7 figures: MASTER reflectance at 0.65 / 0.54 / 0.46 µm, stretched 0–0.4. Labels are the 52 clicks in `labeler/hades_labels_1126pm.json` (schema v1; no v2 export from Hades was on disk). All 52 are on track 09: 22 smoke, 17 land, 8 cloud, 5 burn scar.

Models: open_clip ViT-B/32 (openai / quickgelu) at 32×32 and 64×64 patches (50% overlap, upsampled to 224, three prompt phrasings averaged per class, covering-patch mean probabilities, then a 32+64 ensemble). CLIPSeg is CIDAS/clipseg-rd64-refined on 352 px tiles with 176 px stride, same prompts, softmax over the five classes.

## 52-click scores (Hades labels as truth)

| variant | accuracy | correct | smoke recall | smoke TP | notes |
|---|---:|---:|---:|---:|---|
| clip32 | 0.077 | 4/52 | 0.045 | 1/22 | blocky; often calls plume WATER or CLOUD |
| clip64 | 0.135 | 7/52 | 0.091 | 2/22 | white column mostly CLOUD |
| clip_combined | 0.154 | 8/52 | 0.091 | 2/22 | CLIP-patch ensemble (reported map) |
| clipseg | 0.365 | 19/52 | 0.000 | 0/22 | white column is 100% CLOUD; 0 smoke TP |
| v5 | 0.865 | 45/52 | 0.864 | 19/22 | baseline (not zero-shot) |
| v6 | 0.865 | 45/52 | 0.864 | 19/22 | baseline (not zero-shot) |
| v7 | 0.865 | 45/52 | 0.864 | 19/22 | baseline (not zero-shot) |

v5, v6 and v7 each score **0.865 accuracy (45/52)** and **0.864 smoke recall (19/22)** on these clicks, not 0.885. 0.885 would be 46/52; the measured class maps are 45/52. All three versions miss the same 3 smoke clicks (calling them cloud) plus 4 burn-scar errors.

Zero-shot is far worse. The CLIP-patch ensemble is at 0.154 accuracy (8/52) and 0.091 smoke recall (2/22). CLIPSeg is at 0.365 accuracy (19/52) only because it gets all 8 cloud clicks and 11 of 17 land clicks right; **smoke recall is 0** (0/22).

## Big white plume (cols 2500–3900, full height 0–900)

The feedback figure and `RESULTS_v7.md` use this window at full swath height. Bright/white plume pixels are defined as valid, non-fire, r65 ≥ 0.4 — the same cut as the labeler “big-white-column” suggestions. Those pixels occupy **rows 1–600** (not the dark terrain along the bottom). n = 252,289.

| variant | n white px | smoke share | cloud share | other |
|---|---:|---:|---:|---:|
| clip32 | 252289 | 0.076 | 0.356 | 0.569 |
| clip64 | 252289 | 0.282 | 0.710 | 0.008 |
| clip_combined | 252289 | 0.193 | 0.758 | 0.049 |
| clipseg | 252289 | 0.000 | 1.000 | 0.000 |
| v5 | 252289 | 0.332 | 0.658 | 0.010 |
| v6 | 252289 | 0.338 | 0.658 | 0.004 |
| v7 | 252289 | 0.286 | 0.712 | 0.003 |

**Plume verdict:** CLIP-patch (ensemble) calls the bright white column mostly **cloud** (75.8% cloud / 19.3% smoke). CLIPSeg calls it **entirely cloud** (100% of r65≥0.4 pixels). That is the same failure mode as v5–v7 (which call 66–71% of those pixels cloud) and as the published cloud-mask literature, but more extreme: CLIPSeg has essentially no smoke anywhere on the track (1,770 smoke pixels out of ~4.8 million).

## Per-point table (Hades vs CLIP-patch ensemble vs CLIPSeg)

| id | row | col | Hades | CLIP-patch | CLIPSeg | v5 |
|---|---:|---:|---|---|---|---|
| t09-0046 | 113 | 584 | LAND | SMOKE | LAND | LAND |
| t09-0025 | 116 | 4500 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0026 | 126 | 4702 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0007 | 137 | 3541 | CLOUD | CLOUD | CLOUD | CLOUD |
| t09-0028 | 140 | 3860 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0029 | 142 | 3044 | SMOKE | CLOUD | CLOUD | CLOUD |
| t09-0051 | 156 | 4082 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0052 | 178 | 3189 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0048 | 179 | 3685 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0002 | 188 | 3441 | CLOUD | SMOKE | CLOUD | CLOUD |
| t09-0036 | 20 | 5221 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0018 | 203 | 1267 | LAND | BURN | LAND | LAND |
| t09-0050 | 220 | 2120 | BURN | SMOKE | CLOUD | LAND |
| t09-0004 | 227 | 3021 | CLOUD | CLOUD | CLOUD | CLOUD |
| t09-0006 | 244 | 2799 | CLOUD | CLOUD | CLOUD | CLOUD |
| t09-0031 | 250 | 2693 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0035 | 257 | 3294 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0020 | 259 | 1278 | LAND | SMOKE | LAND | LAND |
| t09-0005 | 272 | 2751 | CLOUD | CLOUD | CLOUD | CLOUD |
| t09-0032 | 28 | 4771 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0027 | 293 | 5093 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0043 | 311 | 4266 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0003 | 332 | 3044 | CLOUD | CLOUD | CLOUD | CLOUD |
| t09-0039 | 334 | 1939 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0011 | 340 | 1816 | BURN | SMOKE | CLOUD | SMOKE |
| t09-0034 | 350 | 3704 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0001 | 359 | 3018 | CLOUD | CLOUD | CLOUD | CLOUD |
| t09-0012 | 381 | 1682 | BURN | CLOUD | WATER | BURN |
| t09-0038 | 387 | 2652 | SMOKE | SMOKE | CLOUD | CLOUD |
| t09-0017 | 399 | 1324 | LAND | SMOKE | LAND | LAND |
| t09-0008 | 407 | 2617 | CLOUD | SMOKE | CLOUD | CLOUD |
| t09-0010 | 428 | 1587 | BURN | CLOUD | CLOUD | SMOKE |
| t09-0016 | 468 | 621 | LAND | SMOKE | LAND | LAND |
| t09-0033 | 481 | 3870 | SMOKE | CLOUD | CLOUD | CLOUD |
| t09-0030 | 484 | 3227 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0009 | 503 | 2317 | BURN | SMOKE | CLOUD | SMOKE |
| t09-0040 | 574 | 4452 | SMOKE | CLOUD | CLOUD | SMOKE |
| t09-0049 | 583 | 3628 | SMOKE | SMOKE | CLOUD | SMOKE |
| t09-0013 | 610 | 3116 | LAND | CLOUD | WATER | LAND |
| t09-0015 | 662 | 484 | LAND | CLOUD | LAND | LAND |
| t09-0022 | 718 | 1694 | LAND | CLOUD | LAND | LAND |
| t09-0041 | 737 | 4954 | SMOKE | CLOUD | WATER | SMOKE |
| t09-0023 | 782 | 629 | LAND | CLOUD | LAND | LAND |
| t09-0037 | 808 | 874 | LAND | BURN | LAND | LAND |
| t09-0044 | 823 | 3966 | LAND | SMOKE | CLOUD | LAND |
| t09-0042 | 839 | 4370 | LAND | CLOUD | CLOUD | LAND |
| t09-0014 | 854 | 2095 | LAND | CLOUD | WATER | LAND |
| t09-0047 | 860 | 1878 | LAND | CLOUD | CLOUD | LAND |
| t09-0021 | 886 | 93 | LAND | CLOUD | WATER | LAND |
| t09-0045 | 890 | 5297 | SMOKE | CLOUD | WATER | SMOKE |
| t09-0019 | 898 | 1617 | LAND | CLOUD | LAND | LAND |
| t09-0024 | 93 | 1434 | LAND | SMOKE | LAND | LAND |

## Practical limits

- CLIP and CLIPSeg were trained on ground-level and web photos, not 50 m nadir MASTER imagery.
- True colour only (no SWIR or thermal), so dense white smoke and cloud are close in RGB.
- 32 px patches are 1.6 km on a side and 64 px are 3.2 km. Both are coarse versus thin filaments and small versus the ~70 km plume. Upsampling 32 px to 224 is a 7× stretch; the 32 px map is visibly blocky with tiling seams.
- CLIPSeg tiles are 352 px (17.6 km) on a side, so one tile often mixes land, smoke and cloud. The decoder was trained at 352 px on internet photos. It also labelled much of the dark terrain as WATER.
- Prompt phrasing still matters even after averaging three prompts per class. CLIP-32 assigned large areas of the plume to WATER, which is a domain confusion, not a river.
- The 52 clicks are all on track 09 and are a held-out check, not a dense mask. 20 of 52 fall in the cols 2500–3900 crop; scores use all 52.

Figure: `/workspace/master-fire/zeroshot/track09_zeroshot_vs_clicks.png`
