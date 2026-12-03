# v4 head (CPU) — results, 2026-12-03

**What it is:** a small MLP head (23 -> 64 -> 64 -> 5, 3-seed ensemble) on the frozen SIT-FUSE embedding (pca8) + MASTER band features (1.6/1.9/2.2 um, 8.65/11/12 um BT, derived dT/NDWI/NBR/texture). Classes: LAND, WATER, SMOKE, CLOUD, BURN. FIRE is not a head class: copied from v0 (asserted identical on all 19 tracks).
**Labels (15 training tracks only):** v3 physics seeds (<=25k px/class/track) + GOES-18/HMS referee points (LAND_ref, SMOKE_ref, weight 8). **Early stopping:** val tracks 03,10,16 (not held-out), patience 6; fit on the other 12. Seeds 0,1,2 stopped at epochs 24/10/13. Held-out 05/09/13/18 never loaded in training.
**Label support (train px):** LAND 14.2M, SMOKE 13.0M, CLOUD 2.6M, BURN 0.48M (physics only), WATER 16k (physics only, 0 on 7 of 15 tracks). Independent (GOES/HMS) support exists only for LAND and SMOKE (261k / 33k pts). **WATER, CLOUD, BURN have no independent labels** -> scored only by eye/JRC; weak.
**Files:** tracks/<s>/<s>.class5_v4.tif (argmax, full coverage; codes 10/11/15/20/30/40/255), .class5_v4_strict.tif (conf<0.6 -> 0), .v4_conf.tif, .class5_v4_table.tif (relabel-table version); cluster_relabel_v4.json/.csv (per-heir_id majority, TRAIN only, 516 clusters, 289 uncertain), v4_context.yaml (SIT-FUSE-style context lists), v4_head.pt, train_log_v4.json, heldout_metrics_v4.json, figures/.

## Held-out GOES/HMS referee (pooled 05,09,13,18; LAND n=56,651, SMOKE n=7,374)
| map | LAND recall | SMOKE recall | balanced |
|---|---|---|---|
| v0 | 0.654 | 0.780 | 0.717 |
| v2_filled | 0.654 | 0.755 | 0.705 |
| v3_filled | 0.576 | 0.834 | 0.705 |
| **v4 head** | 0.821 | 0.804 | **0.812** |
| v4 strict (conf>=0.6) | 0.785 | 0.745 | 0.765 |
| v4 cluster table | 0.727 | 0.447 | 0.587 |
Per track LAND recall v0/v3/v4: t05 .78/.66/.93; t09 .69/.68/.85; t13 .02/.01/.49; t18 .49/.15/.38 (v4 beats v3 but not v0 on 18). Track 18 has no SMOKE_ref points.
## Hades's 52 labels (track 09; 50 without disputed): accuracy
v0 1.00, v2_filled 0.94, v3_filled 0.85, **v4 0.73** (smoke recall 0.50, land 0.86, cloud 1.0), strict 0.69, table 0.62. (Labels were confirmed against v0 guesses, so v0 favoured; but v4 still misses half of his smoke points — real regression on human labels.)
## Pixel shares held-out (% valid) LAND/BURN/SMOKE/CLOUD
t05 v0 49.7/.5/48.0/1.2 | v3 41.4/1.4/49.0/7.5 | v4 65.4/2.0/25.1/6.7
t09 v0 49.8/.1/47.5/1.9 | v3 44.4/1.3/47.2/6.2 | v4 61.0/2.0/30.1/5.7
t13 v0 15.6/.05/79.3/3.6 | v3 14.0/1.5/68.7/14.2 | v4 37.1/1.9/46.8/12.6
t18 v0 76.3/.01/23.5/.03 | v3 20.5/3.8/75.2/.4 | v4 41.5/**10.3**/47.6/.5
Track 18: v4 halves v3's smoke over-call (75%->48%) but is still above v0, and calls 10% BURN, which is not credible (the true colour is smoke/cloud covered) -> still the weakest spot.
## Verdict
Better than v0/v2/v3 on the independent referee (+0.095 balanced over v0) but worse on Hades's human labels, shrinks smoke a lot (maybe too much: t09 47%->30%), and burn/track 18 is wrong. Not ready to replace v0. Cluster-table (pure SIT-FUSE relabel) version is much weaker (clusters are mixed), so a per-pixel head is needed for the gain.
