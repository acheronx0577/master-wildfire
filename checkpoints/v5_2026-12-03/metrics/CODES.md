# v3 raster codes (class5_v3.tif, uint8; no model training)
10 LAND | 11 LAND/burn scar | 15 WATER | 20 FIRE (frozen = v0 FIRE pixels) | 30 SMOKE | 40 CLOUD | 0 UNCERTAIN (unresolved) | 255 NoData
class5_v3_filled.tif: same but UNCERTAIN pixels take nearest confident non-fire class. uncertain.tif: 1 uncertain, 0 not, 255 NoData.
pyrocu.tif: 1 = CLOUD pixel within 60 px of FIRE (pyrocumulus/pyroCb candidate; cold+bright), 0 else, 255 NoData.
Thresholds: v3lib.py P3 (tuned by eye on TRAIN tracks; water also checked against JRC GSW on train tracks). Held-out 05/09/13/18 never used for tuning/voting.
