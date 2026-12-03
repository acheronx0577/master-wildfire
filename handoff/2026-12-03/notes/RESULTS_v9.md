# v9 — plume connectivity (3 Dec 2026, ~10:35 AM PT)

Hades (10:26 AM PT) overrides earlier water/GOES label rules: the big white column over the fire, **including the brightest turret tops, is SMOKE**. 10:32 AM add-on: see-through test at 2.2 µm and 3.9 µm (diagnostic; does not relabel a fire-connected component as cloud). Nothing committed. CPU only. 26-691-00 not touched. Nobody contacted.

## Rule
Plume pixels = (r65 ≥ 0.20) OR physics smoke OR physics cloud, valid, not fire. 8-connected components. Seed = v0 fire dilated **40 px** UNION physics smoke. A component that touches the seed, or whose gap to the growing smoke region is **< N = 20 px**, is SMOKE in full (water-rich tops included). **N = 20 px (~1 km at 50 m)** was taken from the data: hairline near-misses to the fire-connected plume on track 09 are 2–15 px; clearly isolated bright bodies sit tens of px away (detached distance-to-plume p50 = 39). Remaining plume components with a gap ≥ 20 px are CLOUD. Physics LAND and v0 BURN fill the rest. FIRE is always v0.

Official **v9 = the direct rule** (`v9_rule`). A 23-d head trained like B on these labels (`v9_train`) and Bw post-processed with the same rule (`v9_post`) were scored and lost on the 52 and/or left a little cloud on the bright column.

## Scores (official v9 = rule)

| | 52 acc | 52 smoke recall | cloud acc on the 8 cloud clicks | t09 bright column (r65≥0.4, cols 2500–3900) smoke / cloud | t13 crop smoke / cloud | referee 05/13/18 balanced | fire = v0 |
|---|---|---|---|---|---|---|---|
| v5 | 0.865 | 0.864 (19/22) | (v5 still paints the column as cloud) | 33.2 / 65.9 | 74.1 / 15.9 (historical) | 0.672 | yes |
| **v9 rule** | **0.712** | **0.773 (17/22)** | **0.000 (0/8)** | **99.8 / 0.0** (0.2 is v0 fire) | **94.4 / 0.0** (bright 100 / 0) | 0.531 | yes |
| v9 train | 0.615 | 0.591 (13/22) | 0.000 | 99.2 / 0.6 | — | — | yes |
| v9 post | 0.654 | 0.773 (17/22) | 0.000 | 99.8 / 0.0 | — | — | yes |

The 8 earlier CLOUD clicks all sit on the fire-connected column. Under Hades’s 10:26 call they are smoke, so v9 predicts SMOKE there and cloud accuracy on those 8 is zero — expected, not a connectivity miss. Five of 52 clicks are unlabeled by the rule (r65 < 0.20 and not physics smoke). Referee balanced drops vs v5 because the GOES referee still treats the column as cloud.

## See-through test (diagnostic)
For vis-bright pixels: **pass** = (MWIR fire shine-through: BT39 ≥ 320 K and BT39−BT11 ≥ 15 K) OR (r221 ≤ 0.20, i.e. surface-like / not a SWIR-bright top, AND local 21 px correlation of B22 or its gradient with same-track or cross-track clear-sky B22 ≥ 0.25). Cross-track clear B22 covers 54.9% of track 09 (other 26-681-00 tracks with r65 ≤ 0.15 and physics land). Thresholds were not fit on the 52.

**Bright column (track 09, r65≥0.4, cols 2500–3900): 32.5% pass.** Split: body r65 0.40–0.55, 47.3% pass (75.6% SWIR-transparent, r221 p50 = 0.131, near land p50 0.083); mid 0.55–0.70, 11.5%; turret tops r65≥0.70, **8.9% pass** (8.8% MWIR, 0.1% SWIR-transparent, r221 p50 = 0.64). Near-fire bright: 77.3% pass (76.1% MWIR). Near burn scar: 76.5%. The B22 panel shows terrain ridges under the thinner plume and an opaque, SWIR-bright core at the turret tops — those cores are still SMOKE in v9 because they are fire-connected. See-through alone on the 52: 8/22 smoke clicks pass; all 8 earlier cloud clicks fail (they are the opaque tops).

## Figures (viewed)
- `v9/figures/v9_track09_plume.png` — true colour | v5 | v9. The whole billowing column, turret tops included, is tan smoke in v9; v5 still paints large white cloud on those tops.
- `v9/figures/v9_track13_crop.png` — true colour | v5 | v9. v5 has white cloud holes and green land patches in the mass; v9 is almost entirely smoke.
- `v9/figures/v9_track09_truecolour_B22_v9.png` — true colour | B22 2.21 µm | v9.

Panel labels are on the panels. Fire is identical to v0 on all 19 tracks.
