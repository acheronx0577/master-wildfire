# v6 = v5 + three targeted fixes (2026-12-03). NOT committed.
FIRE is v0 (asserted pixel-identical on all 19 tracks, every candidate). Five layers unchanged (LAND with burn sub-code 11, WATER, FIRE, SMOKE, CLOUD). SIT-FUSE frozen encoder + v4 head untouched; v6 is only a blend rule. CPU only. 26-691-00 not touched.

## What caused the two weak spots (measured before fixing)
1. **Track 18 smoke over-call**: 25.5% of the track is pixels where v0 says LAND and the v4 head says SMOKE (conf median 0.87), median 2,400 px from any fire. On referee-clear points that group is 508 land / 0 smoke on track 18. Distance to fire or to v0 smoke does NOT separate them (smoke-referee points of the same group on tracks 09/10/11 are just as far). The common factor is the sun: track 18 SZA = 71 deg; the v3 blue-haze seeds the head learned from over-call at low sun (already noted in v4_plan/STEP5_track18.md). v5 uses v4 unchanged outside the plume, so it inherits the over-call (v5 47.6% smoke vs v0 23.5%).
2. **Track 13 land rings**: not mixed pixels and not the burn fallback. v5 measures its 30 px "edge band" from every non-plume pixel, including the holes that clouds punch in the plume, so v4's land is let through in a 30 px halo around each cloud. Uniform-width halos in the figure confirm it.

## Fixes
- **Ring fix**: edge band measured from the plume exterior; v0/v4 CLOUD (dilated 2 px) counts as plume interior.
- **Low-sun gate**: if SZA >= 60 deg, v4-only SMOKE (v0 says LAND, outside plume) needs conf >= 0.95 else LAND.
- **Plume clean-up (tier 2)**: inside the plume, v4 LAND/BURN/WATER replaces v0 SMOKE when conf >= C2 (anywhere in the plume, not just the 30 px edge).
Candidates declared before looking at held-out: v6a = ring fix + gate; v6b = v6a + C2 0.90; v6c = v6a + C2 0.70.
**Selection**: only validation tracks 03, 10, 16 (head early-stopping tracks, not fitted). Rule = best val balanced referee recall with val smoke recall >= v5 - 0.005. That rule picked **v6c** (val balanced 0.791 vs v5 0.749). Then held-out + Hades's 52 labels were scored once: **v6c fails Hades's constraint** (52-label accuracy 0.808, smoke recall 0.682). So the shipped **v6 = v6b**, the conservative candidate. Note this honestly: choosing v6b over v6c used Hades's constraint (an evaluation set), not validation alone. No parameter was tuned on held-out; the grid was run on validation only.

## v5 vs v6 (held-out 05, 09, 13, 18; v6 = v6b)
| metric | v5 | v6 (v6b) | v6a | v6c (fails 52-label) |
|---|---|---|---|---|
| referee LAND recall (pooled) | .7245 | **.7464** | .7301 | .7712 |
| referee SMOKE recall | .8644 | **.8647** | .8647 | .8590 |
| referee balanced | .7945 | **.8055** | .7974 | .8151 |
| Hades 52-label accuracy | .885 (46/52) | **.885 (46/52)** | .885 | .808 (42/52) |
| Hades smoke recall | .864 (19/22) | **.864 (19/22)** | .864 | .682 (15/22) |
| track 18 smoke share % (v0 23.5) | 47.59 | **30.80** | 30.80 | 30.80 |
| track 18 referee LAND recall (v0 .488) | .382 | **.504** | .504 | .504 |
| track 13 ring pixels | 11,756 | **5,572** | 3,028 | 9,734 |
| track 13 referee LAND recall | .097 | **.189** | .065 | .369 |
| FIRE identical to v0, all 19 tracks | yes | **yes** | yes | yes |
Validation (03,10,16) pooled balanced: v5 .749, v6a .751, v6b .774, v6c .791 (smoke .837/.839/.839/.834).
Per held-out track referee LAND recall v5 -> v6b: t05 .885 -> .887, t09 .751 -> .761, t13 .097 -> .189, t18 .382 -> .504. Smoke recall t09 .965 -> .965, t13 .638 -> .638.
Ring metric = LAND/BURN pixels where v0 says SMOKE, within 35 px of CLOUD, in a land component <=20 px thick that touches CLOUD (v4's own value on track 13 is 6,568: real thin land is counted too, so read it as a relative number).
Referee = GOES-18 ADP/HMS agreement, LAND_ref trust low-medium (v4_plan/referee_trust.md); Hades's labels favour v0 by construction.

## Honest limits
- Track 18 smoke is 30.8%, not 23.5%: the gate stops v4-only smoke below 0.95 conf but the rest of the over-call (v0 smoke that v4 agrees with) is untouched; no independent smoke reference exists for 18 (referee smoke points = 0).
- The SZA gate is only evidenced by one validation track (16) plus the in-sample low-sun tracks; on validation it is free (no smoke-referee points there) rather than proven. If you prefer no SZA-conditioned rule, v6b without the gate keeps all other gains (track 18 stays at 47.6%).
- v6b's cleaned-up land blobs on track 13 are supported by the referee (+9 pts land recall), not by an independent visual check; the true colour there is heavy smoke and cloud.
- v6a is the zero-trade-off option (>= v5 everywhere, smaller gains); v6c gives the most referee land (.771) but costs 4 of Hades's smoke labels. Frontier: C2 0.95/0.90/0.70 -> val land .684/.707/.745 at val smoke .839/.839/.834.
- v6a lowers track 13 referee land recall (.097 -> .065) because the halos it removes happened to cover a few clear points.

## Files
`metrics_v6.json`, `v6_params.json`, `tracks/<stem>/<stem>.class5_{v5,v6a,v6b,v6c,v6}.tif` (v6 = v6b), `figures/v0_v5_v6_track{13,18}.png`, `figures/v0_v5_v6_track13_zoom_rings.png`, `src/{v6lib,build_v6,figs_v6}.py`. Portable: `v4/portable/blend_v6.py`, `tests/blend_v6_test.py`, `tests/blend_v6_output.txt`.
## Portable runner test (CPU)
`tests/blend_v6_test.py --real 09 13 18`: predict.py (CPU) -> blend_v6 vs the pipeline v6 map = 0 class mismatches on 4,813,200 / 1,018,933 / 1,164,879 px, fire px 36,418 / 15,525 / 1,165 = v0. Synthetic checks (no halo at cloud hole, tier-2 cleans, gate on/off by SZA, fire/nodata frozen) all PASS. `tests/parity_test.py` re-run: ALL PASS.
