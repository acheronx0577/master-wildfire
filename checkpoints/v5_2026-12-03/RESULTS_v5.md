# v5 blend + portable package (2026-12-03)
**Honest label choice:** track 09 stays HELD-OUT. Hades's 52 labels are used ONLY as evaluation (not for training or tuning). Moving 09 into training would have left no held-out track with his labels. Blend parameters were tuned on the 15 training tracks against the GOES/HMS referee only.
**v5** = v0 smoke inside the plume (plume = v0 smoke components within 80 px of a v0 fire pixel; v4 CLOUD kept as pyroCu), v4 head outside and for edge clean-up (<=30 px from plume edge, conf>=0.7); BURN kept only if v4 and v3 agree and conf>=0.8. v5 edge band E<=30 was declared before looking at held-out; **v5b** = unconstrained train-referee optimum (E=120 -> nearly v4 everywhere). FIRE pixel-identical to v0 on all 19 tracks (asserted per blend).
## Held-out referee (pooled)
| map | LAND rec | SMOKE rec | balanced | Hades 52 acc | Hades smoke recall |
|---|---|---|---|---|---|
| v0 | .654 | .780 | .717 | 1.00 | 1.00 |
| v3_filled | .576 | .834 | .705 | .846 | .864 |
| v4 | .821 | .804 | .812 | .731 | .500 |
| **v5** | .725 | .864 | .794 | .885 | .864 |
| v5b | .818 | .821 | .819 | .788 | .636 |
Hades-label scores favour v0 by construction (labels confirmed against v0 guesses). Per-track LAND recall (v0/v4/v5): t05 .78/.93/-, t09 .69/.85/.75, t13 .02/.49/.10, t18 .49/.38/.38.
## Pixel shares % held-out (LAND/BURN/SMOKE/CLOUD)
t05 v0 49.7/.5/48.0/1.2 v4 65.4/2.0/25.1/6.7 v5 54.1/1.1/37.3/6.7
t09 v0 49.8/.1/47.5/1.9 v4 61.0/2.0/30.1/5.7 v5 50.3/1.2/41.7/5.7
t13 v0 15.6/.05/79.3/3.6 v4 37.1/1.9/46.8/12.6 v5 17.2/1.3/67.4/12.6
t18 v0 76.3/.01/23.5/.03 v4 41.5/10.3/47.6/.5 v5 48.1/3.8/47.6/.5
Track 18: burn false positives cut 10.3% -> 3.8% (agreement rule; no independent burn labels exist, judged by eye only). Smoke over-call on 18 NOT fixed (47.6% vs v0 23.5%; v0 itself looks too clear in the true colour). Visible artifact: thin land rings around cloud edges on track 13.
Figures: figures/v0_v3_v4_v5_track{09,13,18}.png. Portable package: portable/ (README, parity outputs).
