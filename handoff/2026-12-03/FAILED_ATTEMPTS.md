# What we tried that failed (or was only partly right)

This is the honest failure list for the MASTER Sand Creek (flight **26-681-00**) smoke/cloud work, written 3 December 2026 (America/Los_Angeles). Numbers come from files on disk (`vast_run_26-681-00/v8/RESULTS_v8.md`, `v9b/README.md`, `v9c/README.md`, `zeroshot/RESULTS.md`, `tomography/REPORT.md`, `v4_plan/FEASIBILITY_3D.md`, and the 3 Dec scoreboard at `figures/v9c_figures_validation/track09_scoreboard.txt`). It is meant to be read with `MASTER_PROJECT_SUMMARY.md`.

The official 52-click file is track 09 only: 22 SMOKE, 17 LAND, 8 CLOUD, 5 BURN, 0 WATER. After the 10:26 AM PT call that the fire-connected white column (turret tops included) is SMOKE, the 8 CLOUD clicks conflict with that call — they sit on the column. Click agreement and “column is smoke” therefore pull in opposite directions. A high click score is not, by itself, proof the method is working.

---

## 1. GOES / HMS as primary dense labels (bake-off A) — failed

**What we tried:** Use GOES-18 ACM/ADP smoke and cloud, intersected with NOAA HMS analyst polygons, warped to the 50 m MASTER grid, as the main training labels for a small 23-d head.

**What happened:** Candidate **A** scored **0.538** on the 52 clicks, with smoke recall only **3/22**. On the bright column it called **4.2% smoke / 95.5% cloud**. GOES ACM treats the convective white column as cloud, which is the opposite of the later human call.

A first, even worse, rule — “inside an HMS polygon = smoke” — painted **about 99% of every swath** as smoke. HMS polygons are coarse daily outlines, not 50 m truth (no parallax correction, conservative when cloud hides smoke, large within-polygon variation). The usable construction was **HMS ∩ ADP-smoke**, and even that still failed as a teacher for this plume. The raw GOES+HMS mask on the 52 was accuracy **0.404**, smoke recall **1/22**.

Tracks 13–19 also fall after the 11 Aug 20:10–23:30 UTC HMS window (about 10–94 minutes past the end), so HMS does not even cover the later tracks cleanly.

**Lesson:** HMS and GOES are useful diagnostics, not pixel labels and not an override of the column-is-smoke call.

---

## 2. Physics and water-content heads still called the column cloud — failed as a replacement

**What we tried:** A MASTER-only physics labeler (visible-bright + SWIR-dark = smoke; visible-bright + SWIR-bright + large 11 µm contrast = cloud), a temporal GOES assist (candidate B), and later 1.9 µm / water-content features (candidate F; 29-d head).

**What happened:** **B** was the best *independent* new head (**0.712** on the 52, smoke **13/22**) but still left the bright column at **46.6% smoke / 53.2% cloud**. **F** was worse on the clicks (**0.615**, smoke **8/22**) and still about half cloud on the column (**47.0 / 52.9**). No new head independently beat the earlier v5–v7 blend (**45/52 = 0.865**, smoke **19/22**) *on the 52*, because v5–v7 agree with the 8 cloud clicks — while only labelling **28.6–33.8%** of the bright column as smoke.

Water indices on the track 09 column are **mixed**, not a clean phase split: turret tops (r65 ≥ 0.70) are **89.4% water-rich** (r221 p50 = 0.64) and look like condensate; the moderately bright body is water-poor (dry smoke). Hook et al. 2001: the 1.9 µm index is mostly **vapour / height**, not droplet-versus-smoke. Hades’s later call still labels the whole fire-connected column SMOKE, including those water-rich tops.

**Lesson:** Physics and water channels are informative, but they do not, by themselves, implement “the fire-connected column is smoke.” That took the v9 connectivity rule.

---

## 3. Bake-off candidate E collapsed — failed

**What we tried:** Train the same small head on the union of GOES/HMS, physics, *and* the 52 clicks (candidate E), hoping the clicks would correct the dense masks.

**What happened:** Accuracy **0.192**, smoke recall **0/22**, bright column **0.0% smoke / 98.6% cloud**. The GOES cloud labels drowned the clicks. (Candidate C, 13-fold CV on the 52 alone, is not an independent win and is marked as such in the v8 write-up.)

**Lesson:** Mixing a large, biased dense teacher with a handful of clicks does not “fix” the teacher. The portable runner was left at the v5/v6/v7-era blend because no new head independently beat 0.865 on the 52.

---

## 4. Zero-shot CLIP / CLIPSeg — failed

**What we tried:** Off-the-shelf open-vocabulary models on true colour only, no fine-tuning, scored on the same 52 clicks and the bright column (`zeroshot/RESULTS.md`).

**What happened:**

| Model | 52 accuracy | Smoke recall | Bright column |
|-------|------------:|-------------:|---------------|
| CLIP-patch ensemble | **0.154 (8/52)** | 2/22 | 19.3% smoke / 75.8% cloud |
| CLIPSeg | **0.365 (19/52)** | **0/22** | **100% cloud** |

CLIPSeg’s click score is only less bad because it gets some land and the 8 cloud clicks. It calls the entire bright column cloud. These models were trained on ground-level web photos, not 50 m nadir MASTER, and they have no SWIR or thermal.

**Lesson:** Zero-shot RGB is not a shortcut around labelling this plume.

---

## 5. Stereo / tomography — not feasible

**What we tried:** Ask whether a 3-D / CT-style reconstruction of the plume was possible from this flight (`v4_plan/FEASIBILITY_3D.md`, `tomography/REPORT.md`).

**What happened:** **Not feasible.** MASTER is a single-view scanner. True CT needs many view angles at nearly the same time. No public multi-angle instrument product (AirMSPI, AirHARP-2 L1B, and so on) is on the box for 2026. **CPL** processed data are not public; only **quicklook PNG** images for 11 Aug were available. Stereo and TIR-height experiments do not change that verdict. A related imaging concept discussed as “Cepheus” is likely CloudCT; that does not change the geometry we actually have.

**Lesson:** Do not plan the model around a 3-D product we cannot build from this flight.

---

## 6. v9b outlines were too tight and holed — partly failed, then grown

**What we tried:** After v9 correctly took the fire-connected column as smoke, v9b marked the faint bottom-right puff as CLOUD and the bottom-left veil as UNSURE, using distance and brightness rules (puff: 0.18 ≤ r65 < 0.35, area ≥ 200, d_core ≥ 80, d_fire ≥ 200; veil: unlabeled, 0.12 ≤ r65 < 0.20, area ≥ 500, …). The bright column was left unchanged (99.8% smoke).

**What happened:** Hades reviewed the v9b track 09 figure and said the puff was cloud but **the pixel mask did not get all of it**, and the veil outline was similarly incomplete (holes / too tight). Screenshots: `figures/feedback/hades_v9b_cloud_incomplete.png` and `hades_v9b_unsure_incomplete.png`. The 52-click score did not move (still **37/52**, 0/8 on the conflicting cloud clicks) because those clicks are not on the puff.

v9c then grew those two components with a distance cap. That is a training-label fix, not a claim that v9b already hugged the edges.

---

## 7. Unbounded v9c grow swallowed the gray haze sheet — failed, then retuned

**What we tried:** Grow the v9b CLOUD and UNSURE patches into neighbouring similar r65 so the training labels would cover the full puff and veil.

**What happened:** The first grow had **no distance cap** and a low cloud threshold (about 0.145). It over-ran into the broad gray haze sheet and ate two LAND clicks. That version was rejected after viewing.

The shipped v9c grow is **distance-capped** (cloud max_dist **18 px**, unsure **48 px**, higher cloud threshold 0.175–0.190, 6 px gap so growth cannot join the fire-connected column). Track 09 crop changes vs v9b: 45,725 pixels; bright column still **0 changed**. 52-click accuracy dropped one click to **36/52 (0.692)** because one LAND click just outside the crop (row 823, col 3966) became CLOUD.

**Lesson:** Unconstrained region-growing on a faint veil will eat land. Caps and a forbidden gap around the main column are required.

---

## 8. CPU U-Net did not reach fine detail — failed the visual bar

**What we asked for:** A model that can mask the puff and veil in very fine detail, trained on v9c labels, with tracks 05/09/13/18 held out and no post-hoc grow on the holdout.

**What happened:** A tiny 2-pool U-Net (29-d input, 128×128 patches, **121,224 parameters**) trained in **361 s** on 1 CPU. After stamping fire from v0: 52-click accuracy **31/52 (0.596)**, smoke **16/22**, cloud on the 8 **0/8**, bright column still **99.8% smoke**. It finds the puff *core* but does **not** hug the halo or the veil; edges are jagged; it over-calls UNSURE on dark land (crop UNSURE **17.7%** vs v9b **2.5%**; LAND **20.9%** vs v9b **35.2%**). Compare figures `v9c_unet_track09_puff_compare.png` and `v9c_unet_track09_veil_compare.png`.

This is not yet the model that was requested. A deeper full-resolution U-Net on the 50 MASTER bands needs a **GPU (RTX 5090 or better)**. None was rented.

---

## 9. Earlier wrong claims (corrected, do not repeat)

### “MASTER has no 1.9 µm band / SWIR starts at 1.609 µm” — wrong

MASTER **does** have **B17 (1.876 µm)** and **B18 (1.928 µm)**. SWIR starts at **B12**, whose 50% left edge is **1.576 µm**, not 1.609. There is still **no 1.38–1.4 µm** band (gap from B11 0.946 µm to B12 1.602 µm). On the track 09 crop, B17/B18 make the column almost fade out (vapour absorption), which is a real instrument signal, not a dead band.

### v5–v7 reported as 0.885 on the 52 — the current maps are 0.865

Early `RESULTS_v5.md` / `RESULTS_v6.md` / `RESULTS_v7.md` listed Hades 52 accuracy as **0.885 (46/52)**. A later recompute on the current class maps, confirmed in `zeroshot/RESULTS.md` and the 3 Dec scoreboard, is **45/52 = 0.865**, smoke **19/22**. Use **0.865**. Likewise, early notes said v0 scored 52/52 because the clicks were confirmed against v0 guesses; the current v0 map is **51/52 (98.1%)** (burn 4/5).

---

## 10. Thermal MWIR/TIR test — started, then stopped, no results

**The idea (untested):** that thermal MWIR/TIR, plus the white/black contrast between the visible column and the cold 11 µm silhouette, may help separate column smoke from cloud. Instrument sheets already show a fire spike at **B31 3.91 µm** and a cold silhouette at **B48 11.22 µm**.

**What happened:** A thermal-test investigation was started and then **stopped at Hades’s request at 12:02 PM PT, 3 December 2026**. There are **no results**. Do not continue that test unless he asks again.

---

## 11. Other approaches that did not become the map

These are documented more fully in the version history in `MASTER_PROJECT_SUMMARY.md`. Short version:

- **Upstream FIREX cluster-to-smoke table:** called **98–100% of every track smoke**, including clear land. Not used as the smoke mask.
- **v1 HistGradientBoosting on 2019 Fire-D masks:** held-out fire looked strong, but smoke IoU was flattered by broad Fire-D “smoke.” On Sand Creek, v1 called **89–99% of every track smoke**. Rejected.
- **v2 physics-seeded cluster assignment:** 340 of 519 clusters left uncertain; did not clearly beat v0. Not adopted.
- **v3 five-layer pixel tests + region growing:** water matched lakes, but held-out track 18 (low sun) went to **~75% smoke** vs v0 **~24%**. Below v0 on the 52; burn 1/5. Not adopted as the production map.
- **v4 small MLP (23→64→64→5):** better on a GOES/HMS referee (balanced recall 0.812 vs v0 0.717) but a **regression on the 52 (0.73, smoke 0.50)**. Track 18 still over-called smoke and burn. Not adopted.
- **v5–v7 blends:** best click scores among the shipped maps (**45/52**), but they leave the turret tops as cloud (**28.6–33.8%** of the bright column as smoke). Hades rejected that direction for the big column (“this is completely wrong, it’s big smoke”).

---

## What actually stands

- **Official “column is smoke” product: v9** (connectivity rule, N = 20 px). Bright column **99.8% smoke**. 52-click score **37/52**, and **0/8** on the conflicting cloud clicks, by design.
- **Official puff/veil patch: v9b** (faint detached puff → CLOUD, bottom-left veil → UNSURE). Same 52 score; 0 bright-column pixels changed.
- **v9c grow maps are training labels**, not a replacement official map.
- **The CPU U-Net is a first attempt**, not a replacement.
- **FIRE stays frozen to v0** on every later product. Flight **26-691-00** is never touched.
