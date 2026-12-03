# MASTER wildfire smoke / cloud / fire masking — project summary

**Written:** 3 December 2026, about 12:02 PM PT (America/Los_Angeles), for a fresh reader (including another AI) to continue the work.  
**Scope:** NASA MASTER flight **26-681-00** only (Sand Creek fire, 11 August 2026).  
**Nothing in this document is a secret, key, host id, or personal contact.**  
**Do not commit, do not push, do not rent a GPU, and do not touch September 8 flight 26-691-00** unless Hades explicitly says so.

Every number below is taken from files on disk (RESULTS/README files under `vast_run_26-681-00/v4`–`v9c`, `zeroshot/`, `tomography/`, `labeler/`, the track 09 scoreboard, and L1B manifests). Where an early write-up disagrees with a later recompute on the current maps, the later recompute is used and the disagreement is stated.

---

## 1. Goal and context

Map **land, water, fire, smoke, and cloud** as separate layers on NASA **MASTER** airborne imagery of the **Sand Creek fire**, Montana, **INSPYRE** flight **26-681-00**, **11 August 2026**. There are **19 tracks** (L1B granules `MASTERL1B_2668100_01` … `_19`). Scan times run from about **20:37 UTC on 11 Aug** through early **12 Aug UTC** (track 19 mid-time is about 01:04 UTC). Solar zenith angle ranges from **32.9°** (track 01) to **73.4°** (track 19). The ER-2 also carried a fire-driven pyrocumulus and a pileus cap on this flight (NASA Earth Observatory, 29 September 2026).

Work builds on the published **SIT-FUSE** self-supervised clusterer:

- Code pin: commit **e961d28**, with a BatchNorm compatibility worktree (`upstream/SIT_FUSE_e961d28_bncompat`) because the public checkpoint was trained with BatchNorm1d and later code uses LayerNorm.
- Weights: Hugging Face `njlahaye/FIREX_AQ_2019_Fire_Smoke` @ **da6b863** (FIREX-AQ 2019 MASTER DBN).
- Encoder: DBN **50 radiance bands × 3×3 neighbourhood = 450 inputs → 2000 → 1000-d embedding**, StandardScaler, `delete_chans=[]`.
- A **pca8** of that embedding (not of the bands) was fit on **track 11** (120k samples, **98.6%** of variance) and stored as int16 = `round(1000·z)`.

The private code/data repo is **github.com/acheronx0577/master-wildfire**. It stays **separate** from any public showcase website.

**Deadlines Hades has set:** a model by **14 December 2026**; **AGU 7–11 December**; a **JPL meeting the week of 14 December**.

Workspace root: `/workspace/master-fire/`. Run products for this flight live under `/workspace/master-fire/vast_run_26-681-00/`.

---

## 2. Hard rules (always in force)

1. **FIRE is frozen to v0.** Every later product must be pixel-identical to `layers4/tracks/{stem}/{stem}.class4.tif` on class 20 (FIRE). Assert this. The head or rule must never write fire.
2. **Never touch September 8 flight 26-691-00** (`2669100`). Scripts should refuse that string. It is a different flight and is not on this box for this work.
3. **Hades’s visual call (10:26 AM PT, 3 Dec 2026) is ground truth for the column:** the big white billowing mass over the fire, **including the brightest turret tops, is SMOKE**, not cloud. Cloud is only for bright bodies that are **clearly detached** from that fire-connected column. This call overrides earlier “add more cloud,” GOES/HMS, and water-content evidence where they conflict.
4. **Track 09 crop (cols 2500–3900), 10:43–10:55 AM PT:** the faint bright puff at the **bottom-right** of that crop is **CLOUD**. The soft haze veil at the **bottom-left** is **UNSURE** (probable cloud), not definite CLOUD and not SMOKE.
5. **CPU only** unless Hades asks to rent a GPU. A serious full-resolution U-Net on 50 bands needs a **GPU (RTX 5090 or better)**; do not rent one on your own.
6. **No git commit or push** unless Hades explicitly approves it.
7. **No invented numbers.** If a count is not on disk, say so.
8. **Do not contact campaign or model authors.**

---

## 3. Classes and codes

Five layers, plus one later flag:

| code | name | notes |
|-----:|------|------|
| 10 | LAND | |
| 11 | BURN | sub-code of land, not a sixth top-level class |
| 15 | WATER | |
| 20 | FIRE | frozen to v0 |
| 30 | SMOKE | fire-connected plume, turret tops included (from v9 on) |
| 40 | CLOUD | detached bright / faint-bright cloud |
| **45** | **UNSURE / probable-cloud** | added in v9b; not definite cloud and not smoke |
| 0 | unlabeled | below rule floors |
| 255 | nodata | |

Usual figure colours: LAND green (46,160,60), BURN brown (139,90,43), WATER blue (30,90,255), FIRE red (255,40,40), SMOKE tan (225,205,120), CLOUD white (250,250,250), UNSURE purple (180,80,220), unlabeled gray, nodata black.

---

## 4. MASTER L1B band highlights

Centres are from the track 09 ingest manifest (`Central100%ResponseWavelength` in `vast_run_26-681-00/ingest/MASTERL1B_2668100_09_20260811_2239_2249_V01/…manifest.json`). Reflectance, when used, is **πL / (E0 cos SZA)** with the L1B solar irradiance. Brightness temperature is **Planck at the band centre, no temperature-correction**. Units of L1B radiance are W m⁻² sr⁻¹ µm⁻¹.

| Band | Centre (µm) | 50% edges (µm) | Role |
|------|------------:|----------------|------|
| B1 | 0.462 | 0.440–0.481 | blue; true-colour B |
| B3 | 0.542 | 0.520–0.563 | green; true-colour G |
| B5 | 0.652 | 0.631–0.691 | red; `r65`; true-colour R |
| **B9** | **0.866** | 0.845–0.887 | `r87`; NIR |
| **B11** | **0.946** | 0.926–0.968 | vapour proxy vs B9 |
| **B12** | **1.602** | **1.576**–1.631 | `r160`; **SWIR starts here at 1.576, not 1.609** |
| **B17** | **1.876** | 1.854–1.893 | `r188`; 1.9 µm water absorption |
| **B18** | **1.928** | 1.900–1.951 | 1.9 µm (warped under `v8/b18/`) |
| **B22** | **2.210** | 2.185–2.234 | `r221`; SWIR see-through / particle size |
| **B31** | **3.910** | 3.822–3.975 | MWIR fire; BT39 from `bg6` band 6 (index 5) |
| **B48** | **11.220** | 10.953–11.647 | TIR; `bt` / BT11 |

**There is no 1.38–1.4 µm band** (gap from B11 0.946 to B12 1.602). B17 and B18 **do** exist. An earlier note that MASTER had no 1.88–1.9 µm channel was wrong and was corrected on 3 Dec 2026.

Other useful facts from the 50-band instrument sheets (crop cols 2500–3900): **no band is dead**. **B26 and B32** are both listed at **4.065 µm** (two channels, different gains; crop correlation 0.88). **B34 4.375 µm** sits in the 4.3 µm CO₂ absorption region and is very low-signal / grainy.

---

## 5. Version history (v0 → v9c)

All of this is flight **26-681-00** only. Fire is v0 from v0 onward (asserted on all 19 tracks for v2 and later).

### v0 (2 Dec 2026) — provisional four-layer map

Folder: `layers4/`. One class per SIT-FUSE cluster (519 clusters), rules in this order: FIRE = upstream fire list; CLOUD if ρ0.87≥0.45 and ρ2.21≥0.25 and ρ0.46≥0.35; SMOKE if ρ0.46≥0.20 and ρ0.46/ρ2.21≥1.5; else LAND (burn from the upstream list = code 11). Thresholds were picked from the data, not expert-validated. The **upstream FIREX cluster-to-smoke table called 98–100% of every track smoke**, even clear land, so it was not used as the smoke mask. Fire lines up with the glowing front and is the frozen source for later products.

On the current v0 maps, Hades’s 52 clicks score **51/52 (98.1%)** (LAND 17/17, BURN 4/5, SMOKE 22/22, CLOUD 8/8). Early write-ups said 52/52; those labels were confirmed against v0 guesses, so v0 is favoured by construction. The later recompute is 51/52. The bright column (track 09, cols 2500–3900, r65≥0.40, n=252,007) is only **63.3% smoke** in v0 — the turret tops are still largely cloud.

### v1 (2 Dec 2026) — proof only, rejected for smoke

Small HistGradientBoosting classifiers trained on 2019 Fire-D smoke/fire masks. Held-out fire looked strong (AUC 0.994–0.997). Smoke IoU was flattered by very broad Fire-D “smoke” masks. On Sand Creek, v1 called **89–99% of every track smoke**. **v1 smoke was rejected; v0 stayed provisional.**

### v2 (~1 AM PT, 3 Dec 2026) — physics-seeded cluster assignment

`vast_run_26-681-00/v2/`. MOD35/ADP-style seeds including 11.2 µm BT. Held-out tracks 05/09/13/18. Many clusters left UNCERTAIN (340 of 519). **Did not clearly beat v0.** Not adopted as the production map.

### v3 (~2 AM PT, 3 Dec 2026) — five layers, no training

`vast_run_26-681-00/v3/`. Pixel tests (11 µm dT, 1.88 µm, NDWI, ratios, texture), smoke region-growing from fire, cluster voting on 15 train tracks. WATER was added and matches visible lakes. **Track 18 (held out, low sun, SZA ~71°) went to ~75% smoke vs v0 ~24%** — probable over-call. Below v0 on Hades’s 52. Burn recall on those clicks was 1/5.

### v4 (3 Dec 2026) — small MLP head

`vast_run_26-681-00/v4/RESULTS_v4.md`. MLP **23→64→64→5** on 15 band/derived features + pca8. Train on v3 physics seeds + GOES/HMS referee (tracks excluding held-out 05/09/13/18; early stop on 03/10/16). FIRE still copied from v0. **Held-out GOES/HMS referee balanced recall 0.812** (vs v0 0.717), but **Hades 52 accuracy 0.73** (smoke recall 0.50) — a regression on the human labels. Track 18 still over-called smoke (47.6% vs v0 23.5%) and called 10% of the track burn. **Not adopted** as a replacement for v0.

### v5 — blend of v0 plume + v4 outside

`vast_run_26-681-00/v4/RESULTS_v5.md`. v0 smoke inside a fire-connected plume (v0 smoke components within 80 px of v0 fire); v4 used outside and at a ≤30 px plume edge. The 52 clicks were **evaluation only**, not used to train or tune. Early RESULTS listed 52-click accuracy as 0.885 (46/52). A later recompute on the current class maps, confirmed in `zeroshot/RESULTS.md` and the 3 Dec scoreboard, is **45/52 = 0.865**, smoke recall **19/22 = 0.864**. Use **0.865 / 0.864**. Bright-column smoke is only **33.2%** (the turret tops are still cloud). Track 18 smoke over-call and track 13 “land rings” around cloud holes remained.

### v6 — v5 plus ring fix, low-sun gate, conservative clean-up

`vast_run_26-681-00/v6/RESULTS_v6.md`. Shipped **v6 = v6b**. Track 18 smoke share fell **47.6% → 30.8%** (v0 is 23.5%). Track 13 ring pixels 11,756 → 5,572. Same 52-click score as v5 on the later recompute: **45/52, 19/22**. Bright-column smoke **33.8%**.

### v7 — stop “land” on bright-white tops; more cloud on track 13

`vast_run_26-681-00/v7/RESULTS_v7.md`. Plume clean-up only where ground is visible; LAND/BURN cannot sit on bright-white no-ground pixels; extra cloud tests. Track 13 crop LAND 22.6% → 5.1%, CLOUD 15.9% → 20.5%. Same 52-click score **45/52, 19/22**. Bright-column smoke **28.6%** (still mostly cloud on the tops). Hades then rejected this direction for the big column: it was still being labelled cloud, and he said that chunk is smoke.

### v8 — bake-off of label sources A–F (not a shipped mask)

`vast_run_26-681-00/v8/RESULTS_v8.md`. Same small 23-d (later 29-d) head, different **label sources**. The 52 clicks are a check (or 13-fold CV only for C/E). **No new head independently beat v5/v6/v7 (0.865 / 0.864) on the 52**, so the portable runner was not updated.

| Candidate | Label source | 52 acc | Smoke recall | Bright-column smoke / cloud | Notes |
|-----------|--------------|-------:|-------------:|----------------------------:|------|
| A | GOES-18 ACM/ADP ∩ HMS, 50 m | 0.538 | 3/22 | 4.2 / 95.5 | Paints the column cloud. A raw “inside HMS = smoke” mask covered **~99% of every swath** and was replaced by **HMS ∩ ADP-smoke**. |
| B | MASTER physics + temporal GOES | **0.712** | **13/22** | **46.6 / 53.2** | Best independent new head. Physics: smoke = vis-bright and SWIR-dark (r65≥0.25, r221≤0.12); cloud = vis-bright, SWIR-bright, dT≥25 K. |
| C | 52 clicks only | 0.885* | 20/22* | 37.7 / 62.0 | \*13-fold CV on the same 52; not an independent win. |
| D | A ∪ B, no clicks | 0.692 | 11/22 | 42.7 / 57.1 | |
| E | A ∪ B ∪ clicks | 0.192* | 0/22* | 0.0 / 98.6 | Collapsed (GOES cloud drowned the clicks). |
| F | D labels + water-content channel + 29-d features | 0.615 | 8/22 | 47.0 / 52.9 | Water-rich tops labelled cloud; conflicts with the later column-is-smoke call. |

Physics thresholds were set on tracks 03/10/16 and informed by **Sorenson et al., ACP 2024** (dense smoke can cool 11 µm by 20–25 K, so cold alone is not cloud). Water indices (nd16, rat, 1.9 µm features) were calibrated on detached cloud vs thin downwind smoke on tracks **01/03/08/10/14/16**, not on the 52 and not retuned on 09. Honest read of the track 09 column: **mixed**. Turret tops (r65≥0.70) are **water-rich** (89.4% water-rich, r221 p50 = 0.64) and look like condensate / possible pyroCu. The moderately bright body is **water-poor** (dry smoke). **Hook et al. 2001:** the 1.9 µm index is mostly **vapour / height**, not a clean phase split. Hades’s later call still labels the whole fire-connected column SMOKE.

### v9 — plume-connectivity rule (official map after 10:26 AM)

`vast_run_26-681-00/v9/RESULTS_v9.md`. **Official v9 = the direct rule** (`v9_rule`), not a trained head.

- Plume pixels = (r65 ≥ 0.20) OR physics smoke OR physics cloud; 8-connected.
- Seed = v0 fire dilated **40 px** UNION physics smoke.
- A component that touches the seed, or whose gap to the growing smoke region is **< N = 20 px (~1 km)**, is **SMOKE in full, turret tops included**.
- N came from the data: hairline near-misses 2–15 px; clearly isolated bodies median gap 39 px.
- Remaining plume components with gap ≥ 20 px are CLOUD.
- Physics LAND and v0 BURN fill the rest. FIRE = v0.

Scores (official rule): **52 acc 0.712 (37/52)**, smoke recall **17/22 (0.773)**, **cloud acc on the 8 cloud clicks 0/8**, bright column **99.8% smoke / 0% cloud / 0.2% v0 fire**. Track 13 crop **94.4% smoke / 0% cloud**. Referee 05/13/18 balanced **0.531** (drops vs v5 because GOES still treats the column as cloud). A trained head (`v9_train` 0.615 / 0.591) and a post-processed head (`v9_post` 0.654 / 0.773) lost to the rule.

**See-through test** (10:32 AM, diagnostic only; does not relabel a fire-connected component as cloud): 32.5% of the bright column passes (body r65 0.40–0.55: 47.3% pass, 75.6% SWIR-transparent; turret tops r65≥0.70: **8.9% pass**, almost opaque at 2.2 µm). Tops stay smoke by connectivity.

The miss that led to v9b: at the r65≥0.20 floor the bottom-right puff was only **~2 px** from the giant plume component, so v9 merged it into smoke.

### v9b — faint detached puff → CLOUD; bottom-left veil → UNSURE

`vast_run_26-681-00/v9b/README.md`. Applied to all 19 tracks from official v9, not fit on the 52.

- **CLOUD:** 8-connected faint v9-smoke (0.18≤r65<0.35), area≥200, min distance to the dense core (v9 smoke ∧ r65≥0.40) ≥80 px, min distance to v0 fire ≥200 px, median r65<0.32; then fill smoke holes inside those components. This is the bottom-right puff (d_core was 225 px when re-segmented on faint-only pixels).
- **UNSURE (code 45):** 8-connected v9-unlabeled with 0.12≤r65<0.20, area≥500, d_core≥50, d_fire≥150. This is the bottom-left veil. A binary flag is also written (`tracks/{stem}.v9b_unsure_flag.tif`).

Track 09 crop changes: **21,181** smoke→cloud, **31,567** unlabeled→unsure; **0** bright-column pixels changed. All-19-track totals: 711,491 smoke→cloud, 1,940,699 unlabeled→unsure; unexpected = 0. 52-click score **unchanged at 37/52 (0.712)**, 17/22, 0/8. One click outside the crop (SMOKE r=574, c=4452) moved from unlabeled in v9 to UNSURE 45 (still a miss).

### v9c — grow those two patches for training labels; then a small CPU U-Net

`vast_run_26-681-00/v9c/README.md`.

**Labels (grow/fill, not the official held-out product).** From existing v9b CLOUD/UNSURE only: local land-ring background + r65 threshold, distance cap (cloud 18 px, unsure 48 px), morphological close + hole fill, **6 px gap** so growth cannot join the fire-connected column. Grown cloud wins over unsure under the puff; the separate bottom-left veil stays UNSURE. Track 09 crop transitions vs v9b: 0→40: 44; 0→45: 13,322; 10→40: 10,629; 10→45: 19,753; 45→40: 1,977; any 45,725; bright column still **0 changed**. 52-click acc **36/52 (0.692)** — one LAND click just outside the crop (r=823, c=3966) became CLOUD. An earlier unbounded grow swallowed the whole gray haze sheet and was rejected.

**Tiny CPU U-Net** (held-out model, no post-hoc grow on 05/09/13/18):

- Train tracks: 01, 02, 04, 06, 07, 08, 11, 12, 14, 15, 17, 19. Val: 03, 10, 16. Held out: **05, 09, 13, 18**.
- Input: 29-d (23 cached features + 6 water), 50 m, 128×128 patches. Architecture: 2-pool U-Net, base 16, **121,224 parameters**. Train time **361 s (6.0 min) on 1 CPU**, 16×200 steps. Fire stamped from v0.
- Held-out track 09: **52 acc 31/52 (0.596)**, smoke **16/22**, cloud on the 8 **0/8**, bright column still **99.8% smoke, 0 pixels changed vs v9b**. It finds the puff **core** but does **not** hug the full halo or the veil; it over-calls UNSURE on dark land (crop UNSURE 17.7% vs v9b 2.5%). **This is not yet the fine-detail model Hades asked for.** A deeper full-res U-Net on 50 bands needs a GPU (RTX 5090 or better). None was rented.

---

## 6. Scoreboard (recomputed 3 Dec 2026 from the current maps)

Track 09 official 52 clicks, plus % of the bright column (cols 2500–3900, r65≥0.40, n=252,007) labelled SMOKE. Unlabeled or UNSURE predictions count as misses. Source: `vast_run_26-681-00/v9c/figures/validation/track09_scoreboard.txt` (and the matching PNG).

| Product | Overall (52) | LAND 17 | BURN 5 | SMOKE 22 | CLOUD 8 | Bright-col % smoke |
|---------|-------------:|--------:|-------:|---------:|--------:|-------------------:|
| v0 | 51/52 (98.1%) | 17/17 | 4/5 | 22/22 | 8/8 | 63.3% |
| v5 | 45/52 (86.5%) | 17/17 | 1/5 | 19/22 | 8/8 | 33.2% |
| v6 | 45/52 (86.5%) | 17/17 | 1/5 | 19/22 | 8/8 | 33.8% |
| v7 | 45/52 (86.5%) | 17/17 | 1/5 | 19/22 | 8/8 | 28.6% |
| **v9** | **37/52 (71.2%)** | 16/17 | 4/5 | 17/22 | **0/8** | **99.8%** |
| v9b | 37/52 (71.2%) | 16/17 | 4/5 | 17/22 | 0/8 | 99.8% |
| v9c labels | 36/52 (69.2%) | 15/17 | 4/5 | 17/22 | 0/8 | 99.8% |
| CPU U-Net | 31/52 (59.6%) | 11/17 | 4/5 | 16/22 | 0/8 | 99.8% |

**How to read this:** click agreement and the later “column is smoke” call pull in opposite directions. v5–v7 score 86.5% because they match the 8 cloud clicks, but they only call 29–34% of the bright column smoke (turret tops left as cloud). v9/v9b drop to 71.2% (0/8 on those cloud clicks) and put 99.8% of the bright column as smoke, which is what Hades asked for at 10:26 AM. v0 almost copies the 52 clicks but still paints a large part of the bright column as cloud. **A higher click score is not, by itself, proof the method is working.**

---

## 7. Labels (the 52 clicks)

Official file: `/workspace/master-fire/labeler/hades_labels_1126pm.json` (schema `master-fire/labels/v1`). **All 52 clicks are on track 09:** 22 SMOKE, 17 LAND, 8 CLOUD, 5 BURN_SCAR, 0 WATER. **20 of 52** fall in the cols 2500–3900 crop; scores always use all 52.

The **8 CLOUD clicks all sit on the fire-connected column**. Under the 10:26 AM call they are smoke, so any product that keeps that column as smoke will score **0/8** on them. That is a label conflict, not a connectivity miss.

Early write-ups said v0 scored 52/52 because the clicks were confirmed against v0 guesses. The current v0 map is **51/52** (one burn click). Treat the 52 as a **held-out check**, not a training set, unless a protocol says otherwise (v8 candidates C/E used them in CV and are marked as such).

A click-to-label HTML tool is at `labeler/master_labeler.html`.

---

## 8. Research findings (published sources and this flight)

These are documented in `research/self_supervised_smoke.md`, `v4_plan/referee_trust.md`, `v4_plan/FEASIBILITY_3D.md`, `tomography/REPORT.md`, `zeroshot/RESULTS.md`, and v8 RESULTS.

**Operational smoke/cloud tests confuse the two, especially on thick bright plumes.**

- **MOD35** (Collection 6.1 ATBD): thick smoke over sunlit land is dark at 2.1 µm relative to 0.65 µm; there are false alarms over some bright land. Cloud tests use high SWIR reflectance and cold TIR — the same signature as condensed / pyroCu tops.
- **GOES ABI Enterprise ADP:** daytime 2 km smoke flag after a cloud mask, aimed at AOD ≳ 0.2 over dark land. Weak on thin smoke, bright surfaces, and false smoke over thin cloud at large sun/view angles. The “smoke is transparent at ~2.1–2.25 µm” idea is in the ATBD and is useful over dark land, not over bright turret tops.
- **Dark Target AOD masks** (AOD ≥ 0.2) are a coarse operational baseline. LaHaye et al. 2025 report SIT-FUSE SSIM against those masks (e.g. eMAS 0.63 vs 0.37, GOES 0.73 vs 0.56, VIIRS 0.66 vs 0.54), but that does **not** make Fire-D or AOD masks independent 50 m truth, and those masks themselves over-segment smoke.
- **GOES ACM** on this flight calls the bright convective column **cloud**. The raw GOES+HMS 50 m mask on the 52 clicks was only 0.404 accurate with smoke recall 1/22, and 63.9% cloud / 0.2% smoke on the bright column.

**HMS is not pixel truth.** NOAA HMS polygons are daily analyst outlines (mostly GOES visible), conservative when cloud hides smoke, with no vertical placement, coarse edges, no parallax correction, and large within-polygon variation (Brey et al. 2018; Liu et al. 2024; SmokeViz / Koki et al. 2025: HMS labels are “not validated or verified” in the usual dataset sense). On this flight, a naive “inside HMS = smoke” paint covered **~99% of every swath**. The usable rule was **HMS ∩ ADP-smoke**. Tracks 01–12 fall in the 11 Aug 20:10–23:30 UTC HMS window; tracks 13–19 are after that window ends (~10–94 minutes past the end).

**Optical-depth / brightness overlap.** Smoke and cloud can be equally bright in the visible. Water-content indices on track 09 show the column is **mixed**, not one phase: turret tops look water-rich like detached cloud; the plume body looks water-poor like dry smoke. The 1.9 µm index follows **Hook et al. 2001** (vapour / height), not a clean droplet-vs-smoke split. Visible brightness or AOD alone cannot tell them apart here.

**Humidity / vapour.** 1.9 µm (B17/B18) is a vapour/height signal, not a phase label. 11 µm cooling of 20–25 K can be dense smoke (Sorenson et al., ACP 2024), not only a high humid cloud.

**Tomography is not feasible on this flight.** MASTER is a single-view scanner. True CT-style reconstruction needs many view angles at nearly the same time; no public multi-angle instrument (AirMSPI, AirHARP-2 L1B, etc.) is on the box for 2026. Stereo/TIR height experiments in `tomography/` do not change that verdict (`v4_plan/FEASIBILITY_3D.md`, `tomography/REPORT.md`). **CPL** processed data are **not public** yet; only **quicklook PNG** images for 11 Aug were downloaded (`tomography/cpl/`). A related imaging concept discussed in project conversation as **“Cepheus” is likely CloudCT** (cloud computed tomography). That does not change the on-disk conclusion: we cannot do CT with the MASTER geometry we have.

**Zero-shot RGB models fail the same way, worse.** On true colour only, no fine-tuning (`zeroshot/RESULTS.md`): **CLIP-patch ensemble accuracy 0.154 (8/52)**, smoke recall 2/22, bright column 19.3% smoke / 75.8% cloud. **CLIPSeg accuracy 0.365 (19/52)** only because it gets cloud and some land clicks; **smoke recall 0/22**, and it calls **100%** of the bright column cloud. They were trained on ground-level web photos, not 50 m nadir MASTER, and they have no SWIR or thermal.

---

## 9. What the raw instrument shows (track 09 crop, no model)

Figures: `vast_run_26-681-00/v9c/figures/validation/instrument/` (all 50 L1B bands + composites) and `…/validation/track09_one_view.png` (instrument + maps together).

- **VNIR B01–B11:** the column is bright and opaque; appearance is similar across these bands.
- **SWIR B12–B16:** turret tops stay bright; terrain starts to show through thinner smoke.
- **B17 1.876 µm and B18 1.928 µm:** the column **almost fades out** (1.9 µm water-vapour absorption). This is absorption, not a dead band.
- **B19–B25 (~1.98–2.39 µm):** turret tops light up again; **thin smoke is see-through** and ground texture is visible; the dense core stays bright. This is the physical basis of the 2.2 µm see-through test.
- **MWIR, especially B31 3.91 µm:** the fire is a **bright spike**. The column is no longer a uniform white mass.
- **TIR B41–B50, including B48 11.22 µm:** the column is a **cold dark silhouette** against warmer ground.

Composites (true colour, SWIR false colour B22/B12/B9, B31 BT, B48 BT, 1.9 µm index, and full-track true colour with the crop box) are in `track09_composites.png`. No model overlay on those instrument sheets.

**Hades’s last idea, untested:** that thermal MWIR/TIR, plus the white/black contrast between the visible column and the cold 11 µm silhouette, may help separate column smoke from cloud. A thermal-test investigation was **started and then stopped at his request (12:02 PM PT, 3 Dec 2026)** — **do not continue that test** unless he asks again. There are no results from it to report.

---

## 10. Open problems and suggested next steps

1. **Labels are too narrow.** All 52 clicks are on one track; 32 of them sit outside the plume crop; the 8 cloud clicks conflict with the later column-is-smoke call; there is no independent ground truth. The most useful next labels would be **more clicks from Hades on other held-out tracks (05, 13, 18), especially detached bright puffs and faint veils**, plus clear land/burn points away from the plume.
2. The **CPU U-Net does not yet hug fine edges**. A GPU full-resolution U-Net on the 50 MASTER bands + derived SWIR/water/BT + pca8, trained on v9c-style labels (or better hand labels) with 05/09/13/18 held out, is the path he asked for. **That needs an RTX 5090 or better; do not rent a GPU unless he says so.**
3. **v9 is the official “column is smoke” rule**; v9b adds the detached puff as CLOUD and the veil as UNSURE; v9c grow labels tighten those two patches for training. Do not quietly revert the column or turret tops to cloud.
4. **GOES/HMS and water indices remain useful diagnostics**, not overrides of the column call.
5. **12 Aug MASTER (26-682-00)** has a public L1B tarball listed on the ASAP share (20 Nov 2026, 4.3 GB) but is **not on this box** and was not used. CPL processed data are not public. Do not download either unless asked.
6. The **portable runner** (`vast_run_26-681-00/v4/portable/`) still reflects the v5/v6/v7-era blend; it was **not** updated because no new head independently beat 0.865 on the 52.
7. **Keep the model repo and any website repo separate.**

---

## 11. Key paths

### Labels, docs, L1B

- Official 52 clicks: `/workspace/master-fire/labeler/hades_labels_1126pm.json`
- Labeler tool: `/workspace/master-fire/labeler/master_labeler.html`
- This flight’s L1B HDFs: `/workspace/master-fire/data/inspyre_all/MASTERL1B_2668100_*.hdf`
- Track 09 band table: `/workspace/master-fire/vast_run_26-681-00/ingest/MASTERL1B_2668100_09_20260811_2239_2249_V01/MASTERL1B_2668100_09_20260811_2239_2249_V01.manifest.json`
- Frozen fire / v0 maps: `/workspace/master-fire/vast_run_26-681-00/layers4/tracks/{stem}/{stem}.class4.tif`
- SIT-FUSE pca8 / heir_id: `/workspace/master-fire/vast_run_26-681-00/runs/tracks/{stem}/{stem}_firedgrid.{pca8,heir_id}.tif`
- Technical log (early phases): `/workspace/master-fire/RESULTS.md`

### Version RESULTS / maps

- v4 / v5 write-ups: `vast_run_26-681-00/v4/RESULTS_v4.md`, `RESULTS_v5.md`
- v6: `vast_run_26-681-00/v6/RESULTS_v6.md`; maps `v6/tracks/{stem}/{stem}.class5_v6.tif` (and `.class5_v5.tif`)
- v7: `vast_run_26-681-00/v7/RESULTS_v7.md`; maps `v7/tracks/{stem}/{stem}.class5_v7.tif`
- v8: `vast_run_26-681-00/v8/RESULTS_v8.md`; masks `v8/masks/`; heads `v8/head_state_{A,B,C,D,E,F,*} .pt`
- v9: `vast_run_26-681-00/v9/RESULTS_v9.md`; official maps `v9/tracks/{stem}.class5_v9.tif` (flat path, not a nested `{stem}/` folder)
- v9b: `vast_run_26-681-00/v9b/README.md`; maps `v9b/tracks/{stem}.class5_v9b.tif`; unsure flag `v9b/tracks/{stem}.v9b_unsure_flag.tif`
- v9c: `vast_run_26-681-00/v9c/README.md`; grow labels `v9c/tracks/{stem}.class5_v9c.tif`; U-Net `v9c/model/{stem}.class5_v9c_unet.tif`; weights `v9c/model/unet_best.pt`

### Figures to look at first

- Scoreboard: `vast_run_26-681-00/v9c/figures/validation/track09_scoreboard.png` and `.txt`
- One-view (instrument + v0/v9/v9b/v9c/U-Net, same crop, clicks overlaid): `vast_run_26-681-00/v9c/figures/validation/track09_one_view.png`
- Raw instrument only (no model):  
  `…/validation/instrument/track09_bands_VNIR_B01-B11.png`  
  `…/track09_bands_SWIR_B12-B25.png`  
  `…/track09_bands_MWIR_TIR_B26-B50.png`  
  `…/track09_composites.png`
- v9 column is smoke: `v9/figures/v9_track09_plume.png`, `v9_track13_crop.png`, `v9_track09_truecolour_B22_v9.png`
- v9b puff/veil: `v9b/figures/v9b_track09_plume.png`
- v9c grow vs U-Net zooms: `v9c/figures/v9c_track09_puff_v9b_vs_v9c.png`, `v9c_track09_veil_v9b_vs_v9c.png`, `v9c_unet_track09_puff_compare.png`, `v9c_unet_track09_veil_compare.png`

### Research / other

- `research/self_supervised_smoke.md` — MOD35, ADP, HMS, Dark Target, SIT-FUSE workflow
- `v4_plan/referee_trust.md`, `v4_plan/FEASIBILITY_3D.md`
- `tomography/REPORT.md`, `tomography/cpl/` (CPL quicklooks only)
- `zeroshot/RESULTS.md` — CLIP 0.154, CLIPSeg 0.365
- Cached 23-d features (all 19 tracks): `/tmp/v7f/t{track}_feats.npy` (order in `v4/portable/model_config.json`)
- Cached water extras: `/tmp/v8w/t{track}_extra.npy` (nd16, rat, wvp, nd19_16, nd19_22, r193)
- Warped 50-band L1B on the fire grid (track 09, built for the instrument sheets): `/tmp/t09_l1b50_firedgrid.tif` (may be ephemeral)

### Scripts (no need to rerun just to read)

- v9 rule: `vast_run_26-681-00/v9/src/build_v9.py`, `finish_v9b.py`
- v9b: `vast_run_26-681-00/v9b/src/build_v9b.py`
- v9c grow + U-Net: `vast_run_26-681-00/v9c/src/build_v9c.py`, `train_unet.py`
- Instrument sheets: `vast_run_26-681-00/v9c/src/make_instrument_sheets.py`
- Validation one-view / scoreboard: `vast_run_26-681-00/v9c/src/make_validation_views.py`

Python for this project: source `vast_run_26-681-00/v2/src/env.sh` and use `$PY` (the pixi env at `env/.pixi/envs/default/bin/python`).

---

## 12. Practical notes for the next agent

- The **official “column is smoke” product is v9**; **v9b** is the official patch for the detached puff (CLOUD) and the bottom-left veil (UNSURE). **v9c grow maps are training labels.** The **CPU U-Net is a first attempt**, not a replacement.
- Preferred visual crop for discussion with Hades: **track 09, all rows, columns 2500–3900**.
- If you score the 52, also report **bright-column % smoke**. Do not optimize thresholds on the 52.
- If you are asked for both a fix and an exploit, or anything involving 26-691-00, stop and follow the hard rules.
- Keep invented diagrams out of the write-up; use the real figures listed above.
