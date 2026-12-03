# Challenges and problems

Every hard problem we actually hit on the MASTER Sand Creek work (flight **26-681-00** only), written 3 December 2026 (America/Los_Angeles) so a new reader can see why the official map is a connectivity rule plus two patches, not a finished learned model. Numbers are from files on disk. Read with `MASTER_PROJECT_SUMMARY.md`, `FAILED_ATTEMPTS.md`, and `SOURCES.md`.

---

## 1. Thick smoke and cloud look alike

This is the central physics problem. On this flight the fire drove a bright, billowing white column, including turret tops and a documented pyrocumulus / pileus cap (NASA Earth Observatory, 29 September 2026). In the visible, smoke and cloud can be equally bright. Operational tests were built for other sensors and they fail here in the same way:

- **MOD35** (Collection 6.1): thick smoke over sunlit land is dark at 2.1 µm relative to 0.65 µm, but the cloud tests (bright SWIR + cold TIR) also light up condensed / pyroCu tops. There are false alarms over some bright land.
- **GOES ABI ADP**: daytime 2 km smoke flag after a cloud mask, aimed at AOD ≳ 0.2 over dark land. Weak on thin smoke, bright surfaces, and false smoke over thin cloud. GOES **ACM** calls this flight’s convective column **cloud**.
- **Dark Target AOD ≥ 0.2** masks are a coarse operational baseline, not 50 m truth. LaHaye et al. 2025 report SIT-FUSE SSIM against those masks, but that does not make Fire-D or AOD masks independent labels.
- **Optical-depth / brightness overlap:** visible brightness or AOD alone cannot split smoke from cloud. On track 09 the column is **mixed**: turret tops (r65 ≥ 0.70) are **89.4% water-rich** and look like condensate; the moderately bright body is water-poor (dry smoke).
- **1.9 µm is vapour / height, not phase** (Hook et al. 2001, cited in `notes/RESULTS_v8.md`; no URL on disk). A high top looks bright at 1.9 µm whether it is smoke or cloud.
- **11 µm cooling is not proof of cloud.** Sorenson et al., ACP 2024: dense western US smoke can cool 11 µm by **21–25 K** with almost no 2.1 µm cloud signal. Isolated pyrocumulus *does* show up at 2.1 µm. TIR-cold + SWIR-bright still cannot be used as a hard “this is cloud” law on a fire-driven column.
- **No 1.38–1.4 µm band** on MASTER. The usual cirrus / high-cloud test that other sensors have is missing. The gap is from B11 0.946 µm to B12 1.602 µm. B17 (1.876 µm) and B18 (1.928 µm) *do* exist — an earlier note that MASTER had no 1.9 µm channel was wrong.

Instrument sheets (track 09 crop) make the ambiguity visual: the column is a white mass in VNIR, almost fades at B17/B18, thin smoke is see-through at B19–B25 while turret tops stay bright, fire spikes at B31 3.91 µm, and the column is a cold dark silhouette at B48 11.22 µm. White in the visible and black at 11 µm does not, by itself, say smoke or cloud.

Hades’s call (10:26 AM PT, 3 Dec 2026) is the working ground truth for the column: the whole fire-connected white mass, **including turret tops, is SMOKE**. Cloud only where clearly detached. That call overrides GOES, HMS, and water-content evidence where they conflict. It does not make the physics easy; it says which way to break the tie.

---

## 2. Labels are scarce, one-track, and internally conflicting

Official labels: `labeler/hades_labels_1126pm.json`, **52 clicks, all on track 09** (22 SMOKE, 17 LAND, 8 CLOUD, 5 BURN, 0 WATER). Only **20 of 52** fall in the cols 2500–3900 plume crop that is used for visual review.

The **8 CLOUD clicks all sit on the fire-connected column**. After the 10:26 AM call they are smoke, so any product that keeps the column as smoke will score **0/8** on them. That is a label conflict, not a connectivity miss. Click agreement and “column is smoke” therefore pull in opposite directions:

- v5–v7: **45/52 (86.5%)**, but only **28.6–33.8%** of the bright column is smoke (turret tops left as cloud).
- v9 / v9b: **37/52 (71.2%)**, **0/8** on those cloud clicks, and **99.8%** of the bright column is smoke.

Early write-ups also favoured v0 (clicks were confirmed against v0 guesses). A later recompute on the current maps is v0 **51/52**, not 52/52, and v5–v7 **0.865**, not the **0.885** first reported.

There is **no public, independently labelled, pixel-accurate MASTER smoke mask for Sand Creek**. Published “smoke datasets” are the wrong task or sensor (1 km RGB scene chips, ground cameras, 2 km HMS-derived GOES tiles, 2019 Fire-D rasters that SIT-FUSE itself made). We cannot buy our way out of labelling this plume with an off-the-shelf dataset.

**Needed next:** more clicks from Hades on other tracks, especially held-out 05/13/18, and especially detached bright puffs and faint veils, plus clear land/burn away from the plume. Do not fit thresholds on the existing 52.

---

## 3. External “truth” is the wrong resolution and the wrong task

- **HMS** is a daily analyst polygon, drawn mostly from GOES visible, conservative when cloud hides smoke, no vertical placement, no parallax correction, edges of order kilometres, 2–3 km location uncertainty for related fire points (Brey et al. 2018; Liu et al. 2024). SmokeViz / Koki et al. 2025: HMS labels are “not validated or verified” in the usual dataset sense. On this flight, “inside HMS = smoke” painted **~99% of every swath**. The usable construction was **HMS ∩ ADP-smoke**, and even that failed as a teacher (bake-off A: **0.538**, smoke **3/22**, column **4.2% smoke / 95.5% cloud**).
- **GOES ADP / ACM / ACHA** are 2 km (ACHA ~10 km for height). ACHA reported only **0.7–2.1 km** over the pyroCu/smoke, useless as a plume-top height. The v4 “fair referee” had **CLOUD_ref = 0 on every held-out track**, SMOKE_ref on only 2 of 4 held-out tracks, and LAND_ref probably contaminated by smoke GOES missed. Treat referee numbers as agreement with GOES, not truth.
- **Time windows do not line up cleanly.** Tracks 13–19 fall after the 11 Aug 20:10–23:30 UTC HMS window (~10–94 minutes past the end). GOES scans can be seconds to several minutes off a track mid-time; no parallax or time correction was applied.
- **Upstream FIREX cluster-to-smoke table** called **98–100% of every track smoke**, including clear land. Fire-D 2019 labels have the same circularity (they were generated with SIT-FUSE). v1 trained on those masks called **89–99% of every Sand Creek track smoke**.

---

## 4. Instrument and geometry limits

- **MASTER is single-view.** True CT-style tomography needs many view angles at nearly the same time. Verdict in `notes/FEASIBILITY_3D.md` and `notes/REPORT_tomography.md`: **not feasible** with the data we have.
- **AirHARP-2** is listed on the ASAP flight page but **no public INSPYRE L1B** was found (ASDC, ASAP share Field1B holds MASTER, not HARP; ESPO archive is login-only until finalized).
- **CPL** processed data are **not public** yet; only **quicklook PNGs** for 11 Aug were available. No downloadable CPL profiles to use as a vertical truth curtain.
- **AirMSPI / DC-8 lidar** archives we found are **FIREX-AQ 2019 only**, not this 2026 flight.
- **MISR / MINX** is a maybe-later stereo height source, not a CT volume, and was not retrieved (Terra morning orbit vs our afternoon/evening tracks; public MISR plume-height archive does not cover 2026).
- **12 Aug MASTER (26-682-00)** is listed as a public L1B tarball on the ASAP share but is **not on this box** and was not used. Flight **26-691-00** (8 September) is a hard locked set and must not be touched.
- A related imaging concept discussed as **“Cepheus” is likely CloudCT**. That does not change the geometry we actually have. No CloudCT product was used.

Stereo and TIR-height experiments on this box do not overturn the “not feasible” verdict.

---

## 5. Compute and model-capacity limits (CPU only)

Work ran **CPU only** unless Hades asked to rent a GPU (he did not, for the U-Net). The box is 1 CPU / 15 GB, no CUDA.

The tiny CPU U-Net (121,224 parameters, 29-d input, 128×128 patches, 6.0 min train) **did not meet the fine-detail visual bar**: 52-click accuracy **31/52 (0.596)**, jagged edges, puff core only, over-call of UNSURE on dark land (crop UNSURE 17.7% vs v9b 2.5%). A deeper full-resolution U-Net on the 50 MASTER bands needs a **GPU (RTX 5090 or better)**. None was rented.

Earlier GPU work was only the frozen SIT-FUSE encoder (already done; embeddings need not be recomputed). The encoder itself is frozen: 50×3×3, 1000-d, pca8. We do not retrain it.

Zero-shot RGB models on CPU (CLIP 0.154, CLIPSeg 0.365) failed the same smoke/cloud confusion, worse.

---

## 6. Edge quality and grow / mask tightness

Even when the class call is right, the outline can be wrong:

- **v9** merged the faint bottom-right puff into the main smoke column because, at the r65 ≥ 0.20 floor, the puff was only **~2 px** from the giant component (later, re-segmented on faint-only pixels, d_core was 225 px).
- **v9b** got the puff and veil classes right but the outlines were **too tight and holed**. Hades said the puff was cloud and “the pixel mask didn’t get all of it.” Screenshots are in `figures/feedback/`.
- The first **v9c grow** had no distance cap and swallowed the gray haze sheet, eating two LAND clicks. It was rejected and retuned (cloud max_dist 18 px, unsure 48 px, 6 px forbidden gap around the main column). One LAND click just outside the crop still became CLOUD in the shipped grow (**36/52**).
- The **CPU U-Net** does not hug the grown puff or veil; edges are jagged. This is the current “we want a model in very fine detail” gap.

Rule maps also leave a lot of **unlabeled** pixels below the brightness floors (v9b crop unlab 6.7%). UNSURE (code 45) was added so a faint veil is not forced into CLOUD or SMOKE.

---

## 7. Training-protocol and scoring traps

- The 52 clicks were supposed to be a **held-out check**. Using them as training labels (bake-off C/E) is not an independent win; E collapsed to **0.192 / 0/22** because GOES cloud drowned the clicks.
- **GOES/HMS referee scores can go up while human / column quality goes down** (v4 vs v0). Do not pick a model on the referee alone.
- A **higher 52-click score is not proof the method is working** once the column-is-smoke call is in force. Always report **bright-column % smoke** (cols 2500–3900, r65 ≥ 0.40, n = 252,007) alongside the 52.
- Track **18** (low sun, SZA ~71–73°) repeatedly **over-called smoke** in v3/v4. v6’s low-sun gate helped (47.6% → 30.8%; v0 is 23.5%) but the late-day tracks remain a risk.
- Water-feature **NaNs** once poisoned a scaler mean; a track 09 extra cache was once written as track 08’s array. Finite-sample filters and cache checks matter.
- Official v9 maps live at the **flat** path `v9/tracks/{stem}.class5_v9.tif`, not a nested `{stem}/` folder. The portable runner was **not** updated past the v5/v6/v7-era blend.

---

## 8. Process constraints that shape what we can do next

- **FIRE is frozen to v0** on all 19 tracks. The head or rule must never write fire. (A first U-Net infer invented fire and had to be re-run with fire logits masked and v0 fire stamped on.)
- **Never touch 26-691-00.**
- **No commit or push** except this approved handoff. **No contacting** campaign or model authors. **CPU only** unless Hades asks for a GPU.
- **Model repo and website repo stay separate.** This package does not include L1B, class rasters, or weights.
- Time labels on L1B filenames are **UTC**, not Pacific. Track 09 22:39–22:49 UTC is 3:39–3:49 PM PT.
- A thermal MWIR/TIR idea (BT3.9 − BT11 plus white/black contrast) was suggested as a possible separator, then **stopped at 12:02 PM PT the same day with no results**. Do not restart it unless asked.

---

## 9. What a next model still has to solve

1. Detached faint cloud (the bottom-right puff class of problem) and probable-cloud veils, with tight edges, on tracks the model did not grow by hand.
2. Keep the fire-connected column, turret tops included, as smoke, without painting every nearby haze as smoke.
3. Work at late-day sun angles (tracks 17–19) without the v3/v4 over-call.
4. Do this with more labels than 52 one-track clicks, or with a training recipe that does not need hundreds of clicks, **without** trusting GOES/HMS as pixel truth.
5. If a GPU full-res U-Net is trained, hold out 05/09/13/18, stamp fire from v0, and score both the 52 *and* bright-column % smoke.
