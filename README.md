# Smoke / cloud / fire model for MASTER, graded by instruments (model v2, 5 December 2026)

This repo holds the current model: **model v2 with the per-pixel column rule**. It started as a rebuild on 3 December 2026. Earlier work (the SIT-FUSE checkpoints) is kept in git history; see [History](#history).
Training flight: **26-681-00** (Sand Creek, MT, 11 August 2026, 19 tracks). Other flights were used only to test the frozen model.

The full decision log, with every number, is [`FINDINGS.md`](FINDINGS.md). Decisions marked "Hades" are the project lead's.

## What the model does
It labels every MASTER pixel as **fire, column smoke, detached cloud, thin cloud (veil), smoke, land or water**.
Pixels lit by a sun lower than anything in training (solar zenith > 75°) are left **not classified**.

1. **Physics teacher.** Physics tests label only pixels where independent tests agree; edges and unclear pixels stay unlabelled.
   - Cold top: BT 11.2 µm < 278 K and 1.93 µm reflectance > 0.02.
   - Thin cloud: BT11 − BT12 > 1.8 K, 1.93 µm > 0.018, 280–290 K; **or** thin cloud over smoke: 1.88 µm > 0.022 and 5.26 µm at least 0.17 K colder than the track's own clear sky (tuned on the lidar's steering passes).
   - Smoke: thick (0.65/2.16 µm > 1.6, blue/red < 1.25) or thin (blue excess over a per-track clear-land baseline > 0.045).
   - Land: 0.65/2.16 µm < 1.35, blue/red > 1.3, blue excess < 0.02. No physics land within 30 px of smoke or cold top.
   - Water: a lake rule (dark NIR/SWIR, ≥ 14 K cooler than land around it) plus an open-sea rule (v2).
   - Hand clicks are **not** used for training (Hades, 4 Dec: one reviewer's opinion).
2. **Classifier.** Gradient boosting (scikit-learn `HistGradientBoostingClassifier`) on **65 features** per pixel: the 50 bands as reflectance or brightness temperature, plus ratios, blue excess and 5×5 / 15×15 texture. Trained on 15 tracks; **tracks 05, 09, 13 and 18 are held out**.
3. **Physics gate.** Cold top and thin cloud only where the pixel is cold or carries a water signal; water only where it is dark in NIR/SWIR. Thin-cloud specks under 25 px are removed. Smoke more than 100 px from any physics plume, with no smoke signal of its own, takes its second-best class.
4. **Column rule (Hades).** A cold-top pixel within **200 px (~6.6 km) of the fire mask** is column smoke; every other cold-top pixel is detached cloud. Since 5 Dec this is decided **per pixel**, not per connected cloud body (`selflearn.V2["column_per_pixel"]`).
5. **Fire** is an **interim** physics hot-pixel mask (MODIS-style 3.9 / 11 µm tests; v2: a warm-ground fire must also stand out from its 15×15 surroundings). It overrides every other class. It is not the official v0 fire product.

## How it is graded
No hand labels. Every change was kept only if it improved the lidar on the steering passes and broke no satellite guardrail.

| Referee | Public source | Use |
|---|---|---|
| CPL lidar (ER-2, same flight) | NASA CPL quicklooks | Even passes steer; **odd passes are a hidden test** |
| GOES-18 ADP / ACM / FDC | NOAA, AWS open data | Guardrails: smoke kept, no smoke called clear, cloud confirmed |
| GOES-18 ACHA cloud-top height | NOAA, AWS open data | Never used for tuning |
| VIIRS 375 m active fire (S-NPP, NOAA-20, NOAA-21) | NOAA, AWS open data | Fire check (v2) |

## Results (model v2, per-pixel column rule)
**Sand Creek, lidar agreement:** steering passes 73.2 %, **hidden passes 68.3 %** (the click-tuned model it replaced: 61.4 %).
Hidden passes by lidar class: clear 91.8 %, smoke 68.4 %, thin cloud 44.6 %.

| Check | Score |
|---|---|
| GOES smoke the model also calls smoke (Sand Creek) | 96.7 % |
| Model clear where GOES flags smoke | 0.3 % |
| ACHA high cloud called cloud (Sand Creek) | 27 → 51 % with the thin-cloud rule, no false alarms |
| Against SIT-FUSE, same hidden lidar columns (clusters named by the lidar) | overall 64.4 vs 62.6 %, balanced 67.1 vs 54.1 %; SIT-FUSE better on thin cloud (57 vs 45 %) |

**Other flights, frozen model** (nothing tuned on 20 Aug, 26 Aug or 8 Sep):

| Flight | Scene | Result |
|---|---|---|
| 26-684-00, 20 Aug (blind) | smoky | lidar 46 %; GOES smoke found 77 %; high cloud missed |
| 26-687-00, 26 Aug (blind) | cloudy | lidar 71 %; ACHA high cloud 92 %; 86 % of MASTER fire has a VIIRS fire within 1 km |
| 26-688-00, 28 Aug | active fire | GOES smoke found 80 %; fire precision vs VIIRS 72 → 95 % (v2) |
| 26-692-00, 10 Sep | no smoke, ocean | clear 99 % with v2; ocean is water |
| 26-691-00, 8 Sep (one-time test, Hades's go) | old smoke at 11–12 km, no fire | lidar 21 %: high smoke called clear |

Held-out Sand Creek tracks, share of each track (%):

| track | fire (interim) | column smoke | detached cloud | thin cloud | smoke | land |
|---|---|---|---|---|---|---|
| 05 | 0.6 | 2.2 | 6.1 | 8.8 | 40.3 | 42.1 |
| 09 | 0.8 | 1.6 | 3.1 | 19.7 | 31.1 | 43.8 |
| 13 | 0.7 | 1.2 | 2.9 | 15.3 | 47.9 | 32.0 |
| 18 | 0.6 | 0.2 | 0.2 | 0.3 | 78.9 | 19.9 |

All 19 tracks: `results/flight_summary.json`. Low-confidence pixels: 0.3–3.5 % per track.

## Known limits
- **Thin cloud** is the real gap (45–52 % on the lidar). Knob tuning has stalled; it needs new information.
- **Old high smoke with no fire** (8 Sep) is mostly called clear. The model is built for smoke plumes over an active fire.
- **High cloud on smoky days** (20 Aug) is often missed.
- **Column vs detached cloud is a rule, not a measurement.** Column tops that drift more than 200 px downwind are cut, and their tails become detached cloud (`figures/v2/column_pp_compare.png`).
- Many lidar "misses" are layers too faint for any imager: leaving out top layers weaker than 0.003 sr⁻¹ km⁻¹ at 1064 nm lifts agreement from 65 to 74 %.
- Fire is interim. B31 (3.9 µm) saturates at 299.92 K on part of track 09.

## Files
- `code/`: everything. Main pieces: `selflearn.py` (teacher, classifier, rules), `predict_all.py`, `write_geotiff.py`, `instrument_loop.py` and `v2_eval.py` (grading on Sand Creek), `run_flight.py` + `referee_flight.py` + `viirs_fire.py` (other flights), `column_pp_apply.py`, `build_record.py`.
- The shipped v2 classifier is **not in git** (`*.pkl` is ignored). `code/selflearn.py` retrains it in minutes on CPU; the shipped file is `out/selflearn/model.pkl`, sha256 `ee15449565d0c4fdc97108f508ea6fe51184de2e1dc6e21ba7160ac2fb984923`.
- `results/`: scores and summaries (`v2/`, `blind/`, `colpp/`, `f691*/`, `v2f0828/`, `v2f0910/`, `goes_score.json`, `cpl_score.json`, `sitfuse_vs_model.json`, …).
- `figures/`: contact sheets and comparison pictures (`v2/` for the newest).
- Not in git: L1B granules, class maps and GeoTIFFs (`out/final/`, `out/geotiff/`; index in `results/geotiff_index.json`), hand clicks.

## Reproduce
Inputs are public. Run everything from the repo root; `l1b/` and `out/` are created there and kept out of git.

1. Download the Sand Creek L1B archive, `https://asapdata.arc.nasa.gov/share/INSPYRE/MASTERL1BV01_20260811.tgz` (3,821,902,302 bytes, sha256 `ceb0b990338cf2ea5037ff27ff914275b97047e2a85eba0069de92e053e815f0`), and extract the 19 `MASTERL1B_2668100_*.hdf` granules into `l1b/`. Per-granule hashes are in `manifests/sandcreek_26-681-00_granule_inventory.json`.
2. Run:

```
python -m venv venv && venv\Scripts\pip install -r requirements.lock.txt
venv\Scripts\python -I code\selflearn.py        # train on 15 Sand Creek tracks (CPU, minutes) -> out/selflearn/model.pkl
venv\Scripts\python -I code\predict_all.py      # all 19 tracks -> out/final/
venv\Scripts\python -I code\write_geotiff.py    # -> out/geotiff/ (EPSG:4326, ~33 m)
venv\Scripts\python -I code\v2_eval.py column_pp  # grade on Sand Creek: lidar + GOES guardrails -> out/v2/column_pp/
venv\Scripts\python -I code\run_flight.py "l1b_0828/MASTERL1B_*.hdf" out\f0828 "28 Aug"   # frozen model on another flight
```
Set `selflearn.V2["column_per_pixel"] = 0` to reproduce the per-body v2 maps; all `V2` switches at 0 give model v1.

The SIT-FUSE comparison used `nlahaye/SIT_FUSE@e961d28` with the FIREX-AQ 2019 weights `njlahaye/FIREX_AQ_2019_Fire_Smoke@da6b863` (hashes in `manifests/model_assets.json`).

## Run the app
Local web UI — Oreana / Codegrid styling via FastAPI + static frontend (wraps `code/run_flight.py`; CPU-only):

```
pip install -r requirements.txt
python app.py
```

Open the URL printed in the terminal. Point it at `l1b/` (or upload a `MASTERL1B_*.hdf`), with `out/selflearn/model.pkl` present (`python -I code/selflearn.py` trains it first). `./master-app` is the same entry point.

## History
The repo used to hold the earlier SIT-FUSE work: GPU inference on all 19 tracks, the provisional four-layer map, the v4/v5 SIT-FUSE heads, the 3 December handoff package, Vast.ai run logs and the environment locks. It was removed from the main branch on 5 December 2026 to keep the repo to the current model. Nothing is lost:

- Tag **`archive-2026-12-05`**: the full repo as it was before the cleanup (`git checkout archive-2026-12-05`).
- Tags **`cp1-gpu-inference`** and **`cp2-layers4-v0`**: the first two checkpoints.
