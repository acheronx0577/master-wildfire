<img src="figures/flight_contact_sheet.png" alt="Sand Creek MASTER flight: true colour, class map, and CPL lidar quicklook by track" width="1012">

# MASTER Wildfire Segmentation

**Tell column smoke from detached cloud over an active fire.** This repository is an independent student project: a per-pixel segmentation pipeline for NASA MASTER airborne imagery during the 2026 INSPYRE Sand Creek fire (flight **26-681-00**). It labels every swath pixel as interim fire, **column smoke** (the full bright plume column, turret tops included), detached cloud, thin cloud veil, smoke, land, water, or not classified when the sun angle is outside training.

It is not an official NASA or JPL product.

[Source](https://github.com/acheronx0577/master-wildfire) · [Decision log](FINDINGS.md)

Python 3 · scikit-learn · NASA MASTER L1B (50 bands) · graded with CPL + GOES-18 + VIIRS

## What's new

The shipped model is **model v2** with the **per-pixel column rule** (5 December 2026). Earlier SIT-FUSE work lives in git history; see [History](#history).

- **Model v2** (`code/selflearn.py`, `V2` defaults): contextual interim fire mask, column smoke tied to the fire mask (not bare hot ground), open-ocean water rule, solar-zenith guard (`SZA_MAX = 75.1`°).
- **Column rule (per pixel):** a cold 11 µm top within **200 px (~6.6 km)** of the dilated interim fire mask is **column smoke**; every other cold top in the same connected body is **detached cloud**. Detached puffs stay cloud; the bright white column rooted on the fire is smoke end to end.
- **Training flight only for fitting:** Sand Creek **26-681-00**, 11 August 2026, **19** L1B tracks. Tracks **05, 09, 13, and 18** are held out. Other flights are frozen-model tests only.
- **Grading without hand labels:** changes are accepted only when they improve CPL lidar agreement on **even** steering passes and pass GOES-18 guardrails; **odd** passes are the hidden test (`code/instrument_loop.py`, `code/v2_eval.py`).
- **Full numbers:** [`FINDINGS.md`](FINDINGS.md) is the dated decision log. Summaries and metrics are under `results/` (including `results/v2/column_pp/metrics.json` for the current Sand Creek score).

## Problem

During a pyrocumulus event, MASTER sees a bright white column above the fire, detached cumulus, thin veil aloft, and smoke at multiple heights, often in the same swath line. For analysis and mapping you need consistent classes at **native swath resolution** (~33 m geolocation in exported GeoTIFFs), not only a binary smoke mask.

**Labeling convention (project policy):**

- The **entire bright column connected to the fire plume**, including turret tops, is **column smoke**, not cloud.
- **Detached cloud** is used only for cold tops that are **clearly separate** from that column (distance from interim fire, per-pixel rule).
- **Interim fire** is a physics hot-pixel mask for visualization and column proximity; it is **not** the official MASTER fire product.

Pixels with solar zenith **> 75°** are **not classified** (outside the Sand Creek training range; see `selflearn.SZA_MAX` in `code/selflearn.py`).

## Data

| Source | What this repo uses | Where |
|---|---|---|
| **NASA MASTER L1B** | 50 bands per pixel (reflectance and brightness temperature); Sand Creek archive **3,821,902,302** bytes, sha256 `ceb0b990338cf2ea5037ff27ff914275b97047e2a85eba0069de92e053e815f0` | Public ASAP: `https://asapdata.arc.nasa.gov/share/INSPYRE/MASTERL1BV01_20260811.tgz`; granule hashes in `manifests/sandcreek_26-681-00_granule_inventory.json` |
| **CPL lidar** (ER-2, same flight) | Feature-type quicklooks; even passes steer tuning, odd passes score | Decoded in `code/cpl_referee.py`; scores in `results/cpl_score.json` |
| **GOES-18 ABI L2** | ADP smoke, ACM cloud mask, FDC fire; ACHA cloud-top height for independent cloud checks (never used for tuning) | `noaa-goes18` on AWS; `results/goes_score.json`, `results/acha_compare.json` |
| **VIIRS 375 m active fire** | S-NPP, NOAA-20, NOAA-21 EDR on AWS | `code/viirs_fire.py`; per-flight JSON under `results/blind/` and `results/v2f0828/` |
| **SIT-FUSE (comparison)** | FIREX-AQ 2019 weights, CPU encode | `manifests/model_assets.json`; comparison in `results/sitfuse_vs_model.json` |

L1B granules, full class rasters, and hand-click exports are **not** in git. The trained classifier pickle is **not** in git (`*.pkl` ignored); retrain with `code/selflearn.py` (CPU, minutes) to `out/selflearn/model.pkl`.

## Method

```mermaid
flowchart LR
  L1B[NASA MASTER L1B HDF] --> PHY[Physics teacher labels]
  PHY --> FEAT[65 features per pixel]
  FEAT --> GBM[HistGradientBoostingClassifier]
  GBM --> GATE[Physics gates + plume guard]
  GATE --> COL[Per-pixel column rule]
  COL --> OUT[Class maps + GeoTIFF]
  CPL[CPL even passes] --> LOOP[Instrument loop / v2_eval]
  GOES[GOES-18 guardrails] --> LOOP
  LOOP --> PHY
  REF[CPL odd + blind flights] --> SCORE[results/*.json]
```

### 1. Physics teacher (`code/selflearn.py`)

Independent threshold tests label pixels only where they agree; edges and ambiguous pixels stay unlabelled. Hand clicks are **not** used for training (`W_CLICK = 0` in shipped defaults). Examples:

- **Cold top** (candidate cloud column / detached): BT 11.2 µm **< 278 K** and 1.93 µm reflectance **> 0.02**.
- **Thin cloud veil:** BT11−BT12 **> 1.8 K**, 1.93 µm **> 0.018**, 280-290 K; plus thin cloud over smoke using 1.88 µm and 5.26 µm depression (`TEACH.veil2_r188 > 0.022` in the instrument-loop champion).
- **Smoke:** thick ratio tests or **thin smoke** via per-track blue excess **> 0.045** above clear land.
- **Land / water:** spectral land tests; lake and open-sea branches in v2.

### 2. Classifier

**HistGradientBoostingClassifier** (scikit-learn) on **65** features: all **50** bands, band ratios, blue excess, and 5×5 / 15×15 texture (`features()` in `code/selflearn.py`). Trained on **15** Sand Creek tracks; **05, 09, 13, 18** held out.

### 3. Gates and column rule

- Cold tops and veil only where physics allows; water only near confirmed water bodies; veil specks **< 25 px** removed; smoke **> 100 px** from any physics plume without its own smoke signal reverts to second-best class.
- **Column rule:** `COLUMN_RADIUS_PX = 200`; with `V2["column_per_pixel"] = 1`, each cold top is column smoke or detached cloud by **distance to interim fire**, not by whole-cloud body (`apply_rule` in `code/selflearn.py`).

### 4. How changes are accepted

`code/instrument_loop.py` and `code/v2_eval.py` require CPL **even-pass** improvement and GOES guardrails (smoke found, clear-not-smoke, cloud confirmation, etc.). Odd CPL passes and blind flights (`code/blind_test.sh`, `results/blind/`) are reported but do not alone justify tuning.

## Results

### Sand Creek (training flight), model v2 + per-pixel column

From `results/v2/column_pp/metrics.json` (also `results/v2/column_pp/summary.json`):

| Metric | Value |
|---|---:|
| CPL agreement, even passes (steering) | **73.2 %** |
| CPL agreement, odd passes (hidden) | **68.3 %** |
| CPL odd, clear | **91.8 %** |
| CPL odd, aerosol (smoke) | **68.4 %** |
| CPL odd, cloud (thin cloud target) | **44.6 %** |
| GOES smoke pixels with ≥25 % MASTER smoke | **96.7 %** |
| GOES smoke among ABI pixels MASTER calls ≥90 % clear | **0.3 %** |
| GOES-18 ACHA high cloud (≥5 km) called cloud (`results/acha_compare.json`, shipped row) | **32 / 63 (50.8 %)**; **0** false alarms on no-cloud pixels |
| vs SIT-FUSE, same odd CPL columns (`results/sitfuse_vs_model.json`) | overall **64.4 %** vs **62.6 %**; balanced **67.1 %** vs **54.1 %**; SIT-FUSE higher on thin cloud (**57.0 %** vs **44.6 %**) |

Many CPL “misses” are lidar layers fainter than passive imagery can see: with 1064 nm backscatter **≥ 0.003 sr⁻¹ km⁻¹**, agreement rises to **73.6 %** overall and **85.2 %** on aerosol (`results/cpl_strength_score.json`, `min_strength_0.003`).

Held-out track class shares (%) from the same metrics file:

| Track | Interim fire | Column smoke | Detached cloud | Thin veil | Smoke | Land |
|---:|---:|---:|---:|---:|---:|---:|
| 05 | 0.61 | 2.17 | 6.07 | 8.80 | 40.26 | 42.08 |
| 09 | 0.78 | 1.59 | 3.06 | 19.67 | 31.06 | 43.82 |
| 13 | 0.68 | 1.24 | 2.91 | 15.27 | 47.91 | 31.99 |
| 18 | 0.63 | 0.17 | 0.20 | 0.27 | 78.87 | 19.86 |

Low-confidence pixels (< 0.6): **0.30-0.84 %** on those tracks (`results/v2/column_pp/metrics.json`, `lowconf`). All 19 tracks: `results/flight_summary.json`.

### Frozen model on other flights (not tuned on these scenes)

| Flight | Scene (CPL top share) | CPL all columns agree % (`referees.json`) | Other checks |
|---|---|---:|---|
| **26-684-00**, 20 Aug | smoke **84.9 %** aerosol (`results/blind/f0820_v2/referees.json`) | **33.1 %** balanced **29.9 %**; classified columns **46.4 %** | GOES smoke found **77.2 %**; ACHA high-cloud hit **0 / 16** |
| **26-687-00**, 26 Aug | cloud **91.2 %** (`results/blind/f0826_v2/referees.json`) | **71.1 %** balanced **64.8 %**; CPL cloud class **75.3 %** | GOES detached cloud confirmed **91.6 %**; ACHA high-cloud hit **92.3 %** |
| **26-688-00**, 28 Aug | fire / smoke plumes (`results/v2f0828/referees.json`) | **30.0 %** all columns (diffuse aerosol aloft) | GOES smoke found **80.3 %**; ACHA high-cloud hit **93.5 %** |
| **26-692-00**, 10 Sep | smoke-free, ocean (`results/v2f0910/referees.json`) | **36.4 %** all; CPL **clear 99.2 %** | GOES cloud confirmed **89.6 %**; open ocean **water** on tracks 06-09 (e.g. track **09**: **90.45 %** water, `results/v2f0910/summary.json`) |

**Known limits** (see [`FINDINGS.md`](FINDINGS.md)): thin cloud over smoke (**44.6 %** on hidden CPL cloud columns, `results/v2/column_pp/metrics.json`); high cloud on smoky 20 Aug; aged high smoke without active fire (8 Sep one-time test **20.6 %** CPL overall in `FINDINGS.md`); column tails **> 200 px** downwind become detached cloud (`figures/v2/column_pp_compare.png`).

## Figures

**Figure 1.** Sand Creek contact sheet: true colour, model classes, and CPL lidar context (`figures/flight_contact_sheet.png`).

<p align="center">
  <img src="figures/cpl_vs_master.png" alt="Figure 2. CPL lidar feature type vs MASTER majority class along nadir" width="1012">
</p>

**Figure 2.** CPL vs model agreement along the flight line (`figures/cpl_vs_master.png`).

<p align="center">
  <img src="figures/v2/column_pp_compare.png" alt="Figure 3. Per-body vs per-pixel column rule on Sand Creek" width="1012">
</p>

**Figure 3.** Per-pixel column rule: cold tops within 200 px of fire stay column smoke; farther tops in the same body become detached cloud (`figures/v2/column_pp_compare.png`).

<p align="center">
  <img src="figures/t09_physmask_1600.png" alt="Figure 4. Track 09 physics teacher and classes near the pyrocumulus column" width="1012">
</p>

**Figure 4.** Track 09: column smoke following the plume, detached puffs, and veil (`figures/t09_physmask_1600.png`).

<p align="center">
  <img src="figures/goes_vs_master.png" alt="Figure 5. GOES-18 ABI flags vs MASTER class fractions" width="1012">
</p>

**Figure 5.** GOES-18 guardrails vs MASTER (`figures/goes_vs_master.png`).

<p align="center">
  <img src="figures/progress_2026-12-04.png" alt="Figure 6. Project progress snapshot 4 December 2026" width="1012">
</p>

**Figure 6.** Progress snapshot recorded in the repo (`figures/progress_2026-12-04.png`).

## Stack

Versions are pinned in `requirements.lock.txt` (excerpt).

| Layer | Technology |
|---|---|
| Language | Python 3 |
| Arrays / IO | NumPy **2.5.5**, h5py **3.16.0**, pyhdf **0.11.7**, rasterio **1.5.2** |
| Machine learning | scikit-learn **1.9.1** (`HistGradientBoostingClassifier`) |
| Plotting / figures | matplotlib **3.11.2**, scikit-image **0.26.0** |
| Optional comparison encode | PyTorch **2.15.0+cpu** (SIT-FUSE path only) |
| Grading | CPL quicklook decode, GOES-18 on `noaa-goes18`, VIIRS on NOAA open buckets |

Training and inference for the shipped model run on **CPU** in minutes (`FINDINGS.md`, `results/stability.json`: held-out map agreement **98.91-99.25 %** across three random seeds).

## Quick start

```sh
git clone https://github.com/acheronx0577/master-wildfire.git
cd master-wildfire
```

Sand Creek L1B inputs are public. From the repo root, `l1b/` and `out/` are created locally and stay out of git.

```sh
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.lock.txt
```

```sh
# 1) Download MASTERL1BV01_20260811.tgz (see manifests/sandcreek_26-681-00_granule_inventory.json)
#    Extract 19 MASTERL1B_2668100_*.hdf into l1b/

python -I code/selflearn.py              # train -> out/selflearn/model.pkl
python -I code/predict_all.py            # 19 tracks -> out/final/
python -I code/write_geotiff.py        # EPSG:4326 ~33 m -> out/geotiff/
python -I code/v2_eval.py column_pp    # Sand Creek metrics -> out/v2/column_pp/
python -I code/run_flight.py "l1b_0828/MASTERL1B_*.hdf" out/f0828 "28 Aug"   # frozen model, another flight
```

Set `selflearn.V2["column_per_pixel"] = 0` before `predict_all.py` to reproduce per-**body** column maps. Set all `V2` flags to `0` for model v1 behaviour (`code/selflearn.py`).

<details>
<summary>Reproducing SIT-FUSE comparison and blind tests</summary>

SIT-FUSE comparison (optional):

- Code pin: `nlahaye/SIT_FUSE@e961d28` (`manifests/model_assets.json`)
- Weights: `njlahaye/FIREX_AQ_2019_Fire_Smoke@da6b863` (hashes in the same manifest)
- Script: `code/sitfuse_vs_model.py` → `results/sitfuse_vs_model.json`

Blind flights (frozen v2, run once per flight):

```sh
bash code/blind_test.sh
```

Outputs: `results/blind/f0820_v2/`, `results/blind/f0826_v2/`, etc.

</details>

<details>
<summary>Repository layout</summary>

| Path | Role |
|---|---|
| `code/selflearn.py` | Teacher, features, train, predict, column rule |
| `code/predict_all.py`, `code/write_geotiff.py` | Whole-flight maps and GeoTIFF export |
| `code/instrument_loop.py`, `code/v2_eval.py` | Instrument-graded tuning |
| `code/run_flight.py`, `code/referee_flight.py` | Apply frozen model + score any flight |
| `results/` | JSON metrics, blind summaries, figures inputs |
| `figures/` | Contact sheets and comparisons checked into git |
| `FINDINGS.md` | Full dated decision log |

</details>

## Run the app
Local web UI: Oreana / Codegrid styling via FastAPI + static frontend (wraps `code/run_flight.py`; CPU-only):

```
pip install -r requirements.txt
python app.py
```

Open the URL printed in the terminal. Point it at `l1b/` (or upload a `MASTERL1B_*.hdf`), with `out/selflearn/model.pkl` present (`python -I code/selflearn.py` trains it first). `./master-app` is the same entry point.

## History

Tag **`archive-2026-12-05`**: repository snapshot before trimming to the current CPU model (includes earlier SIT-FUSE GPU work, v4/v5 heads, and run logs). Tags **`cp1-gpu-inference`** and **`cp2-layers4-v0`**: earlier checkpoints. Nothing was deleted from git history.

## Credits

Independent student project (Hades / [acheronx0577](https://github.com/acheronx0577)). Not an official NASA, JPL, or INSPYRE endorsement.

- **NASA MASTER** L1B data via [ASAP](https://asapdata.arc.nasa.gov/share/INSPYRE/) (campaign INSPYRE 2026).
- **CPL** quicklooks from the University of Iowa INSPYRE pages referenced in `code/cpl_referee.py`.
- **GOES-18** and **VIIRS** products via NOAA open data on AWS.
- **SIT-FUSE** comparison assets: `nlahaye/SIT_FUSE` and Hugging Face weights cited in `manifests/model_assets.json`.
- Code in this repository: MIT license ([LICENSE](LICENSE)).

For every metric named in a paper or portfolio bullet, cite the matching file under `results/` or the section in [`FINDINGS.md`](FINDINGS.md).