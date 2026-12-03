# Checkpoint v5 — 2026-12-03

SIT-FUSE frozen encoder + light MLP head (v4) and the v5 blend (keep v0 smoke inside the plume, use the v4 head on clear land and plume edges). Portable CPU/GPU/auto runner included.

Flight: **26-681-00** only (Sand Creek, 11 August 2026). Flight **26-691-00** is not in this checkpoint and must not be added.

## What's in this folder

| Path | What |
| --- | --- |
| `portable/` | Inference package: `predict.py`, `blend_v5.py`, `model.py`, `head_state.pt`, `head.onnx`, cluster table JSON/CSV, `v4_context.yaml`, `requirements.txt`, README, tests (see `portable/README.md`) |
| `scripts/v2` `scripts/v3` `scripts/v4` | Build/eval scripts used to reproduce v2–v5 on the project machine (hardcoded `/workspace/master-fire/...` paths; need the working tree, not just this folder) |
| `scripts/v4_plan/referee_eval.py` | Independent GOES/HMS referee scorer used in the v4/v5 tables |
| `RESULTS_v5.md` | Scores, blend rules, and caveats (also `RESULTS_v4.md`) |
| `metrics/` | Held-out metrics JSON (v3/v4/v5), training log, pixel-count/share JSON, class codes, blend params |
| `figures/` | True-colour \| v0 \| v3 \| v4 and true-colour \| v0 \| v3 \| v4 \| v5 for held-out tracks 09, 13, 18 |
| `SHA256SUMS.txt` | Hashes of every file in this checkpoint folder |

How to run the portable head (Linux / Windows / macOS) is in `portable/README.md`.

## What was excluded (and where it lives)

Git LFS is **not** set up on this repo, and nothing over 50 MB is committed. Left on the project machine at `/workspace/master-fire/`:

- Per-track class rasters (`.tif`) for v0/v2/v3/v4/v5 — `vast_run_26-681-00/{layers4,v2,v3,v4,v4/v5}/tracks/`
- MASTER L1B granules and derived band stacks — `data/`, `bg_26-681-00/`, `bg_tir_26-681-00/`, `bg_extra_26-681-00/`
- SIT-FUSE run products (heir_id, pca8, embeddings) — `vast_run_26-681-00/runs/`
- GOES-18 / HMS referee downloads and full-track `.npz` — `/workspace/master-fire/v4_plan/refs/` and `v4_plan/referee/`
- The frozen SIT-FUSE encoder weights (Hugging Face FIREX-AQ 2019) — `models/`
- The public website — `/workspace/wildfire-showcase/` (separate repo; never copied here)

Hades's 52 labels stay in the working tree (`labeler/hades_labels_1126pm.json`) and were used only as evaluation (track 09 remained held-out).
