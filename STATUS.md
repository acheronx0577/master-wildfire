> **Historical (2 Dec 2026).** The current model and its results are in [`rebuild/2026-12-03/README.md`](rebuild/2026-12-03/README.md).

# MASTER Wildfire Project: Where We Are (Dec 2, 2026, 10:05 PM PT)

## Goal
Use NASA's MASTER airborne imagery of the Sand Creek fire (flight 26-681-00, Aug 11, 2026) to automatically map **land, fire, smoke and cloud** as separate color layers, using the published SIT-FUSE model.

## Done so far
1. **Setup (Phase 1, my computer)**
   - Pinned SIT-FUSE (commit e961d28) and its FIREX-AQ 2019 fire/smoke model (Hugging Face njlahaye, da6b863).
   - Fixed a code incompatibility so the 2019 checkpoint loads (compat patch).
   - Built the data ingest for all 19 flight tracks.
2. **GPU run (Vast.ai, Quadro RTX 6000)**
   - Ran the frozen model on all 19 tracks in about 38 minutes, with no errors.
   - Cost about $0.18. The instance was destroyed afterwards, and $3.61 credit is left.
   - The results (865 MB) were copied back and all hash checks pass.
   - GPU vs CPU results differ on only 3 of 884,069 pixels on the test crop.
3. **Pictures**
   - Overview of all 19 tracks, close-ups of tracks 9, 10 and 11, the smoke-problem chart, and a parity check.

## What we found
- **Fire looks good.** The detected fire lines up with the glowing fire front in every track, growing from about 26k pixels (track 1) to about 38k pixels (track 10). This is not validated yet, because there's no independent ground truth.
- **Smoke is broken.** The original cluster-to-label table from the 2019 fire calls 98–100% of every track smoke, even clear green land.

## Doing now (Phase 3)
- Building our own cluster-to-class table from labelled sample spots, using standard spectral band rules for fire, smoke, cloud and land.
- Light training on top, but only if it clearly beats the table, checked on held-out tracks.
- **4 separate layers: LAND, FIRE, SMOKE, CLOUD.** Burn scar sits inside land for now. Each layer gets its own color, mask file and on/off toggle, plus a combined view and a simple HTML viewer.
- Before vs after pictures (original mapping vs ours) for every track.
- Everything runs on my computer. If real GPU training is needed, it uses an RTX 5090 and the instance is destroyed after use.

## Rules we're keeping
- Never touch the Sept 8 flight (26-691-00).
- Every number comes from the data, and labels are called spectral-rule labels, not expert labels.
- No GPU left running when idle.

## Where things live (on my computer)
- `/workspace/master-fire/RESULTS.md`: full technical log
- `/workspace/master-fire/vast_run_26-681-00/`: GPU outputs and figures
- `/workspace/master-fire/phase3/`: smoke fix and layered maps (in progress)

- 2026-12-03: checkpoint 3 at `checkpoints/v5_2026-12-03/` (v4 head + v5 blend + portable runner). Details in that folder’s README and RESULTS_v5.md.
