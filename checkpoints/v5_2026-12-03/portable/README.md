# SIT-FUSE v4 head — portable inference package
Small MLP head (3-model ensemble, 23 features -> LAND/WATER/SMOKE/CLOUD/BURN) on top of frozen SIT-FUSE embeddings (pca8) + MASTER band features, plus the SIT-FUSE per-cluster relabel table. FIRE is never predicted by the head: pass the v0 fire mask (`--fire-mask`) to keep it frozen. Class codes: 10 LAND, 11 burn scar, 15 WATER, 20 FIRE, 30 SMOKE, 40 CLOUD, 255 nodata.
Files: `predict.py` (CLI), `model.py`, `head_state.pt` (plain torch tensors, loads with weights_only=True), `head.onnx`, `cluster_table.json` / `v4_context.yaml` (relabel table), `blend_v5.py` (optional v5 blend), `model_config.json` (feature order), `requirements.txt`, `tests/`.
**Input** = a 23-feature array in the order in `model_config.json` (H,W,23) `.npy` or 23-band GeoTIFF. Producing the features from MASTER L1B needs the full SIT-FUSE/MASTER pipeline (`src/export_features.py`, box only); the package starts from features.

## Devices
`--device auto` picks CUDA > Apple MPS > CPU. `cpu|cuda|mps` forces one; if it is not available the run falls back to CPU with a warning (no crash). **Hybrid mode is always on** for GPU devices: the raster is cut into row tiles (`--tile-rows`, default 512); on GPU out-of-memory the tile is halved and retried; on any other GPU error (missing op, driver) that tile runs on CPU. The run log (`*_runlog.json`) records device used, OOM splits and CPU-fallback tiles. `--backend onnx` runs the same model through onnxruntime (CUDA provider on NVIDIA if onnxruntime-gpu is installed, CoreML on Mac, else CPU).

## Run
```
python predict.py --features feats.npy --out out --device auto
python predict.py --features feats.npy --out out --device auto --fire-mask class4_v0.tif --heir heir_id.tif   # + table map out_table.npy
python predict.py --features feats.npy --out out --backend onnx --device cpu
python blend_v5.py --v0 class4_v0.tif --v4 out_class.npy --conf out_conf.npy --v3 class5_v3_filled.tif --out v5.tif
python tests/parity_test.py tests/sample_feats.npy       # self-test
```
### Linux
`python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt` (NVIDIA GPU: install the CUDA torch build from pytorch.org instead of the CPU one), then run above.
### macOS (Apple Silicon)
Same as Linux; `pip install -r requirements.txt`. `--device auto` uses MPS; `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically so unsupported ops fall back to CPU.
### Windows (e.g. MSI laptop with NVIDIA GPU)
PowerShell: `py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt` then, for the GPU, `pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu128` (pick the CUDA index matching your driver at pytorch.org/get-started/locally). Check with `python -c "import torch;print(torch.cuda.is_available())"`, then `python predict.py --features feats.npy --out out --device auto`. If torch cannot see the GPU, auto uses CPU and tells you.

## What was and was not tested (honest)
Tested on Linux x86_64 CPU only (this box has no GPU): `tests/parity_output_track09.txt`, `tests/parity_output_table_blend.txt`. The GPU/MPS code paths (device move, OOM split, CPU fallback) were exercised with a **simulated** failing device on CPU, not on real CUDA/MPS hardware; Windows and macOS were not run. Please run `tests/parity_test.py` on the MSI/Mac; on GPU expect probabilities equal within ~1e-5 (not bit-identical) with identical classes except rare ties.
