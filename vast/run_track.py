#!/usr/bin/env python3
"""Chunked frozen SIT-FUSE (e961d28 + BN compat, HF da6b863 MASTER) inference on one Fire-D-grid track GeoTIFF.
Per chunk (along the long axis, 2-px halo; model uses 3x3 so cores are exact) it runs upstream get_prediction_dataset +
run_inference(return_embed=True) and stitches into full-track rasters:
  <stem>.heir_id.tif     int32  heir cluster id (parent*100+child), -1 = NoData/edge
  <stem>.heir_prob.tif   float32 max softmax prob of the heir head
  <stem>.pca8.tif        int16 x8  embedding (1000-d) projected on a fixed PCA basis (fit on track 11), scale in metadata
  <stem>.cluster_stats.npz  per heir id: count, sum and sum-of-squares of the 1000-d embedding (float64)
Usage: run_track.py IN.tif OUTDIR --device cuda|cpu [--chunk 1000] [--fit-pca BASIS.npz] [--pca BASIS.npz]"""
import argparse, os, sys, json, time, hashlib, resource
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--device', default='cuda')
ap.add_argument('--chunk', type=int, default=1000); ap.add_argument('--fit-pca'); ap.add_argument('--pca'); ap.add_argument('--batch', type=int, default=20000)
ap.add_argument('--template', default='/workspace/mf/scripts/ref_template.yaml'); ap.add_argument('--no-embed', action='store_true')
a = ap.parse_args()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8'); os.environ['SITFUSE_MP_NORM'] = 'batch'
import torch
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True, warn_only=True)
from osgeo import gdal; gdal.UseExceptions()
from sit_fuse.utils import read_yaml
from sit_fuse.inference.generate_output import prep_model, run_inference
from sit_fuse.datasets.dataset_utils import get_prediction_dataset
t0 = time.time(); os.makedirs(a.out, exist_ok=True); stem = os.path.basename(a.inp).rsplit('.', 1)[0]
use_gpu = a.device == 'cuda'
mdir = '/workspace/mf/runs/_model'; os.makedirs(mdir, exist_ok=True)
for n, t in [('encoder_scaler.pkl', '/workspace/mf/models/hf_da6b863/MASTER/encoder_scaler.pkl'), ('wandb_dbn', '/workspace/mf/models/hf_da6b863/MASTER/model_weights/wandb_dbn')]:
    if not os.path.lexists(os.path.join(mdir, n)): os.symlink(t, os.path.join(mdir, n))
yml = read_yaml(a.template); yml['output']['out_dir'] = mdir; yml['output']['geo_output'] = False
yml['compute'] = {'use_gpu': use_gpu, 'inference_batch_size': a.batch}; yml['data']['num_loader_workers'] = 0
model = prep_model(yml)
src = gdal.Open(a.inp); W, H = src.RasterXSize, src.RasterYSize; gt = src.GetGeoTransform(); prj = src.GetProjection()
heir = np.full((H, W), -1, np.int32); prob = np.zeros((H, W), np.float32)
pca = None
if a.pca: z = np.load(a.pca); pca = (z['mean'], z['comps'], z['scale'])
pcaimg = np.zeros((8, H, W), np.int16) if (pca is not None and not a.no_embed) else None
stats = {}; fit_samples = []
along_x = W >= H; L = W if along_x else H; halo = 2; chunks = []
for c0 in range(0, L, a.chunk):
    c1 = min(L, c0 + a.chunk); r0, r1 = max(0, c0 - halo), min(L, c1 + halo); chunks.append((c0, c1, r0, r1))
log = {'input': a.inp, 'size': [W, H], 'device': a.device, 'torch': torch.__version__, 'cuda': torch.version.cuda,
       'gpu': torch.cuda.get_device_name(0) if use_gpu else None, 'chunks': []}
rng = np.random.default_rng(11)
for (c0, c1, r0, r1) in chunks:
    tc = time.time()
    win = [r0, 0, r1 - r0, H] if along_x else [0, r0, W, r1 - r0]
    ctif = os.path.join(a.out, f'_chunk_{stem}_{c0}.tif'); gdal.Translate(ctif, src, srcWin=win)
    yml['data']['files_test'] = [ctif]
    data, _ = get_prediction_dataset(yml, ctif)
    rec = {'core': [c0, c1], 'read': [r0, r1]}
    if data is None or data.data_full is None:
        rec['valid'] = 0; log['chunks'].append(rec); os.remove(ctif); continue
    out, emb, pr = run_inference(data, model, use_gpu, a.out, stem, return_embed=not a.no_embed, batch_size=a.batch)
    coord = data.targets_full.astype(np.int64); li, si = (1, 2) if coord.shape[1] > 2 else (0, 1)
    ln, sm = coord[:, li], coord[:, si]
    lab = out.numpy().reshape(-1).astype(np.int64); pv = pr.numpy().reshape(-1)
    if along_x: gx, gy = sm + r0, ln
    else: gx, gy = sm, ln + r0
    core = ((gx >= c0) & (gx < c1)) if along_x else ((gy >= c0) & (gy < c1))
    heir[gy[core], gx[core]] = lab[core]; prob[gy[core], gx[core]] = pv[core]
    if emb is not None:
        E = emb.numpy()[core].astype(np.float64); lc = lab[core]
        for u in np.unique(lc):
            m = lc == u; e = E[m]
            s = stats.setdefault(int(u), [0, np.zeros(E.shape[1]), np.zeros(E.shape[1])]); s[0] += int(m.sum()); s[1] += e.sum(0); s[2] += (e * e).sum(0)
        if a.fit_pca:
            k = min(20000, E.shape[0]); fit_samples.append(E[rng.choice(E.shape[0], k, replace=False)])
        if pcaimg is not None:
            P = ((E - pca[0]) @ pca[1].T) / pca[2]
            pcaimg[:, gy[core], gx[core]] = np.clip(np.round(P * 1000), -32767, 32767).astype(np.int16).T
    rec.update({'valid': int(core.sum()), 'sec': round(time.time() - tc, 2)}); log['chunks'].append(rec); print(json.dumps(rec), flush=True)
    del data, out, emb, pr; os.remove(ctif)
if a.fit_pca and fit_samples:
    X = np.concatenate(fit_samples); mu = X.mean(0); U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    comps = Vt[:8]; proj = (X - mu) @ comps.T; sc = proj.std(0) / 8.0   # int16 = round(z*1000) covers +-32 sd... safe
    if comps[0].sum() < 0: pass
    for i in range(8):                       # deterministic sign
        if comps[i][np.argmax(np.abs(comps[i]))] < 0: comps[i] *= -1
    proj = (X - mu) @ comps.T; sc = proj.std(0)
    np.savez(a.fit_pca, mean=mu, comps=comps, scale=sc, explained=(S[:8] ** 2) / (S ** 2).sum(), n=X.shape[0])
    log['pca_fit'] = {'n': int(X.shape[0]), 'explained': ((S[:8] ** 2) / (S ** 2).sum()).tolist()}
drv = gdal.GetDriverByName('GTiff'); co = ['COMPRESS=DEFLATE', 'TILED=YES', 'PREDICTOR=2', 'BIGTIFF=IF_SAFER']
def wr(name, arr, dt, nd, meta):
    p = os.path.join(a.out, name); b = arr.shape[0] if arr.ndim == 3 else 1
    d = drv.Create(p, W, H, b, dt, co if dt != gdal.GDT_Float32 else ['COMPRESS=DEFLATE', 'TILED=YES', 'PREDICTOR=3'])
    d.SetGeoTransform(gt); d.SetProjection(prj); d.SetMetadata(meta)
    for i in range(b):
        x = d.GetRasterBand(i + 1); x.WriteArray(arr[i] if b > 1 else arr); x.SetNoDataValue(nd)
    d = None; return p
meta = {'model': 'HF njlahaye/FIREX_AQ_2019_Fire_Smoke@da6b863 MASTER', 'code': 'SIT_FUSE e961d28 + BN compat patch', 'device': a.device, 'source': os.path.basename(a.inp)}
outs = [wr(stem + '.heir_id.tif', heir, gdal.GDT_Int32, -1, {**meta, 'encoding': 'parent*100+child; -1 NoData'}),
        wr(stem + '.heir_prob.tif', prob, gdal.GDT_Float32, 0, meta)]
if pcaimg is not None: outs.append(wr(stem + '.pca8.tif', pcaimg, gdal.GDT_Int16, -32768, {**meta, 'encoding': 'round(1000*((emb-mean)@comps.T)/scale), basis pca_basis_track11.npz'}))
if stats:
    ids = np.array(sorted(stats)); np.savez_compressed(os.path.join(a.out, stem + '.cluster_stats.npz'), ids=ids, count=np.array([stats[i][0] for i in ids]),
        sum=np.stack([stats[i][1] for i in ids]), sumsq=np.stack([stats[i][2] for i in ids])); outs.append(os.path.join(a.out, stem + '.cluster_stats.npz'))
log.update({'valid_px': int((heir >= 0).sum()), 'n_clusters': int(len(np.unique(heir[heir >= 0]))), 'elapsed_s': round(time.time() - t0, 1),
            'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            'peak_vram_mb': torch.cuda.max_memory_allocated() / 2 ** 20 if use_gpu else None,
            'outputs': {os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in outs}})
json.dump(log, open(os.path.join(a.out, stem + '.runlog.json'), 'w'), indent=1); print(json.dumps({k: v for k, v in log.items() if k != 'chunks'}))
