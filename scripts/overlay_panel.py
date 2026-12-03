#!/usr/bin/env python3
"""Same-grid review panel: false color, BT ~3.9um, raw heir cluster IDs, predicted fire/smoke (upstream mapping),
reference masks if given, error map. Also reports mapping-list overlap and thermal sanity of predicted fire.
Usage: overlay_panel.py RAD_firedgrid.tif CLUST.tif MAPPED_DIR MAPPING_YAML OUT.png [SMOKE_REF FIRE_REF]"""
import sys, json, yaml, numpy as np
from osgeo import gdal; gdal.UseExceptions()
import matplotlib; matplotlib.use('agg'); import matplotlib.pyplot as plt
rad, clust, md, my, out = sys.argv[1:6]; refs = sys.argv[6:8] if len(sys.argv) > 7 else None
R = gdal.Open(rad); A = R.ReadAsArray().astype(np.float32); valid = (A != -9999).all(0); A[:, ~valid] = np.nan
def st(x):
    a, b = np.nanpercentile(x, [2, 98]); return np.clip((x - a) / (b - a), 0, 1)
rgb = np.dstack([st(A[20]), st(A[11]), st(A[0])]); rgb[~valid] = 1   # B21 2.16, B12 1.60, B1 0.46 um (1-based)
lam = 3.8995; L = np.where(A[30] > 0, A[30], np.nan); T = 1.4387752e4 / (lam * np.log1p(1.191042e8 / (lam ** 5 * L)))
C = gdal.Open(clust).ReadAsArray().astype(float); C[~valid] = np.nan
pf = gdal.Open(md + '/pred_fire.tif').ReadAsArray(); ps = gdal.Open(md + '/pred_smoke.tif').ReadAsArray()
y = yaml.safe_load(open(my)); cl = {n: set(np.round(np.array(c) * 1000).astype(int).tolist()) for n, c in zip(y['context']['name'], y['context']['clusters'])}
info = {'mapping_overlap': {f'{a}&{b}': len(cl[a] & cl[b]) for a in cl for b in cl if a < b},
        'pred_fire_px': int((pf == 1).sum()), 'pred_fire_BT39_gt_400K_frac': float(np.nanmean(T[pf == 1] > 400)) if (pf == 1).any() else None,
        'BT39_gt_400K_px': int(np.nansum(T > 400)), 'BT39_gt_400K_in_pred_fire_frac': float(np.nanmean(pf[T > 400] == 1)) if np.nansum(T > 400) else None,
        'pred_smoke_frac_of_valid': float((ps == 1).sum() / valid.sum())}
n = 7 if refs else 5
f, ax = plt.subplots(1, n, figsize=(4.2 * n, 5), dpi=120)
ax[0].imshow(rgb); ax[0].set_title('False color B21/B12/B1')
ax[1].imshow(T, cmap='inferno', vmin=np.nanpercentile(T, 1), vmax=min(600, np.nanmax(T))); ax[1].set_title('BT B31 3.90um (K)')
rng = np.random.default_rng(0); ids = np.unique(C[np.isfinite(C)]); lut = {v: i for i, v in enumerate(ids)}
cols = rng.random((len(ids), 3)); ci = np.full(C.shape + (3,), 1.0)
fin = np.isfinite(C); ci[fin] = cols[np.vectorize(lut.get)(C[fin])]; ax[2].imshow(ci); ax[2].set_title(f'raw heir cluster IDs (n={len(ids)})')
def ov(m, col):
    o = rgb.copy() * 0.6; o[m == 1] = col; o[m == 255] = 1; return o
ax[3].imshow(ov(pf, [1, 0.1, 0])); ax[3].set_title(f"pred fire (upstream map) {info['pred_fire_px']} px")
ax[4].imshow(ov(ps, [0, 0.9, 1])); ax[4].set_title(f"pred smoke {info['pred_smoke_frac_of_valid']*100:.1f}% of valid")
if refs:
    rs = gdal.Open(refs[0]).ReadAsArray(); rf = gdal.Open(refs[1]).ReadAsArray()
    e = np.full(rs.shape + (3,), 1.0); e[valid] = 0.85
    e[(ps == 1) & (rs == 1)] = [0, 0.6, 1]; e[(ps == 1) & (rs != 1)] = [1, 0.7, 0]; e[(ps != 1) & (rs == 1) & valid] = [0.6, 0, 0.8]
    e[(pf == 1) & (rf == 1)] = [0, 0.7, 0]; e[(pf == 1) & (rf != 1)] = [1, 0, 0]; e[(pf != 1) & (rf == 1) & valid] = [0, 0, 0]
    ax[5].imshow(ov(np.where(rs == 1, 1, 0), [0, 0.9, 1]) * 0.5 + ov(np.where(rf == 1, 1, 0), [1, .1, 0]) * 0.5); ax[5].set_title('Fire-D v5 ref (smoke cyan, fire red)')
    ax[6].imshow(e); ax[6].set_title('errors: smoke TP blue/FP orange/FN purple\nfire TP green/FP red/FN black', fontsize=8)
for a in ax: a.axis('off')
f.suptitle(out.split('/')[-1]); f.savefig(out, bbox_inches='tight'); json.dump(info, open(out + '.json', 'w'), indent=1); print(json.dumps(info))
