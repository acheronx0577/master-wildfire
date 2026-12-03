#!/usr/bin/env python3
"""QA preview for an ingested MASTER granule. Display stretch is for the PNG only (never fed to models).
Panels: false color (R~2.16um G~1.61um B~0.47um, same combo as ASAP quicklook), brightness temperature
~3.9um (MWIR) and ~11.3um (LWIR) via inverse Planck on the band's effective central wavelength,
MWIR-LWIR BT difference, NoData/saturation overlay. Writes <stem>.qa.png and <stem>.qa.json.
Usage: qa_preview.py RADIANCE.tif MANIFEST.json OUTDIR [--utm UTM.tif]"""
import sys, json, os, argparse
import numpy as np
from osgeo import gdal
import matplotlib; matplotlib.use('agg'); import matplotlib.pyplot as plt
C1, C2 = 1.191042e8, 1.4387752e4  # W um^4 m-2 sr-1, um K
def bt(L, lam):
    L = np.where(L > 0, L, np.nan); return C2 / (lam * np.log1p(C1 / (lam ** 5 * L)))
def nearest(bands, um, ir=False):
    key = 'eff_center_ir_um' if ir else 'center_um'
    c = [(abs(b[key] - um), b['band']) for b in bands if b[key] > 0]; return min(c)[1]
def stretch(x, lo=2, hi=98):
    v = x[np.isfinite(x)]; a, b = np.percentile(v, [lo, hi]); return np.clip((x - a) / (b - a + 1e-12), 0, 1)
ap = argparse.ArgumentParser(); ap.add_argument('rad'); ap.add_argument('man'); ap.add_argument('out'); ap.add_argument('--utm')
a = ap.parse_args(); m = json.load(open(a.man)); B = m['bands']; nd = m['radiance']['nodata_out']
ds = gdal.Open(a.rad)
def band(i):
    x = ds.GetRasterBand(i).ReadAsArray().astype(np.float32); x[x == nd] = np.nan; return x
bR, bG, bB = nearest(B, 2.16), nearest(B, 1.61), nearest(B, 0.47)
bM, bL = nearest(B, 3.9, True), nearest(B, 11.25, True)
R, G, Bl = band(bR), band(bG), band(bB)
rgb = np.dstack([stretch(R), stretch(G), stretch(Bl)])
lamM = B[bM - 1]['eff_center_ir_um']; lamL = B[bL - 1]['eff_center_ir_um']
TM, TL = bt(band(bM), lamM), bt(band(bL), lamL)
nodata = np.zeros(R.shape, bool); sat = np.zeros(R.shape, bool)
for b in B:
    x = ds.GetRasterBand(b['band']).ReadAsArray(); nodata |= (x == nd)
    if b['stats']['max'] is not None: sat |= (x == b['stats']['max']) & (b['stats']['n_at_max'] > 10)
f, ax = plt.subplots(1, 5, figsize=(22, 14), dpi=110)
ax[0].imshow(rgb, aspect='auto'); ax[0].set_title(f'False color R=B{bR} G=B{bG} B=B{bB}')
im = ax[1].imshow(TM, cmap='inferno', vmin=np.nanpercentile(TM, 1), vmax=np.nanpercentile(TM, 99.9), aspect='auto'); ax[1].set_title(f'BT B{bM} {lamM:.2f}um [K]'); plt.colorbar(im, ax=ax[1], fraction=0.04)
im = ax[2].imshow(TL, cmap='magma', vmin=np.nanpercentile(TL, 1), vmax=np.nanpercentile(TL, 99.9), aspect='auto'); ax[2].set_title(f'BT B{bL} {lamL:.2f}um [K]'); plt.colorbar(im, ax=ax[2], fraction=0.04)
D = TM - TL; im = ax[3].imshow(D, cmap='RdBu_r', vmin=-30, vmax=30, aspect='auto'); ax[3].set_title('BT(MWIR)-BT(LWIR) [K]'); plt.colorbar(im, ax=ax[3], fraction=0.04)
ov = np.zeros(R.shape + (3,)); ov[nodata] = [1, 0, 1]; ov[sat] = [1, 1, 0]
ax[4].imshow(rgb * 0.5 + ov * 0.5, aspect='auto'); ax[4].set_title('NoData (magenta) / repeated-max sat (yellow)')
for x in ax: x.set_xlabel('pixel'); x.set_ylabel('scan line')
f.suptitle(f"{m['granule_id']}  flight {m['flight']} track {m['track']}  {m['scan_time_utc']['begin']}-{m['scan_time_utc']['end']} UTC  split={m['split']}")
os.makedirs(a.out, exist_ok=True); stem = m['granule_id'].rsplit('.', 1)[0]
p = os.path.join(a.out, stem + '.qa.png'); f.savefig(p, bbox_inches='tight'); plt.close(f)
q = {'png': p, 'bands': {'R': bR, 'G': bG, 'B': bB, 'MWIR': bM, 'LWIR': bL}, 'lam_um': {'MWIR': lamM, 'LWIR': lamL},
     'nodata_px': int(nodata.sum()), 'sat_px': int(sat.sum()),
     'BT_MWIR_K': {k: float(np.nanpercentile(TM, v)) for k, v in [('p1', 1), ('p50', 50), ('p99', 99), ('p99_99', 99.99)]} | {'max': float(np.nanmax(TM))},
     'BT_LWIR_K': {k: float(np.nanpercentile(TL, v)) for k, v in [('p1', 1), ('p50', 50), ('p99', 99)]} | {'max': float(np.nanmax(TL))},
     'px_BTdiff_gt_20K': int(np.nansum(D > 20)), 'px_BT_MWIR_gt_400K': int(np.nansum(TM > 400))}
if a.utm:
    u = gdal.Open(a.utm)
    def ub(i):
        x = u.GetRasterBand(i).ReadAsArray().astype(np.float32); x[x == nd] = np.nan; return x
    urgb = np.dstack([stretch(ub(bR)), stretch(ub(bG)), stretch(ub(bB))]); urgb[~np.isfinite(urgb)] = 1
    f, x = plt.subplots(figsize=(16, 6), dpi=110); gt = u.GetGeoTransform()
    x.imshow(urgb, extent=[gt[0], gt[0] + gt[1] * u.RasterXSize, gt[3] + gt[5] * u.RasterYSize, gt[3]])
    x.set_title(f"{stem} warped to EPSG:{m['crs'].get('utm_epsg')} (bilinear), false color; white = outside swath"); x.set_xlabel('easting m'); x.set_ylabel('northing m')
    pu = os.path.join(a.out, stem + '.qa_utm.png'); f.savefig(pu, bbox_inches='tight'); plt.close(f); q['png_utm'] = pu
json.dump(q, open(os.path.join(a.out, stem + '.qa.json'), 'w'), indent=1); print(json.dumps(q))
