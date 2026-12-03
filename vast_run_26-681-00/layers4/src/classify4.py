#!/usr/bin/env python3
"""PROVISIONAL v0 four-layer map (LAND / FIRE / SMOKE / CLOUD) for 26-681-00, one class per heir cluster.
Hades decision (Dec 2, 2026, 10:05 PM PT): exactly four separate layers. Burn scar is a LAND sub-class. CLOUD is separate from SMOKE.
Rules (applied in this order to each cluster's pooled mean reflectance proxy from cluster_spectra.json):
  FIRE  : cluster is in the upstream FIREX 'fire' list (kept: it matches the SWIR glow in the close-ups)
  CLOUD : rho_0.87 >= T_CLD_NIR and rho_2.21 >= T_CLD_SWIR and rho_0.46 >= T_CLD_BLUE (bright at all wavelengths incl. SWIR, which smoke does not affect much)
  SMOKE : rho_0.46 >= T_SMK_BLUE and rho_0.46 / rho_2.21 >= T_SMK_RATIO (blue haze over a darker SWIR surface)
  LAND  : everything else; sub-class 11 = burn scar if in the upstream 'burnscar' list
Thresholds were picked by me by looking at the cluster spectra and track images. They are NOT expert-validated; Phase 3 expert spots replace them.
Codes in <stem>.class4.tif (uint8): 10 LAND, 11 LAND/burn scar, 20 FIRE, 30 SMOKE, 40 CLOUD, 255 NoData. Layer = code // 10.
Per layer masks <stem>.<LAYER>.tif: 1 = in layer, 0 = not, 255 = NoData."""
import glob, os, json, sys, numpy as np, yaml
from osgeo import gdal; gdal.UseExceptions()
R = '/workspace/master-fire'; V = f'{R}/vast_run_26-681-00'; L = f'{V}/layers4'
T = dict(T_CLD_NIR=0.45, T_CLD_SWIR=0.25, T_CLD_BLUE=0.35, T_SMK_BLUE=0.20, T_SMK_RATIO=1.5)
for a in sys.argv[1:]: k, v = a.split('='); T[k] = float(v)
y = yaml.safe_load(open(f'{R}/upstream/SIT_FUSE_e961d28_bncompat/src/sit_fuse/config/postprocess/geotiff_gen/fire/master_geotiff_gen_precise_annotation_firex.yaml'))
CL = {n: set(np.round(np.asarray(c, float) * 1000).astype(int).tolist()) for n, c in zip(y['context']['name'], y['context']['clusters'])}
J = json.load(open(f'{L}/cluster_spectra.json'))
lut = {}; why = {}
for k, v in J['clusters'].items():
    k = int(k); b, g, r, nir, sw, l39 = v['mean']
    if k in CL['fire']: c, w = 20, 'upstream fire list'
    elif nir >= T['T_CLD_NIR'] and sw >= T['T_CLD_SWIR'] and b >= T['T_CLD_BLUE']: c, w = 40, 'bright VIS+NIR+SWIR'
    elif b >= T['T_SMK_BLUE'] and b / max(sw, 1e-6) >= T['T_SMK_RATIO']: c, w = 30, 'blue haze, dark SWIR'
    else: c, w = (11, 'land, upstream burnscar list') if k in CL['burnscar'] else (10, 'land')
    lut[k] = c; why[k] = {'class': c, 'rule': w, 'n': v['n'], 'mean': [round(x, 4) for x in v['mean']]}
json.dump({'thresholds': T, 'codes': {'10': 'LAND', '11': 'LAND/burn scar', '20': 'FIRE', '30': 'SMOKE', '40': 'CLOUD', '255': 'NoData'},
           'features': J['features'], 'clusters': why}, open(f'{L}/cluster_to_class4_v0.json', 'w'), indent=1)
keys = np.array(sorted(lut)); vals = np.array([lut[k] for k in keys], np.uint8)
drv = gdal.GetDriverByName('GTiff'); co = ['COMPRESS=DEFLATE', 'TILED=YES']
summary = {}
for d in sorted(glob.glob(f'{V}/runs/tracks/*/')):
    s = os.path.basename(d.rstrip('/')); assert '2669100' not in s
    src = gdal.Open(f'{d}{s}_firedgrid.heir_id.tif'); h = src.ReadAsArray(); v = h >= 0
    c = np.full(h.shape, 255, np.uint8); c[v] = vals[np.searchsorted(keys, h[v])]
    od = f'{L}/tracks/{s}'; os.makedirs(od, exist_ok=True)
    def wr(name, arr, meta):
        o = drv.Create(f'{od}/{name}', arr.shape[1], arr.shape[0], 1, gdal.GDT_Byte, co); o.SetGeoTransform(src.GetGeoTransform()); o.SetProjection(src.GetProjection())
        o.SetMetadata({'version': 'class4 v0 PROVISIONAL (not expert-validated)', 'source': f'{s}_firedgrid.heir_id.tif (GPU, SIT-FUSE e961d28+BN compat, HF da6b863)', **meta})
        bd = o.GetRasterBand(1); bd.WriteArray(arr); bd.SetNoDataValue(255); o = None
    wr(f'{s}.class4.tif', c, {'codes': '10 LAND, 11 LAND/burn scar, 20 FIRE, 30 SMOKE, 40 CLOUD, 255 NoData'})
    lay = c // 10; st = {'valid': int(v.sum())}
    for code, name in [(1, 'LAND'), (2, 'FIRE'), (3, 'SMOKE'), (4, 'CLOUD')]:
        m = np.where(v, (lay == code).astype(np.uint8), 255).astype(np.uint8); wr(f'{s}.{name}.tif', m, {'layer': name, 'encoding': '1 in layer, 0 not, 255 NoData'})
        st[name] = int((lay == code).sum())
    st['LAND_burnscar'] = int((c == 11).sum())
    summary[s.split('_')[2]] = st
json.dump(summary, open(f'{L}/class4_pixel_counts.json', 'w'), indent=1)
for t, st in summary.items(): print(t, {k: (round(100 * v / st['valid'], 1) if k != 'valid' else v) for k, v in st.items()})
