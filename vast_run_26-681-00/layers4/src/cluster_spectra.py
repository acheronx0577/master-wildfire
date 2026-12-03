#!/usr/bin/env python3
"""Per heir-cluster mean TOA-reflectance proxy (rho = pi*L/(E0*cos(sza))) of 5 MASTER bands, pooled over all 19 tracks of
26-681-00, from bg6 rasters (same grid as GPU heir_id). E0 = SolarSpectralIrradiance from the L1B (manifest), sza from the
NOAA solar-position approximation at each track's centre and mid-time. Also BT-free 3.91um radiance mean. Writes cluster_spectra.json."""
import glob, os, json, math, datetime as dt, numpy as np
from osgeo import gdal; gdal.UseExceptions()
R = '/workspace/master-fire'; V = f'{R}/vast_run_26-681-00'
E0 = {1: 1939.712158203125, 3: 1836.86474609375, 5: 1507.1224365234375, 9: 929.003173828125, 22: 78.0087890625}
BIDX = {1: 0, 3: 1, 5: 2, 9: 3, 22: 4, 31: 5}
def sza(lat, lon, t):
    doy = t.timetuple().tm_yday; hr = t.hour + t.minute / 60
    g = 2 * math.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    dec = 0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g)
    ha = math.radians((hr * 60 + eqt + 4 * lon) / 4 - 180)
    c = math.sin(math.radians(lat)) * math.sin(dec) + math.cos(math.radians(lat)) * math.cos(dec) * math.cos(ha)
    return math.degrees(math.acos(c))
def rd(p):
    d = gdal.Open(p); a = d.ReadAsArray(); gt = d.GetGeoTransform(); d = None; return a, gt
acc = {}; tracks = {}
for d in sorted(glob.glob(f'{V}/runs/tracks/*/')):
    s = os.path.basename(d.rstrip('/')); assert '2669100' not in s
    h, gt = rd(f'{d}{s}_firedgrid.heir_id.tif'); b, _ = rd(f'{R}/bg_26-681-00/{s}.bg6.tif')
    p = s.split('_'); t0 = dt.datetime.strptime(p[3] + p[4], '%Y%m%d%H%M'); t1 = dt.datetime.strptime(p[3] + p[5], '%Y%m%d%H%M')
    if t1 < t0: t1 += dt.timedelta(days=1)
    tm = t0 + (t1 - t0) / 2
    lat = gt[3] + gt[5] * h.shape[0] / 2; lon = gt[0] + gt[1] * h.shape[1] / 2; z = sza(lat, lon, tm)
    tracks[p[2]] = {'mid_utc': tm.isoformat() + 'Z', 'lat': lat, 'lon': lon, 'sza_deg': z}
    v = (h >= 0) & (b[0] != -9999); ids = h[v]
    feats = [math.pi * b[BIDX[k]][v] / (E0[k] * math.cos(math.radians(z))) for k in (1, 3, 5, 9, 22)] + [b[5][v]]
    u, inv = np.unique(ids, return_inverse=True); n = np.bincount(inv)
    for j, uu in enumerate(u):
        a = acc.setdefault(int(uu), [0, np.zeros(6)]); a[0] += int(n[j])
    sums = np.stack([np.bincount(inv, weights=f.astype(np.float64)) for f in feats], 1)
    for j, uu in enumerate(u): acc[int(uu)][1] += sums[j]
    print(p[2], round(z, 1), len(u))
out = {'tracks': tracks, 'features': ['rho_0.46', 'rho_0.54', 'rho_0.65', 'rho_0.87', 'rho_2.21', 'L_3.91'],
       'clusters': {k: {'n': v[0], 'mean': (v[1] / v[0]).tolist()} for k, v in sorted(acc.items())}}
json.dump(out, open(f'{V}/layers4/cluster_spectra.json', 'w'), indent=1); print('clusters', len(acc))
