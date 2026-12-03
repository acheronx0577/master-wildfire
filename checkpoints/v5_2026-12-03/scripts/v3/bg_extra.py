#!/usr/bin/env python3
"""Warp extra MASTER bands onto the heir_id grid (same geoloc warp as bg_tir.py). Output 4 bands float32:
1 L(1.60um idx11) 2 L(1.88um idx16) [W/m2/sr/um radiance]; 3 BT 8.65um (idx42) 4 BT 12.09um (idx48) [K, Planck at band centre, no temp correction].
No 1.38um band exists in MASTER (nearest absorption band is 1.88um). Refuses 2669100."""
import sys, numpy as np
from pyhdf import SD
from osgeo import gdal, osr; gdal.UseExceptions()
hdf, heir, out = sys.argv[1:4]; assert '2669100' not in hdf and '2669100' not in heir
sd = SD.SD(hdf); r = sd.select('CalibratedData'); at = r.attributes(full=1); sc = np.asarray(at['scale_factor'][0]); fill = int(at['_FillValue'][0])
cwl = np.asarray(sd.select('Central100%ResponseWavelength').get()); data = r.get()
bands = []
for B, kind in [(11, 'L'), (16, 'L'), (42, 'T'), (48, 'T')]:
    raw = data[:, B, :]; L = raw.astype(np.float64) * sc[B]
    if kind == 'T':
        lam = float(cwl[B])
        with np.errstate(all='ignore'): X = 14387.752 / (lam * np.log(1.191042e8 / (lam ** 5 * L) + 1.0))
    else: X = L
    bands.append(np.where((raw == fill) | ~np.isfinite(X) | (L <= 0), -9999, X).astype(np.float32))
del data
nl, npx = bands[0].shape; drv = gdal.GetDriverByName('GTiff')
s = drv.Create('/vsimem/t.tif', npx, nl, 4, gdal.GDT_Float32)
for i, b in enumerate(bands): s.GetRasterBand(i + 1).WriteArray(b); s.GetRasterBand(i + 1).SetNoDataValue(-9999)
s = None
lat = sd.select('PixelLatitude').get().astype(np.float64); lon = sd.select('PixelLongitude').get().astype(np.float64)
g = drv.Create('/vsimem/g.tif', npx, nl, 2, gdal.GDT_Float64); g.GetRasterBand(1).WriteArray(lon); g.GetRasterBand(2).WriteArray(lat); g = None
v = gdal.Translate('/vsimem/t.vrt', '/vsimem/t.tif', format='VRT')
v.SetMetadata({'X_DATASET': '/vsimem/g.tif', 'X_BAND': '1', 'Y_DATASET': '/vsimem/g.tif', 'Y_BAND': '2', 'PIXEL_OFFSET': '0', 'LINE_OFFSET': '0', 'PIXEL_STEP': '1', 'LINE_STEP': '1', 'SRS': osr.SRS_WKT_WGS84_LAT_LONG}, 'GEOLOCATION'); v = None
H = gdal.Open(heir); gt = H.GetGeoTransform(); W, Hh = H.RasterXSize, H.RasterYSize
gdal.Warp(out, '/vsimem/t.vrt', geoloc=True, dstSRS='EPSG:4326', outputBounds=(gt[0], gt[3] + gt[5] * Hh, gt[0] + gt[1] * W, gt[3]), width=W, height=Hh, resampleAlg='near',
          srcNodata=-9999, dstNodata=-9999, multithread=False, creationOptions=['COMPRESS=DEFLATE', 'PREDICTOR=3', 'TILED=YES'])
d = gdal.Open(out).ReadAsArray(); print(out.split('/')[-1], [np.percentile(x[x != -9999], [1, 50, 99]).round(2).tolist() for x in d], flush=True)
