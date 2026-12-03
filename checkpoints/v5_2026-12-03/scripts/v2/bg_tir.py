#!/usr/bin/env python3
"""Warp MASTER band 48 (11.22 um) brightness temperature onto the exact heir_id grid (same as bg_bands.py).
BT from Planck inversion at the band centre wavelength (no TemperatureCorrectionSlope/Intercept applied: ~0.1% slope, <0.3 W offset;
good to a few K, used only for relative cold-cloud tests). Refuses 2669100. Usage: bg_tir.py GRANULE.hdf HEIR_ID.tif OUT.tif"""
import sys, numpy as np
from pyhdf import SD
from osgeo import gdal, osr; gdal.UseExceptions()
hdf, heir, out = sys.argv[1:4]
assert '2669100' not in hdf and '2669100' not in heir
sd = SD.SD(hdf); assert str(sd.attributes().get('FlightNumber', '')).strip() != '26-691-00'
r = sd.select('CalibratedData'); at = r.attributes(full=1); sc = np.asarray(at['scale_factor'][0]); fill = int(at['_FillValue'][0])
B = 47; LAM = float(np.asarray(sd.select('Central100%ResponseWavelength').get())[B])
raw = r.get()[:, B, :]; nl, npx = raw.shape
L = raw.astype(np.float64) * sc[B]
with np.errstate(all='ignore'):
    T = 14387.752 / (LAM * np.log(1.191042e8 / (LAM ** 5 * L) + 1.0))
T = np.where((raw == fill) | ~np.isfinite(T) | (L <= 0), -9999, T).astype(np.float32); del raw
drv = gdal.GetDriverByName('GTiff')
s = drv.Create('/vsimem/t.tif', npx, nl, 1, gdal.GDT_Float32); s.GetRasterBand(1).WriteArray(T); s.GetRasterBand(1).SetNoDataValue(-9999); s = None
lat = sd.select('PixelLatitude').get().astype(np.float64); lon = sd.select('PixelLongitude').get().astype(np.float64)
g = drv.Create('/vsimem/g.tif', npx, nl, 2, gdal.GDT_Float64); g.GetRasterBand(1).WriteArray(lon); g.GetRasterBand(2).WriteArray(lat); g = None
v = gdal.Translate('/vsimem/t.vrt', '/vsimem/t.tif', format='VRT')
v.SetMetadata({'X_DATASET': '/vsimem/g.tif', 'X_BAND': '1', 'Y_DATASET': '/vsimem/g.tif', 'Y_BAND': '2', 'PIXEL_OFFSET': '0', 'LINE_OFFSET': '0',
               'PIXEL_STEP': '1', 'LINE_STEP': '1', 'SRS': osr.SRS_WKT_WGS84_LAT_LONG}, 'GEOLOCATION'); v = None
H = gdal.Open(heir); gt = H.GetGeoTransform(); W, Hh = H.RasterXSize, H.RasterYSize
gdal.Warp(out, '/vsimem/t.vrt', geoloc=True, dstSRS='EPSG:4326', outputBounds=(gt[0], gt[3] + gt[5] * Hh, gt[0] + gt[1] * W, gt[3]),
          width=W, height=Hh, resampleAlg='near', srcNodata=-9999, dstNodata=-9999, multithread=False, warpOptions=['NUM_THREADS=1'],
          creationOptions=['COMPRESS=DEFLATE', 'PREDICTOR=3', 'TILED=YES'])
d = gdal.Open(out).ReadAsArray(); v = d[d != -9999]
print(out, W, Hh, 'lam', LAM, 'BT K p1/50/99', np.percentile(v, [1, 50, 99]).round(1), flush=True)
