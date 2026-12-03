#!/usr/bin/env python3
"""Warp 6 MASTER bands (B1 .462, B3 .542, B5 .652, B9 .866, B22 2.21, B31 3.91 um; radiance = int16*scale_factor,
fill -> NaN) from one L1B HDF onto EXACTLY the grid of the GPU heir_id.tif (same gt/size), nearest, single thread.
For display backgrounds only. Refuses 26-691-00 / 2669100. Usage: bg_bands.py GRANULE.hdf HEIR_ID.tif OUT.tif"""
import sys, numpy as np
from pyhdf import SD
from osgeo import gdal, osr; gdal.UseExceptions()
hdf, heir, out = sys.argv[1:4]
assert '2669100' not in hdf and '2669100' not in heir
sd = SD.SD(hdf); assert str(sd.attributes().get('FlightNumber', '')).strip() != '26-691-00'
r = sd.select('CalibratedData'); at = r.attributes(full=1); sc = np.asarray(at['scale_factor'][0]); fill = int(at['_FillValue'][0])
BANDS = [1, 3, 5, 9, 22, 31]
raw = r.get(); nl, nb, npx = raw.shape
drv = gdal.GetDriverByName('GTiff')
s = drv.Create('/vsimem/s.tif', npx, nl, len(BANDS), gdal.GDT_Float32)
for i, b in enumerate(BANDS):
    a = raw[:, b - 1, :].astype(np.float32) * np.float32(sc[b - 1]); a[raw[:, b - 1, :] == fill] = -9999
    s.GetRasterBand(i + 1).WriteArray(a); s.GetRasterBand(i + 1).SetNoDataValue(-9999)
s = None; del raw
lat = sd.select('PixelLatitude').get().astype(np.float64); lon = sd.select('PixelLongitude').get().astype(np.float64)
g = drv.Create('/vsimem/g.tif', npx, nl, 2, gdal.GDT_Float64); g.GetRasterBand(1).WriteArray(lon); g.GetRasterBand(2).WriteArray(lat); g = None
v = gdal.Translate('/vsimem/s.vrt', '/vsimem/s.tif', format='VRT')
v.SetMetadata({'X_DATASET': '/vsimem/g.tif', 'X_BAND': '1', 'Y_DATASET': '/vsimem/g.tif', 'Y_BAND': '2', 'PIXEL_OFFSET': '0', 'LINE_OFFSET': '0',
               'PIXEL_STEP': '1', 'LINE_STEP': '1', 'SRS': osr.SRS_WKT_WGS84_LAT_LONG}, 'GEOLOCATION'); v = None
H = gdal.Open(heir); gt = H.GetGeoTransform(); W, Hh = H.RasterXSize, H.RasterYSize
gdal.Warp(out, '/vsimem/s.vrt', geoloc=True, dstSRS='EPSG:4326', outputBounds=(gt[0], gt[3] + gt[5] * Hh, gt[0] + gt[1] * W, gt[3]),
          width=W, height=Hh, resampleAlg='near', srcNodata=-9999, dstNodata=-9999, multithread=False, warpOptions=['NUM_THREADS=1'],
          creationOptions=['COMPRESS=DEFLATE', 'PREDICTOR=3', 'TILED=YES'])
print(out, W, Hh)
