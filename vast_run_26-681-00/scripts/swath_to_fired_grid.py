#!/usr/bin/env python3
"""Crop an ingested MASTER swath (radiance.tif + geoloc.tif) by scan lines and warp to the Fire-D v5 MASTER
input convention: EPSG:4326 north-up grid, pixel 0.000269820637507 x 0.000269943010408 deg (read from Fire-D
1981725_02 GeoTIFF), 50 float32 bands, NoData -9999. Resampling = nearest (keeps original spectra; Fire-D's
own resampling is unknown -> open item). Usage: swath_to_fired_grid.py RAD GEOLOC LINE0 LINE1 OUT.tif"""
import sys, numpy as np
from osgeo import gdal, osr; gdal.UseExceptions()
rad, geo, l0, l1, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
R = gdal.Open(rad); n = l1 - l0
src = gdal.Translate('/vsimem/crop.tif', rad, srcWin=[0, l0, R.RasterXSize, n])
g = gdal.Translate('/vsimem/geo.tif', geo, srcWin=[0, l0, R.RasterXSize, n])
src = None; g = None
v = gdal.Translate('/vsimem/crop.vrt', '/vsimem/crop.tif', format='VRT')
v.SetMetadata({'X_DATASET': '/vsimem/geo.tif', 'X_BAND': '1', 'Y_DATASET': '/vsimem/geo.tif', 'Y_BAND': '2', 'PIXEL_OFFSET': '0',
               'LINE_OFFSET': '0', 'PIXEL_STEP': '1', 'LINE_STEP': '1', 'SRS': osr.SRS_WKT_WGS84_LAT_LONG}, 'GEOLOCATION'); v = None
gdal.Warp(out, '/vsimem/crop.vrt', geoloc=True, dstSRS='EPSG:4326', xRes=0.000269820637507, yRes=0.000269943010408,
          resampleAlg='near', srcNodata=-9999, dstNodata=-9999, multithread=False, warpOptions=['NUM_THREADS=1'],
          creationOptions=['COMPRESS=DEFLATE', 'PREDICTOR=3', 'TILED=YES'])
o = gdal.Open(out); a = o.GetRasterBand(1).ReadAsArray()
print({'out': out, 'size': [o.RasterXSize, o.RasterYSize], 'gt': o.GetGeoTransform(), 'valid_px': int((a != -9999).sum()), 'lines': [l0, l1]})
