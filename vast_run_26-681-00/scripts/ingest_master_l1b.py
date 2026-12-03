#!/usr/bin/env python3
"""Deterministic ingest of one MASTER L1B HDF4 granule (INSPYRE or FIREX-AQ).

Outputs (in --out-dir):
  <stem>.manifest.json        granule/band/time/geolocation metadata + checksums + split
  <stem>.radiance.tif         50-band float32 radiance, W m-2 sr-1 um-1, swath geometry (no warp),
                              calibration applied ONCE (int16 * per-band scale_factor), NoData=-9999
  <stem>.geoloc.tif           2-band float64 lon/lat swath geolocation, NoData=-999999
  <stem>.utm.tif (optional)   --warp: radiance warped to UTM via GDAL geolocation arrays (bilinear)
Upstream reference reader: SIT_FUSE@e961d28 src/sit_fuse/utils.py read_emas_master_hdf (same scaling).
Run: pixi run --manifest-path env/pixi.toml python scripts/ingest_master_l1b.py GRANULE.hdf --out-dir DIR --split dev
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
from pyhdf import SD
from osgeo import gdal, osr
gdal.UseExceptions()
NODATA = -9999.0
SCHEMA = "master-fire/ingest/v1"

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()

def ga(ds):
    out = {}
    for k, v in ds.attributes().items():
        out[k] = v.tolist() if hasattr(v, 'tolist') else v
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('granule'); ap.add_argument('--out-dir', required=True)
    ap.add_argument('--split', default='dev', choices=['dev', 'test', 'reference', 'locked'])
    ap.add_argument('--incident', default=None); ap.add_argument('--warp', action='store_true')
    ap.add_argument('--utm-epsg', type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    stem = os.path.basename(a.granule).rsplit('.', 1)[0]
    sd = SD.SD(a.granule)
    gattr = ga(sd)
    if a.split != 'locked' and str(gattr.get('FlightNumber', '')).strip() == '26-691-00':
        sys.exit('REFUSED: 26-691-00 (Sept 8) is the locked test flight; pass --split locked only after method freeze')
    r = sd.select('CalibratedData'); at = r.attributes(full=1)
    scale = np.asarray(at['scale_factor'][0], dtype=np.float64); fill = int(at['_FillValue'][0])
    units = at['units'][0]
    raw = r.get()                                  # (lines, 50, pixels) int16
    nl, nb, npx = raw.shape
    fillmask = raw == fill
    rad = raw.astype(np.float32) * scale.astype(np.float32)[None, :, None]
    rad[fillmask] = NODATA
    rad = np.ascontiguousarray(np.transpose(rad, (1, 0, 2)))  # (50, lines, pixels)
    del raw
    sat = {}
    for b in range(nb):
        v = rad[b][rad[b] != NODATA]
        sat[b + 1] = {'valid_frac': float(v.size) / (nl * npx), 'min': float(v.min()) if v.size else None,
                      'max': float(v.max()) if v.size else None, 'p99_9': float(np.percentile(v, 99.9)) if v.size else None,
                      'n_at_max': int((v == v.max()).sum()) if v.size else 0}
    w = {k: sd.select(k).get().tolist() for k in ['Left50%ResponseWavelength', 'Central100%ResponseWavelength',
                                                    'Right50%ResponseWavelength', 'EffectiveCentralWavelength_IR_bands',
                                                    'SolarSpectralIrradiance', 'TemperatureCorrectionSlope', 'TemperatureCorrectionIntercept']}
    lat = sd.select('PixelLatitude'); lon = sd.select('PixelLongitude')
    latd = lat.get().astype(np.float64); lond = lon.get().astype(np.float64)
    lfill = lat.attributes(full=1).get('_FillValue', [None])[0]
    geobad = (latd == lfill) | (lond == lfill) if lfill is not None else np.zeros_like(latd, bool)
    gmt = sd.select('GreenwichMeanTime').get()
    drv = gdal.GetDriverByName('GTiff'); co = ['COMPRESS=DEFLATE', 'PREDICTOR=3', 'TILED=YES', 'BIGTIFF=IF_SAFER']
    rp = os.path.join(a.out_dir, stem + '.radiance.tif')
    ds = drv.Create(rp, npx, nl, nb, gdal.GDT_Float32, co)
    for b in range(nb):
        bd = ds.GetRasterBand(b + 1); bd.WriteArray(rad[b]); bd.SetNoDataValue(NODATA)
        bd.SetDescription(f"B{b+1:02d}_{w['Central100%ResponseWavelength'][b]:.3f}um")
    ds.SetMetadata({'source_granule': os.path.basename(a.granule), 'units': units, 'calibration': 'int16*scale_factor (applied once)',
                    'schema': SCHEMA, 'geometry': 'swath (line, pixel); see geoloc.tif'})
    ds = None
    gp = os.path.join(a.out_dir, stem + '.geoloc.tif')
    g = drv.Create(gp, npx, nl, 2, gdal.GDT_Float64, ['COMPRESS=DEFLATE', 'TILED=YES'])
    for i, arr in enumerate([np.where(geobad, -999999, lond), np.where(geobad, -999999, latd)]):
        bd = g.GetRasterBand(i + 1); bd.WriteArray(arr); bd.SetNoDataValue(-999999); bd.SetDescription(['lon', 'lat'][i])
    g = None
    out = {}
    if a.warp:
        cl = float(np.median(lond[~geobad])); clat = float(np.median(latd[~geobad]))
        epsg = a.utm_epsg or (32600 + int((cl + 180) // 6) + 1 if clat >= 0 else 32700 + int((cl + 180) // 6) + 1)
        vrt = gdal.Translate('/vsimem/src.vrt', rp, format='VRT')
        vrt.SetMetadata({'X_DATASET': gp, 'X_BAND': '1', 'Y_DATASET': gp, 'Y_BAND': '2', 'PIXEL_OFFSET': '0', 'LINE_OFFSET': '0',
                         'PIXEL_STEP': '1', 'LINE_STEP': '1', 'SRS': osr.SRS_WKT_WGS84_LAT_LONG}, 'GEOLOCATION')
        vrt = None
        up = os.path.join(a.out_dir, stem + '.utm.tif')
        gdal.Warp(up, '/vsimem/src.vrt', geoloc=True, dstSRS=f'EPSG:{epsg}', resampleAlg='bilinear', srcNodata=NODATA,
                  dstNodata=NODATA, creationOptions=co, multithread=False, warpOptions=['NUM_THREADS=1'])
        u = gdal.Open(up); out = {'utm_path': os.path.basename(up), 'utm_epsg': epsg, 'utm_geotransform': list(u.GetGeoTransform()),
                                  'utm_size': [u.RasterXSize, u.RasterYSize], 'resampling': 'bilinear (continuous radiance)'}
        u = None
    hdr = sd.select('DataSetHeader').get()
    man = {
        'schema': SCHEMA, 'created_by': 'scripts/ingest_master_l1b.py', 'created_local': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'granule_id': gattr.get('producer_granule_id'), 'source_path': os.path.abspath(a.granule),
        'source_sha256': sha256(a.granule), 'source_bytes': os.path.getsize(a.granule),
        'sensor': 'MASTER', 'platform': gattr.get('AircraftPlatform'), 'campaign': gattr.get('CampaignName'),
        'flight': gattr.get('FlightNumber'), 'track': gattr.get('FlightLineNumber'), 'site_line_run': gattr.get('SiteLineRun'),
        'incident': a.incident or gattr.get('GeographicArea'), 'split': a.split,
        'scan_time_utc': {'begin': gattr.get('begin_date'), 'end': gattr.get('end_date'),
                          'gmt_first': float(gmt[0]), 'gmt_last': float(gmt[-1])},
        'product': {'title': gattr.get('title'), 'software': gattr.get('SoftwareVersion'), 'calibration': gattr.get('CalibrationName'),
                    'calibration_version': gattr.get('CalibrationVersion'), 'granule_version': gattr.get('granule_version'),
                    'data_quality': gattr.get('data_quality'), 'day_night': gattr.get('day_night_flag'),
                    'comment': gattr.get('FlightLineComment')},
        'shape': {'lines': nl, 'pixels': npx, 'bands': nb},
        'crs': {'native': 'swath; per-pixel WGS84 lat/lon (PixelLatitude/PixelLongitude)', 'datum': gattr.get('Datum'),
                'geolocation_process': gattr.get('GeoLocationProcess'), 'nav_source': gattr.get('NavDataSource'),
                'geoloc_invalid_frac': float(geobad.mean()), 'corners': {k: gattr.get(k) for k in
                ['lat_UL', 'lon_UL', 'lat_UR', 'lon_UR', 'lat_LL', 'lon_LL', 'lat_LR', 'lon_LR']}, **out},
        'radiance': {'units': units, 'fill_raw': fill, 'nodata_out': NODATA, 'nodata_frac': float(fillmask.mean()),
                     'scale_factor': scale.tolist(), 'offset': 0.0},
        'bands': [{'band': b + 1, 'left50_um': w['Left50%ResponseWavelength'][b], 'center_um': w['Central100%ResponseWavelength'][b],
                   'right50_um': w['Right50%ResponseWavelength'][b], 'eff_center_ir_um': w['EffectiveCentralWavelength_IR_bands'][b],
                   'solar_irradiance': w['SolarSpectralIrradiance'][b], 'tcorr_slope': w['TemperatureCorrectionSlope'][b],
                   'tcorr_intercept': w['TemperatureCorrectionIntercept'][b], 'stats': sat[b + 1]} for b in range(nb)],
        'annotation_provenance': None,
        'outputs': {'radiance': {'path': os.path.basename(rp), 'sha256': sha256(rp)}, 'geoloc': {'path': os.path.basename(gp), 'sha256': sha256(gp)}},
        'versions': {'python': sys.version.split()[0], 'numpy': np.__version__, 'gdal': gdal.__version__},
        'elapsed_s': round(time.time() - t0, 2),
    }
    if out: man['outputs']['utm'] = {'path': out['utm_path'], 'sha256': sha256(os.path.join(a.out_dir, out['utm_path']))}
    json.dump(man, open(os.path.join(a.out_dir, stem + '.manifest.json'), 'w'), indent=1, default=str)
    print(json.dumps({'ok': True, 'granule': stem, 'elapsed_s': man['elapsed_s'], 'outputs': man['outputs']}))

if __name__ == '__main__':
    main()
