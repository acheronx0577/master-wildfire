#!/usr/bin/env python3
"""Apply the upstream SIT-FUSE FIREX MASTER cluster->class mapping (context.clusters in
config/postprocess/geotiff_gen/fire/master_geotiff_gen_precise_annotation_firex.yaml @e961d28) to a raw
heir cluster map, same membership logic as postprocessing/generate_cluster_geotiffs.py, and compare with
Fire-D v5 masks. Writes masks (0 neg, 1 pos, 255 NoData) + JSON metrics. Development/engineering check only:
Fire-D credits SIT-FUSE in label production -> agreement here is NOT independent validation."""
import sys, json, os, yaml, hashlib, numpy as np
from osgeo import gdal; gdal.UseExceptions()
clust_tif, radiance_tif, smoke_ref, fire_ref, mapping_yaml, out = sys.argv[1:7]
os.makedirs(out, exist_ok=True)
y = yaml.safe_load(open(mapping_yaml)); names = y['context']['name']; cl = y['context']['clusters']
c = gdal.Open(clust_tif); C = c.ReadAsArray().astype(np.float64)
r = gdal.Open(radiance_tif); valid = (r.ReadAsArray() != -9999).all(0)
u = np.unique(C[valid]); print('cluster value range', u.min(), u.max(), 'n', u.size, 'examples', u[:5], u[-5:])
# upstream IDs in yaml are floats like 60.573 == heir id 60573/1000 ; detect scale of raster values
scale = 1.0 if u.max() > 1000 else 1000.0  # raster stores id/1000 floats (e.g. 60.573); compare as integers
res = {'clust_tif': clust_tif, 'value_scale_applied': scale, 'n_clusters_in_scene': int(u.size), 'classes': {}}
masks = {}
for nm, ids in zip(names, cl):
    ids = np.round(np.asarray(ids, dtype=np.float64) * 1000.0).astype(np.int64)
    present = np.isin(np.round(u * scale * (1 if scale==1000.0 else 1)).astype(np.int64), ids)
    m = np.isin(np.round(C * scale).astype(np.int64), ids) & valid
    masks[nm] = m
    res['classes'][nm] = {'mapping_ids': int(ids.size), 'ids_present_in_scene': int(present.sum()), 'pixels': int(m.sum())}
mapped_any = np.zeros_like(valid)
for m in masks.values(): mapped_any |= m
res['valid_px'] = int(valid.sum()); res['unmapped_valid_px'] = int((valid & ~mapped_any).sum())
gt = c.GetGeoTransform(); prj = c.GetProjection()
def write(name, m):
    a = np.where(valid, m.astype(np.uint8), 255).astype(np.uint8)
    p = os.path.join(out, name); d = gdal.GetDriverByName('GTiff').Create(p, a.shape[1], a.shape[0], 1, gdal.GDT_Byte, ['COMPRESS=DEFLATE'])
    d.SetGeoTransform(gt); d.SetProjection(prj); b = d.GetRasterBand(1); b.WriteArray(a); b.SetNoDataValue(255)
    d.SetMetadata({'encoding': '0=negative,1=positive,255=NoData', 'mapping': 'SIT-FUSE e961d28 firex context', 'checkpoint': 'HF da6b863 MASTER'}); d = None
    return p
for nm in ['smoke', 'fire']:
    write(f'pred_{nm}.tif', masks[nm])
    if smoke_ref == 'none': continue
    ref = gdal.Open(smoke_ref if nm == 'smoke' else fire_ref).ReadAsArray() == 1
    p, t = masks[nm] & valid, ref & valid
    tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
    res['classes'][nm]['vs_fired'] = {'tp': tp, 'fp': fp, 'fn': fn, 'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
        'iou': tp / max(tp + fp + fn, 1), 'ref_pos_valid': int(t.sum()), 'ref_pos_outside_valid': int((ref & ~valid).sum()),
        'empty_mask_iou': 0.0}
json.dump(res, open(os.path.join(out, 'mapping_metrics.json'), 'w'), indent=1); print(json.dumps(res, indent=1))
