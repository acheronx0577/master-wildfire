"""Class-level parity: apply upstream FIREX mapping (context.clusters) to two heir-id rasters (int ids) and compare masks."""
import sys, json, yaml, numpy as np
from osgeo import gdal; gdal.UseExceptions()
y = yaml.safe_load(open(sys.argv[1])); names = y['context']['name']; cl = y['context']['clusters']
def load(p):
    a = gdal.Open(p).ReadAsArray().astype(np.float64)
    return np.where(a < 0, -1, np.round(a * 1000)).astype(np.int64) if a.max() < 1000 else a.astype(np.int64)
A, B = load(sys.argv[2]), load(sys.argv[3]); v = (A >= 0) & (B >= 0)
out = {'n_valid': int(v.sum())}
for nm, ids in zip(names, cl):
    ids = np.round(np.asarray(ids, float) * 1000).astype(np.int64)
    ma, mb = np.isin(A, ids) & v, np.isin(B, ids) & v
    out[nm] = {'a_px': int(ma.sum()), 'b_px': int(mb.sum()), 'disagree_px': int((ma != mb).sum()),
               'iou': float((ma & mb).sum() / max(1, (ma | mb).sum()))}
print(json.dumps(out))
