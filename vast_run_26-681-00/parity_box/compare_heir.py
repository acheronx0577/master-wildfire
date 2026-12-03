import sys, numpy as np, json
from osgeo import gdal
ref = gdal.Open(sys.argv[1]).ReadAsArray().astype(np.float64)
r = np.where(ref < 0, -1, np.round(ref*1000)).astype(np.int64)
for p in sys.argv[2:]:
    t = gdal.Open(p).ReadAsArray().astype(np.int64)
    assert t.shape == r.shape, (t.shape, r.shape)
    vr, vt = r >= 0, t >= 0
    both = vr & vt
    print(json.dumps({'test': p, 'ref_valid': int(vr.sum()), 'test_valid': int(vt.sum()), 'valid_mask_mismatch': int((vr != vt).sum()),
        'heir_diff_px': int((r[both] != t[both]).sum()), 'parent_diff_px': int((r[both]//100 != t[both]//100).sum()), 'n_both': int(both.sum())}))
