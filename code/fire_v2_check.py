"""Interim fire mask v1 vs v2, judged by VIIRS 375 m fires (code/viirs_fire.py) (2026-12-04).
v1 (Hades 2026-12-04): bt39 > 360  OR  (bt11 > 320 AND bt39-bt11 > 10)  OR  contextual
v2: the middle test must ALSO stand out from its 15x15 surroundings at 3.9 um (bt39 - median > 15 K): bright sunlit ground
    reflects sunlight at 3.9 um and passes the 10 K excess, but does not stand out from its surroundings.
Per flight: precision = MASTER fire px with a VIIRS fire within 1 km; recall = VIIRS fires inside the swath with MASTER fire
within 1 km. Also the column rule's 'hot' (dilated 5 px): v1 hot (bt11 > 320) vs fire-mask-v2 hot, column px that change.
usage: python code/fire_v2_check.py VIIRS_JSON MAPS_DIR "L1B_GLOB"
"""
import glob, json, os, sys, numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import selflearn as S
VJ, MAPS, PAT = sys.argv[1:4]
FL = np.array([[f["lat"], f["lon"]] for f in json.load(open(VJ))])
def dist(la, lo):
    d = np.full(la.shape, np.inf)
    for a, c in FL: d = np.minimum(d, 111.2 * np.hypot(la - a, (lo - c) * np.cos(np.radians(a))))
    return d
tot = {k: [0, 0] for k in ("v1_prec", "v2_prec", "v1_rec", "v2_rec")}; col = [0, 0, 0]
for f in sorted(glob.glob(PAT)):
    t = os.path.basename(f).split("_")[2]; b, mu, lat, lon = S.load(f); bt39, bt11 = b[30], b[47]
    ctx = ndi.median_filter(bt39, 15)
    A1 = bt39 > 360; A2 = (bt11 > 320) & (bt39 - bt11 > 10); C = (bt39 > 330) & (bt39 - bt11 > 25) & (bt11 > 285) & (bt39 - ctx > 15)
    v1 = A1 | A2 | C; v2 = A1 | (A2 & (bt39 - ctx > 15)) | C
    row = [t]
    for name, m in (("v1", v1), ("v2", v2)):
        d = dist(lat[m].astype(float), lon[m].astype(float)) if m.any() else np.array([])
        tot[name + "_prec"][0] += int((d <= 1).sum()); tot[name + "_prec"][1] += int(m.sum())
        # recall: VIIRS fires inside this swath (within 0.5 km of a swath pixel), with MASTER fire within 1 km
        ok = np.isfinite(lat)
        inside = [k for k, (a, c) in enumerate(FL) if np.nanmin(111.2 * np.hypot(lat[::20, ::20] - a, (lon[::20, ::20] - c) * np.cos(np.radians(a)))) < 1.5]
        hit = 0
        if m.any():
            la_m, lo_m = lat[m].astype(float), lon[m].astype(float)
            for k in inside:
                a, c = FL[k]
                if np.min(111.2 * np.hypot(la_m - a, (lo_m - c) * np.cos(np.radians(a)))) <= 1: hit += 1
        tot[name + "_rec"][0] += hit; tot[name + "_rec"][1] += len(inside)
        row.append(f"{name}: {int(m.sum())} px, VIIRS<=1km {int((d <= 1).sum())}, VIIRS found {hit}/{len(inside)}")
    fin = np.load(f"{MAPS}/t{t}_classes.npz")["classes"]; top = np.isin(fin, [6, 7]); pred = np.where(top, 1, 4).astype(np.uint8)
    a = S.apply_rule(pred, ndi.binary_dilation(bt11 > 320, iterations=5)); c = S.apply_rule(pred, ndi.binary_dilation(v2, iterations=5))
    col[0] += int((a[top] != c[top]).sum()); col[1] += int(top.sum()); col[2] += int((a == 6).sum()) - int((c == 6).sum())
    row.append(f"column px change {int((a[top] != c[top]).sum())}"); print(" | ".join(row), flush=True); del b
pc = lambda k: f"{100 * tot[k][0] / max(tot[k][1], 1):.1f}% ({tot[k][0]}/{tot[k][1]})"
print("PRECISION v1", pc("v1_prec"), " v2", pc("v2_prec")); print("RECALL    v1", pc("v1_rec"), " v2", pc("v2_rec"))
print(f"COLUMN RULE with v2 hot: {col[0]} of {col[1]} cloud-top px change ({100 * col[0] / max(col[1], 1):.2f} %), column smoke net -{col[2]}")
