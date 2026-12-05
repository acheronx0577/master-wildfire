"""Can SIT-FUSE clusters represent the physical cold-cloud mask?

1. Physical mask from raw L1B: cold = BT11.2 < T (T = Otsu threshold on BT11 inside plume-region rows).
   Also high = refl1.93 > R (Otsu).
2. Oracle naming: each cluster -> 'cloud' if >50% of its pixels are cold. Best IoU any cluster-naming can reach.
   Done for parent (top) level and fine (parent*100+child) level.
3. Boundary agreement: fraction of physical-mask edge pixels within 1 px of an oracle-mask edge.
"""
import sys, json, numpy as np
from scipy import ndimage as ndi

def otsu(v, bins=256):
    h, e = np.histogram(v, bins); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); m = np.cumsum(h * c)
    wt, mt = w[-1], m[-1]; w2 = wt - w; mu1 = m / np.maximum(w, 1); mu2 = (mt - m) / np.maximum(w2, 1)
    return c[np.argmax(w * w2 * (mu1 - mu2) ** 2)]

def oracle(ids, target, valid):
    ids = ids[valid]; t = target[valid]
    u, inv = np.unique(ids, return_inverse=True)
    frac = np.bincount(inv, t) / np.bincount(inv)
    pred = np.zeros(valid.shape, bool); pred[valid] = frac[inv] > 0.5
    return pred, frac, np.bincount(inv)

def iou(a, b): return float((a & b).sum() / max((a | b).sum(), 1))

def edge_agree(pred, ref):
    er = ref ^ ndi.binary_erosion(ref); ep = pred ^ ndi.binary_erosion(pred)
    near = ndi.binary_dilation(ep, iterations=1)
    return float((er & near).sum() / max(er.sum(), 1))

def main(stem, r0, r1):
    ph = np.load(stem + "_phys.npz"); cl = np.load(stem + "_clusters.npz")
    sl = slice(r0, r1)
    bt = ph["bt_B48"][sl]; r19 = ph["refl_B18"][sl]
    par = cl["parent"][sl].astype(np.int32); heir = par * 100 + cl["child"][sl]
    valid = par >= 0
    T = otsu(bt[valid]); R = otsu(r19[valid])
    cold = (bt < T) & valid; high = (r19 > R) & valid
    res = {"rows": [r0, r1], "otsu_BT11_K": round(float(T), 2), "otsu_refl193": round(float(R), 4),
           "cold_frac": round(float(cold.mean()), 4), "IoU(cold,high193)": round(iou(cold, high), 3)}
    for name, ids in [("parent", par), ("fine", heir)]:
        pred, frac, n = oracle(ids, cold, valid)
        mixed = (frac > 0.1) & (frac < 0.9)
        res[name] = {"n_clusters": int(len(frac)), "oracle_IoU_vs_cold": round(iou(pred, cold), 3),
                     "edge_agreement_1px": round(edge_agree(pred, cold), 3),
                     "n_mixed_clusters(10-90%cold)": int(mixed.sum()),
                     "pixels_in_mixed_clusters": round(float(n[mixed].sum() / n.sum()), 3)}
        np.save(f"{stem}_oracle_{name}_{r0}_{r1}.npy", pred)
    np.save(f"{stem}_cold_{r0}_{r1}.npy", cold)
    print(json.dumps(res, indent=1)); json.dump(res, open(f"{stem}_oracle_{r0}_{r1}.json", "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
