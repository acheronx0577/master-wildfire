"""Fusion step 1 (Hades 2026-12-04: "Yes, try fusion"): what each SIT-FUSE cluster means, learned from the lidar on
EVEN passes only (odd passes stay a hidden test).

For every fine cluster (parent*100 + child) and every parent: counts of lidar top class (cloud / aerosol / clear) over the
even-pass nadir columns where it is the majority. Smoothed cloud probability:
    p_cloud = (n_cloud + K * prior) / (n + K),  K = 5, prior = parent's p_cloud (parent: overall even-pass cloud share).
Writes out/sitfuse_compare/cluster_cloud_prob.json: {"fine": {id: p}, "parent": {id: p}, "prior": p, "counts": ...}.
selflearn turns this into a per-pixel feature (sitfuse cloud probability) when TEACH['fuse_on'] is set.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import Counter, defaultdict
import sitfuse_vs_model as V

K = 5.0

if __name__ == "__main__":
    rows = [r for r in V.columns() if not r["odd"]]
    prior = sum(r["cpl"] == "cloud" for r in rows) / len(rows)
    cp, cf = defaultdict(Counter), defaultdict(Counter)
    for r in rows: cp[r["parent"]][r["cpl"]] += 1; cf[r["fine"]][r["cpl"]] += 1
    pp = {int(k): (c["cloud"] + K * prior) / (sum(c.values()) + K) for k, c in cp.items()}
    pf = {int(k): (c["cloud"] + K * pp.get(int(k) // 100, prior)) / (sum(c.values()) + K) for k, c in cf.items()}
    out = {"prior": prior, "K": K, "parent": pp, "fine": pf,
           "counts_fine": {int(k): dict(c) for k, c in cf.items()}, "n_even_columns": len(rows)}
    json.dump(out, open("out/sitfuse_compare/cluster_cloud_prob.json", "w", encoding="utf-8"), indent=1)
    top = sorted(pf.items(), key=lambda kv: -kv[1])[:10]
    print("prior", round(prior, 3), "fine clusters", len(pf), "parents", len(pp))
    print("most cloud-like fine clusters:", [(k, round(p, 2), dict(cf[k])) for k, p in top])
