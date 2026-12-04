"""GOES-18 referee (2026-12-04): compare the model's maps with NOAA's operational satellite products.

GOES products are made by other algorithms on another satellite, so they are an independent check, but a coarse one:
one ABI pixel is about 3 x 3.5 km here, which is 100 x 100 MASTER pixels. So the comparison is per ABI pixel:
  * MASTER side: fraction of the ABI pixel's MASTER pixels in each class.
  * GOES side: ADP Smoke flag (smoke_present), ACM cloud mask (cloudy / probably cloudy), FDC fire mask (fire codes).
Checks (physics, not policy):
  smoke  : ABI pixels GOES calls smoke -> MASTER should see smoke (3) or column smoke (6) in >= 25 % of the pixel.
           ABI pixels MASTER calls >= 50 % smoke/column -> how often does GOES say smoke, cloud, or neither.
  cloud  : ABI pixels MASTER calls >= 50 % detached cloud (7) -> GOES cloudy?  GOES cloudy -> MASTER cloud/veil/column?
  fire   : GOES fire pixels -> MASTER fire inside the pixel (with 1 ABI pixel of slack for parallax and geolocation).
Caveats: GOES views from -137 deg at about 60 deg zenith, so anything high (cloud tops 6-9 km) is shifted about
10-15 km on the GOES grid (parallax, not corrected here); ADP does not flag smoke under or next to cloud; the
nearest GOES scan is up to 5 min off the MASTER pass.
Writes out/goes/goes_score.json and out/goes/goes_vs_master.png.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import json, os
import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL_DIR = os.path.join("out", "final")   # where tNN_classes.npz (with lat/lon) live
OUT = os.path.join(ROOT, "out", "goes"); os.makedirs(OUT, exist_ok=True)
FIRE_CODES = {10, 11, 12, 13, 14, 15, 30, 31, 32, 33, 34, 35}

def geos_index(f, lat, lon):
    """ABI fixed-grid row/col for lat/lon (GOES-R PUG vol. 4, section 4.2.8)."""
    p = f["goes_imager_projection"].attrs
    a, b = float(p["semi_major_axis"][0]), float(p["semi_minor_axis"][0]); H = float(p["perspective_point_height"][0]) + a
    l0 = np.radians(float(p["longitude_of_projection_origin"][0])); e2 = (a * a - b * b) / (a * a)
    phi = np.arctan((b * b) / (a * a) * np.tan(np.radians(lat))); lam = np.radians(lon)
    rc = b / np.sqrt(1 - e2 * np.cos(phi) ** 2)
    sx = H - rc * np.cos(phi) * np.cos(lam - l0); sy = -rc * np.cos(phi) * np.sin(lam - l0); sz = rc * np.sin(phi)
    x = np.arcsin(-sy / np.sqrt(sx * sx + sy * sy + sz * sz)); y = np.arctan(sz / sx)
    X, Y = f["x"].attrs, f["y"].attrs
    col = np.rint((x - X["add_offset"][0]) / X["scale_factor"][0]).astype(int)
    row = np.rint((y - Y["add_offset"][0]) / Y["scale_factor"][0]).astype(int)
    return row, col

def raw(f, k):
    return f[k][...]

def score_track(t, info, fin_classes=None, step=3):
    d = np.load(os.path.join(ROOT, FINAL_DIR, f"t{t}_classes.npz"))
    cls = (fin_classes if fin_classes is not None else d["classes"])[::step, ::step]
    lat, lon = d["lat"][::step, ::step].astype(np.float64), d["lon"][::step, ::step].astype(np.float64)
    ok = np.isfinite(lat) & np.isfinite(lon)
    F = {k: h5py.File(os.path.join(ROOT, v["file"]), "r") for k, v in info.items() if k.startswith("ABI")}
    r, c = geos_index(F["ABI-L2-ACMC"], lat[ok], lon[ok]); cl = cls[ok]
    key = r * 10000 + c; u, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv); frac = {k: np.bincount(inv, (np.isin(cl, v)).astype(float)) / n
                                  for k, v in {"smoke": [3, 6], "cloud": [7], "veil": [2], "fire": [1], "clear": [4, 5]}.items()}
    ur, uc = u // 10000, u % 10000
    smoke = raw(F["ABI-L2-ADPC"], "Smoke")[ur, uc]; acm = raw(F["ABI-L2-ACMC"], "ACM")[ur, uc]
    fm = raw(F["ABI-L2-FDCC"], "Mask")
    firegrid = np.isin(fm, list(FIRE_CODES))
    from scipy.ndimage import binary_dilation
    fire_near = binary_dilation(firegrid, iterations=1)[ur, uc]; fire_here = firegrid[ur, uc]
    full = n >= 0.5 * np.median(n)                                     # ABI pixels well covered by the swath
    s = {}
    gs = full & (smoke == 1)
    s["goes_smoke_px"] = int(gs.sum())
    s["goes_smoke_master_smoke_%"] = round(100 * float((frac["smoke"][gs] >= 0.25).mean()), 1) if gs.any() else None
    ms = full & (frac["smoke"] >= 0.5); valid = ms & (smoke >= 0)
    s["master_smoke_px"] = int(ms.sum())
    s["master_smoke_goes"] = {"smoke": int((valid & (smoke == 1)).sum()), "cloudy": int((ms & (smoke != 1) & (acm >= 2) & (acm <= 3)).sum()),
                              "neither": int((ms & (smoke == 0) & (acm <= 1)).sum()), "no_adp": int((ms & (smoke < 0)).sum())}
    mc = full & (frac["cloud"] >= 0.5)
    s["master_cloud_px"] = int(mc.sum()); s["master_cloud_goes_cloudy_%"] = round(100 * float(((acm[mc] >= 2) & (acm[mc] <= 3)).mean()), 1) if mc.any() else None
    gc = full & (acm == 3)
    s["goes_cloudy_px"] = int(gc.sum())
    s["goes_cloudy_master"] = {k: round(float(frac[k][gc].mean()), 3) for k in frac} if gc.any() else None
    mclear = full & (frac["clear"] >= 0.9)
    s["master_clear_px"] = int(mclear.sum())
    s["master_clear_goes"] = {"smoke": int((mclear & (smoke == 1)).sum()), "cloudy": int((mclear & (acm == 3)).sum())}
    gf = fire_here & (n > 0)
    s["goes_fire_px"] = int(gf.sum()); s["goes_fire_master_fire_%"] = round(100 * float((frac["fire"][gf] > 0).mean()), 1) if gf.any() else None
    mf = full & (frac["fire"] > 0.001)
    s["master_fire_px"] = int(mf.sum()); s["master_fire_goes_fire_near_%"] = round(100 * float(fire_near[mf].mean()), 1) if mf.any() else None
    for f in F.values(): f.close()
    return s, (ur, uc, frac, smoke, acm, fire_here)

def summarize(res):
    """Totals over tracks and the headline percentages."""
    tot = {}
    def add(k, v):
        tot[k] = tot.get(k, 0) + v
    for t, s in res.items():
        gs = s["goes_smoke_px"]; add("goes_smoke_px", gs)
        if gs: add("goes_smoke_hit", round(gs * s["goes_smoke_master_smoke_%"] / 100))
        for k, v in s["master_smoke_goes"].items(): add("master_smoke_" + k, v)
        mc = s["master_cloud_px"]; add("master_cloud_px", mc)
        if mc: add("master_cloud_hit", round(mc * s["master_cloud_goes_cloudy_%"] / 100))
        add("master_clear_px", s["master_clear_px"]); add("master_clear_goes_smoke", s["master_clear_goes"]["smoke"]); add("master_clear_goes_cloudy", s["master_clear_goes"]["cloudy"])
        gf = s["goes_fire_px"]; add("goes_fire_px", gf)
        if gf: add("goes_fire_hit", round(gf * s["goes_fire_master_fire_%"] / 100))
        mf = s["master_fire_px"]; add("master_fire_px", mf)
        if mf: add("master_fire_hit", round(mf * s["master_fire_goes_fire_near_%"] / 100))
    pct = lambda a, b: round(100 * tot.get(a, 0) / tot[b], 1) if tot.get(b) else None
    return {"totals": tot,
            "goes_smoke_found_by_master_%": pct("goes_smoke_hit", "goes_smoke_px"),
            "master_cloud_confirmed_by_goes_%": pct("master_cloud_hit", "master_cloud_px"),
            "goes_fire_found_by_master_%": pct("goes_fire_hit", "goes_fire_px"),
            "master_fire_near_goes_fire_%": pct("master_fire_hit", "master_fire_px"),
            "master_clear_but_goes_smoke_%": pct("master_clear_goes_smoke", "master_clear_px"),
            "master_clear_but_goes_cloudy_%": pct("master_clear_goes_cloudy", "master_clear_px")}

if __name__ == "__main__":
    fetched = json.load(open(os.path.join(ROOT, "data", "goes18", "fetched.json"), encoding="utf-8"))
    res, keep = {}, {}
    for t, info in sorted(fetched.items()):
        res[t], keep[t] = score_track(t, info)
        print(t, json.dumps(res[t]), flush=True)
    summ = summarize(res)
    json.dump({"summary": summ, "per_track": res}, open(os.path.join(OUT, "goes_score.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(summ, indent=1))
    # picture: per track, ABI-pixel maps side by side (MASTER majority vs GOES)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ts = sorted(keep); fig, ax = plt.subplots(2, len(ts), figsize=(1.5 * len(ts), 8))
    for i, t in enumerate(ts):
        ur, uc, frac, smoke, acm, fh = keep[t]; r0, c0 = ur.min(), uc.min()
        A = np.full((ur.max() - r0 + 1, uc.max() - c0 + 1, 3), 1.0); B = A.copy()
        mcol = np.select([frac["fire"] > 0.001, frac["cloud"] >= .5, frac["smoke"] >= .5, frac["veil"] >= .5],
                         [0, 1, 2, 3], 4)
        pal = np.array([[1, 0, 0], [.2, .85, 1], [.85, .7, .43], [1, .93, .33], [.18, .62, .24]])
        A[ur - r0, uc - c0] = pal[mcol]
        gcol = np.select([fh, acm == 3, smoke == 1, acm == 2], [0, 1, 2, 3], 4); B[ur - r0, uc - c0] = pal[gcol]
        ax[0, i].imshow(A, aspect="auto", interpolation="nearest"); ax[1, i].imshow(B, aspect="auto", interpolation="nearest")
        ax[0, i].set_title(t, fontsize=8)
        for a in ax[:, i]: a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("MASTER model\n(per ABI pixel)"); ax[1, 0].set_ylabel("GOES-18 L2\n(ADP/ACM/FDC)")
    fig.suptitle("GOES-18 referee: red fire, cyan cloud, tan smoke, yellow veil / probably cloudy, green clear. "
                 f"GOES smoke found by MASTER {summ['goes_smoke_found_by_master_%']}%, MASTER cloud confirmed {summ['master_cloud_confirmed_by_goes_%']}%, "
                 f"GOES fire found {summ['goes_fire_found_by_master_%']}%", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "goes_vs_master.png"), dpi=70)
