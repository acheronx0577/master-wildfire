"""Faint-haze test against a smoke-free Sentinel-2 background (2026-12-04).

The single-pass blue-excess test compares a pixel's blue with an average clear land; the multi-pass background failed
because the haze never leaves. Here every MASTER pixel gets its OWN clear-day surface from Sentinel-2 L2A
(data/sentinel2, dates with low aerosol: 2026-07-11 first, then 07-31 and 06-23 to fill gaps; code/s2_fetch.py).

Per track:
  1. Look up the S2 composite (first valid of the dates, SCL classes vegetation / bare / water only) at each MASTER pixel.
  2. Fit MASTER clear-sky blue: r046 = a * S2_blue + c(swath column), on calibration pixels = physics-teacher LAND with a
     low single-pass excess, trimmed twice (drop the top 20 % residuals) so any haze inside them does not set the fit.
     c(column) absorbs path radiance and its change with view angle.
  3. s2_excess = r046 - fit. Faint smoke shows as positive excess over that spot's own clear-day ground.
Check (track 01, like the multi-pass test): Hades's thin-smoke/smoke clicks that the shipped model calls land
("misses") vs. those it calls smoke ("hits") vs. teacher land far from any plume.
Writes out/s2bg/tNN_s2ex.npz and out/s2bg/check.json, out/s2bg/t01_s2excess.png.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import glob, json, os, sys
import numpy as np
from scipy import ndimage as ndi
import selflearn as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "s2bg"); os.makedirs(OUT, exist_ok=True)
DATES = ["2026-07-11", "2026-07-31", "2026-06-23"]
GOOD_SCL = (4, 5, 6)                                   # vegetation, not vegetated, water
ILLUM = True

def composite():
    comp = None
    for d in DATES:
        with np.load(os.path.join(ROOT, "data", "sentinel2", f"s2_{d}.npz")) as z:
            ok = np.isin(z["scl"], GOOD_SCL) & np.isfinite(z["blue"].astype(np.float32))
            if comp is None:
                comp = {k: np.full(z["blue"].shape, np.nan, np.float32) for k in ("blue", "red", "swir22")}
                geo = (float(z["N"]), float(z["W"]), float(z["dlat"]), float(z["dlon"]))
            for k in comp:
                v = z[k].astype(np.float32); fill = np.isnan(comp[k]) & ok; comp[k][fill] = v[fill]
    return comp, geo

def excess(t, comp, geo, b=None, lab=None):
    N, W, dlat, dlon = geo
    with np.load(os.path.join(ROOT, "out", "final", f"t{t}_classes.npz")) as d:
        lat, lon = d["lat"].astype(np.float64), d["lon"].astype(np.float64)
    if b is None: b, *_ = S.load(glob.glob(os.path.join(ROOT, "l1b", f"*_{t}_*.hdf"))[0])
    if lab is None: lab, _ = S.autolabel(b)
    iy = np.clip(((N - lat) / dlat).astype(int), 0, comp["blue"].shape[0] - 1)
    ix = np.clip(((lon - W) / dlon).astype(int), 0, comp["blue"].shape[1] - 1)
    ok = np.isfinite(lat) & np.isfinite(lon)
    sb0 = np.where(ok, comp["blue"][iy, ix], np.nan); ss = np.where(ok, comp["swir22"][iy, ix], np.nan)
    # illumination: afternoon MASTER vs late-morning S2 light the slopes differently. 2.2 um passes thin smoke, so
    # MASTER r216 / S2 swir22 measures each spot's relative illumination (smoothed 5 px, clipped 0.2-3).
    illum = np.clip(ndi.uniform_filter(np.nan_to_num(b[20] / np.where(ss > 0.02, ss, np.nan), nan=1.0), 5), 0.2, 3)
    sb = sb0 * illum if ILLUM else sb0
    r046 = b[0]; single = S.blue_excess(b)
    cal = (lab == 4) & np.isfinite(sb) & (single < 0.02) & np.isfinite(r046)
    L, P = r046.shape; col = np.broadcast_to(np.arange(P)[None, :] // 40, (L, P))
    nb = col.max() + 1
    use = cal.copy()
    for _ in range(3):
        # design: [S2 blue, one-hot column bin]
        yy = r046[use]; xb = sb[use]; cb = col[use]
        A = np.zeros((yy.size, 1 + nb), np.float32); A[:, 0] = xb; A[np.arange(yy.size), 1 + cb] = 1
        sub = np.random.default_rng(0).choice(yy.size, min(yy.size, 400000), replace=False)
        coef, *_ = np.linalg.lstsq(A[sub], yy[sub], rcond=None)
        pred_all = coef[0] * sb + coef[1:][col]
        res = r046 - pred_all
        thr = np.nanpercentile(res[use], 80); use = use & (res <= thr)
    ex = (r046 - pred_all).astype(np.float32)
    # empty column bins (no calibration pixels) -> NaN
    have = np.bincount(col[cal], minlength=nb) > 50; ex[:, ~np.repeat(have, 40)[:P]] = np.nan
    r2 = 1 - np.nanvar((r046 - pred_all)[cal]) / np.nanvar(r046[cal])
    return ex, float(coef[0]), int(cal.sum()), float(r2)

if __name__ == "__main__":
    comp, geo = composite()
    print("S2 composite valid %.0f%%" % (100 * np.isfinite(comp["blue"]).mean()), flush=True)
    tracks = sys.argv[1:] or ["01"]
    res = {}
    for t in tracks:
        b, *_ = S.load(glob.glob(os.path.join(ROOT, "l1b", f"*_{t}_*.hdf"))[0]); lab, _ = S.autolabel(b)

        ILLUM = False; _, a0, _, r20 = excess(t, comp, geo, b, lab)
        ILLUM = True; ex, a, ncal, r2 = excess(t, comp, geo, b, lab)
        np.savez_compressed(os.path.join(OUT, f"t{t}_s2ex.npz"), s2_excess=ex.astype(np.float16))
        # misses are judged on the model BEFORE it saw the clicks (same 16 as the multi-pass test)
        with np.load(os.path.join(ROOT, "out", "final_pre_clicks", f"t{t}_classes.npz")) as d: fin = d["classes"]
        single = S.blue_excess(b)
        plume = ndi.binary_dilation(np.isin(fin, [3, 6, 1]), iterations=100)
        far = (lab == 4) & ~plume & np.isfinite(ex)
        r = {"fit_R2_no_illum": round(r20, 3), "fit_R2_illum": round(r2, 3), "slope_vs_S2_blue": round(a, 3), "n_calibration": ncal, "coverage_%": round(100 * float(np.isfinite(ex).mean()), 1),
             "far_clear_land": {"median": round(float(np.nanmedian(ex[far])), 4) if far.any() else None,
                                "p90": round(float(np.nanpercentile(ex[far], 90)), 4) if far.any() else None, "n": int(far.sum())}}
        if t == "01":
            cl = [c for c in json.load(open(os.path.join(ROOT, S.CLICK_FILE), encoding="utf-8"))["clicks"]
                  if c["track"] == "01" and c["cls"] in ("SMOKE", "THIN_SMOKE")]
            def win(a, c): return float(np.nanmedian(a[max(c["line"] - 1, 0):c["line"] + 2, max(c["px"] - 1, 0):c["px"] + 2]))
            miss = [c for c in cl if fin[c["line"], c["px"]] == 4]; hit = [c for c in cl if fin[c["line"], c["px"]] in (3, 6)]
            thr = r["far_clear_land"]["p90"]
            r["haze_misses"] = {"n": len(miss), "s2_excess_median": round(float(np.nanmedian([win(ex, c) for c in miss])), 4),
                                "single_excess_median": round(float(np.nanmedian([win(single, c) for c in miss])), 4),
                                "caught_above_far_land_p90": int(sum(win(ex, c) > thr for c in miss))}
            r["haze_hits"] = {"n": len(hit), "s2_excess_median": round(float(np.nanmedian([win(ex, c) for c in hit])), 4)}
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 3, figsize=(18, 14))
            from PIL import Image
            ax[0].imshow(np.asarray(Image.open(os.path.join(ROOT, "out", "clicktool", "img", "t01_true.jpg"))), aspect="auto"); ax[0].set_title("track 01 true colour")
            ax[1].imshow(single, vmin=-0.02, vmax=0.08, cmap="magma", aspect="auto"); ax[1].set_title("single-pass blue excess (old test)")
            im = ax[2].imshow(ex, vmin=-0.02, vmax=0.08, cmap="magma", aspect="auto"); ax[2].set_title("blue excess over Sentinel-2 clear-day ground (new)")
            for c in miss: ax[2].plot(c["px"], c["line"], "c+", ms=12, mew=2)
            for c in hit: ax[2].plot(c["px"], c["line"], "g+", ms=8)
            plt.colorbar(im, ax=ax[2], fraction=0.03); fig.suptitle("cyan + = Hades smoke clicks the model calls land; green + = clicks it gets right")
            plt.tight_layout(); plt.savefig(os.path.join(OUT, "t01_s2excess.png"), dpi=45); plt.close(fig)
        res[t] = r; print(t, json.dumps(r), flush=True)
    json.dump(res, open(os.path.join(OUT, "check.json"), "w", encoding="utf-8"), indent=1)
