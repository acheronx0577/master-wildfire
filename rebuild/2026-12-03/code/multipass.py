"""Multi-pass clear-ground background (2026-12-04): self-supervision from the 19 repeat passes.

The 19 passes over about 4.5 h look at the same ground (every track's footprint overlaps 17-18 others). The ground
stays; smoke moves. For each cell of a common grid (EPSG:4326, about 66 m), the clear-ground blue reflectance is taken
from the clearest passes. Faint smoke over bright ground then shows as excess blue over THAT spot's own background,
instead of over an average clear land, which is where the single-pass test fails.

Steps:
 1. Bin every pass onto the grid, mean per cell: r046, r216, BT11.
 2. Per cell and pass, mark usable: warm (BT11 > 285 K, so no cold tops) and not shadowed (r216 >= 0.8 x the cell's
    median r216 over passes).
 3. Background ref046 = 2nd-lowest usable r046 over passes. The 2nd, not the minimum, so one odd pass cannot set it.
    At least 3 usable passes are required.
 4. Per pass: excess = r046 - ref046. Remove the pass's view-angle / sun offset: subtract, per 40-px swath-column bin,
    the 25th percentile of excess over cells with r216 > 0.05 and a low single-pass blue excess.
 5. Map back to every swath pixel: mp_excess (float16; NaN where no background).
Writes out/multipass/tNN_mp.npz (mp_excess, n_passes) and grid.npz.
"""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selflearn as S

OUT = "out/multipass"; os.makedirs(OUT, exist_ok=True)
DLAT = 0.0006                                         # about 66 m
files = sorted(glob.glob("l1b/MASTERL1B_2668100_*.hdf")); tracks = [os.path.basename(f).split("_")[2] for f in files]

geo = {}
for f, t in zip(files, tracks):
    d = np.load(f"out/final/t{t}_classes.npz"); geo[t] = (d["lat"].astype(np.float64), d["lon"].astype(np.float64))
lat_all = np.concatenate([g[0][np.isfinite(g[0])].ravel()[::50] for g in geo.values()])
lon_all = np.concatenate([g[1][np.isfinite(g[1])].ravel()[::50] for g in geo.values()])
N, Wl, Slat = lat_all.max() + .01, lon_all.min() - .01, lat_all.min() - .01
DLON = DLAT / np.cos(np.radians((N + Slat) / 2))
ny = int((N - Slat) / DLAT) + 1; nx = int((lon_all.max() + .01 - Wl) / DLON) + 1; ncell = ny * nx
print("grid", ny, nx, flush=True)
np.savez_compressed(f"{OUT}/grid.npz", N=N, W=Wl, dlat=DLAT, dlon=DLON, ny=ny, nx=nx)

cellidx, stack = {}, {k: np.full((len(tracks), ncell), np.nan, np.float32) for k in ("b", "s", "t")}
for n, (f, t) in enumerate(zip(files, tracks)):
    b, *_ = S.load(f); la, lo = geo[t]
    ok = np.isfinite(la) & np.isfinite(lo) & np.isfinite(b[0]) & np.isfinite(b[20]) & np.isfinite(b[47])
    iy = ((N - la) / DLAT).astype(int); ix = ((lo - Wl) / DLON).astype(int)
    ci = np.where(ok, iy * nx + ix, -1); cellidx[t] = ci
    c = ci[ok]; cnt = np.bincount(c, minlength=ncell); has = cnt > 0
    for k, band in (("b", b[0]), ("s", b[20]), ("t", b[47])):
        stack[k][n, has] = (np.bincount(c, band[ok], minlength=ncell)[has] / cnt[has])
    print(t, "binned", int(has.sum()), "cells", flush=True)

s_med = np.nanmedian(stack["s"], axis=0)
usable = (stack["t"] > 285) & (stack["s"] >= 0.8 * s_med[None])
bb = np.where(usable, stack["b"], np.nan)
nuse = np.isfinite(bb).sum(0)
srt = np.sort(bb, axis=0)                                       # NaN sorted last
ref = np.where(nuse >= 3, srt[1], np.nan)
print("cells with background:", int(np.isfinite(ref).sum()), "of", int((nuse > 0).sum()), "observed", flush=True)

for n, (f, t) in enumerate(zip(files, tracks)):
    ci = cellidx[t]; L, P = ci.shape; ok = ci >= 0
    b, *_ = S.load(f)
    ex = np.full((L, P), np.nan, np.float32)
    ex[ok] = b[0][ok] - ref[ci[ok]]
    single = S.blue_excess(b)
    calib = ok & np.isfinite(ex) & (b[20] > 0.05) & (single < 0.02) & (b[47] > 285)
    edges = np.arange(0, P + 40, 40); cen, base = [], []
    for a in edges[:-1]:
        e = ex[:, a:a + 40][calib[:, a:a + 40]]
        if e.size > 300: cen.append(a + 20); base.append(np.percentile(e, 25))
    if len(cen) >= 4: ex = ex - np.interp(np.arange(P), cen, base)[None, :]
    npass = np.zeros((L, P), np.uint8); npass[ok] = nuse[ci[ok]]
    np.savez_compressed(f"{OUT}/t{t}_mp.npz", mp_excess=ex.astype(np.float16), n_passes=npass)
    print(t, "mp_excess median %.3f, p90 %.3f, coverage %.0f%%" % (np.nanmedian(ex), np.nanpercentile(ex, 90), 100 * np.isfinite(ex).mean()), flush=True)
