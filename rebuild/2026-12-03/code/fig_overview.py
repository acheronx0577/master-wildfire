"""Overview panels for one encoded track: true colour, BT 3.9, BT 11.2, 1.93um refl, parent clusters, fine clusters."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures  # archive pictures before overwriting (Hades: lose none)
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

def stretch(a, lo=2, hi=98):
    v = np.nanpercentile(a, [lo, hi]); return np.clip((a - v[0]) / (v[1] - v[0] + 1e-9), 0, 1)

def rand_cmap_img(ids, seed=0):
    u = np.unique(ids); rng = np.random.default_rng(seed); col = rng.random((len(u), 3))
    idx = np.searchsorted(u, ids); img = col[idx]; img[ids < 0] = 0; return img

def main(stem, rows=None):
    ph = np.load(stem + "_phys.npz"); cl = np.load(stem + "_clusters.npz")
    sl = slice(*rows) if rows else slice(None)
    rgb = np.dstack([stretch(ph["refl_B05"][sl]), stretch(ph["refl_B03"][sl]), stretch(ph["refl_B01"][sl])]) ** 0.8
    heir = cl["parent"].astype(np.int32) * 100 + cl["child"]
    panels = [("True colour (B5/B3/B1)", rgb, None),
              ("BT 3.91 um (B31) K", ph["bt_B31"][sl], "inferno"),
              ("BT 11.22 um (B48) K", ph["bt_B48"][sl], "RdYlBu_r"),
              ("Refl 1.93 um (B18)", ph["refl_B18"][sl], "gray"),
              ("SIT-FUSE parent clusters", rand_cmap_img(cl["parent"][sl]), None),
              ("SIT-FUSE fine (parent*100+child)", rand_cmap_img(heir[sl], 1), None)]
    fig, ax = plt.subplots(1, 6, figsize=(24, 14))
    for a, (t, im, cm) in zip(ax, panels):
        if cm:
            v = np.nanpercentile(im, [2, 98]); h = a.imshow(im, cmap=cm, vmin=v[0], vmax=v[1], aspect="auto")
            plt.colorbar(h, ax=a, fraction=0.04)
        else: a.imshow(im, aspect="auto")
        a.set_title(t, fontsize=10); a.set_xlabel("pixel"); a.set_ylabel("scan line")
    if rows:
        for a in ax: a.set_yticks(a.get_yticks()); a.set_yticklabels([int(t + rows[0]) for t in a.get_yticks()])
    plt.tight_layout(); out = stem + (f"_overview_{rows[0]}_{rows[1]}.png" if rows else "_overview.png")
    plt.savefig(out, dpi=70); print(out)

if __name__ == "__main__":
    main(sys.argv[1], tuple(map(int, sys.argv[2:4])) if len(sys.argv) > 3 else None)
