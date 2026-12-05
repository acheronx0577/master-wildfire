"""Wrap the shipped predict path (same steps as code/run_flight.py and code/predict_all.py).

Does not change model logic — only orchestrates selflearn + optional GeoTIFF export for the local app.
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import sys
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from rasterio.transform import from_origin
from scipy.spatial import cKDTree

# Repo root on sys.path so `import selflearn` matches the CLI scripts.
_CODE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_CODE)
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)
import selflearn as S  # noqa: E402

DEFAULT_MODEL = os.path.join(_ROOT, "out", "selflearn", "model.pkl")
MODEL_SETUP_COMMAND = "python code/selflearn.py"
DEFAULT_SAND_CREEK_GLOB = "l1b/MASTERL1B_2668100_*.hdf"

CLASS_FRIENDLY: dict[str, tuple[str, str]] = {
    "not_classified": ("Not classified", "Sun was too low here, so this pixel was skipped."),
    "fire_interim": ("Fire (hot spots)", "Active fire detected by heat — interim mask, not the official fire product."),
    "veil": ("Thin cloud", "High, wispy cloud (veil) over the scene."),
    "smoke": ("Smoke", "The smoke plume — haze above land, not including the column directly over fire."),
    "land": ("Land", "Clear ground with no smoke or cloud."),
    "water": ("Water", "Lakes, rivers, or open water."),
    "column_smoke": ("Column smoke", "The plume column connected to fire — the rising core above heat."),
    "detached_cloud": ("Detached cloud", "Cold cloud tops that are not tied to the fire plume."),
}

CLASS_INFO = [
    (0, "not_classified", "Not classified (sun too low)", "#000000"),
    (1, "fire_interim", "Fire (interim hot-pixel mask)", "#ff2222"),
    (2, "veil", "Thin cloud (veil)", "#ffee55"),
    (3, "smoke", "Smoke", "#d9b26f"),
    (4, "land", "Land", "#2e9e3c"),
    (5, "water", "Water", "#1e5aff"),
    (6, "column_smoke", "Column smoke (plume top connected to fire)", "#ff9900"),
    (7, "detached_cloud", "Detached cloud", "#33ddff"),
]

CMAP = ListedColormap([c[3] for c in CLASS_INFO])
GTIFF_CMAP = {k: tuple(int(c[i : i + 2], 16) for i in (1, 3, 5)) + (255,) for k, _, _, c in CLASS_INFO}
GTIFF_NAMES = {k: name for k, name, _, _ in CLASS_INFO if k > 0}


@dataclass
class TrackResult:
    track_id: str
    hdf_path: str
    classes: np.ndarray
    conf: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    rgb: np.ndarray
    share_pct: dict
    npz_path: str
    classes_tif: Optional[str] = None
    conf_tif: Optional[str] = None
    overlay_png: Optional[str] = None
    mask_png: Optional[str] = None


ProgressCb = Callable[[float, str], None]


def repo_root() -> str:
    return _ROOT


def resolve_hdf_paths(source: str) -> list[str]:
    """Expand a file path, folder, or glob to sorted MASTER L1B HDF paths."""
    source = (source or "").strip()
    if not source:
        return []
    if any(ch in source for ch in "*?[]"):
        paths = sorted(glob.glob(os.path.expanduser(source)))
    elif os.path.isdir(source):
        paths = sorted(glob.glob(os.path.join(source, "MASTERL1B_*.hdf")))
        if not paths:
            paths = sorted(glob.glob(os.path.join(source, "*.hdf")))
    elif os.path.isfile(source):
        paths = [source]
    else:
        paths = sorted(glob.glob(os.path.expanduser(source)))
    return [p for p in paths if p.lower().endswith((".hdf", ".he5"))]


def track_id_from_path(hdf_path: str) -> str:
    base = os.path.basename(hdf_path)
    parts = base.split("_")
    return parts[2] if len(parts) > 2 else os.path.splitext(base)[0]


def ensure_model(model_path: str) -> str:
    model_path = os.path.expanduser(model_path or DEFAULT_MODEL)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            "We could not find the classifier model (model.pkl). "
            f"From the repo folder, run: {MODEL_SETUP_COMMAND} "
            "(needs Sand Creek L1B in l1b/; takes a few minutes on CPU)."
        )
    return model_path


def configure_device(_choice: str) -> str:
    """Inference uses scikit-learn on CPU; choice is accepted for future GPU paths."""
    return "cpu"


def predict_one_track(
    hdf_path: str,
    model_path: str,
    out_dir: str,
    *,
    progress: Optional[ProgressCb] = None,
) -> TrackResult:
    """Run the frozen predict path for one granule (mirrors code/run_flight.py inner loop)."""
    def tick(p: float, msg: str) -> None:
        if progress:
            progress(p, msg)

    model_path = ensure_model(model_path)
    os.makedirs(out_dir, exist_ok=True)
    tick(0.05, "Loading model")
    model = pickle.load(open(model_path, "rb"))

    tick(0.15, f"Reading {os.path.basename(hdf_path)}")
    b, mu, lat, lon = S.load(hdf_path)
    tick(0.35, "Building features")
    F = S.features(b, mu)
    lab, hot = S.autolabel(b)
    tick(0.55, "Classifier predict")
    prob = S.predict(model, F, b)
    pred = S.despeckle(model.classes_[prob.argmax(-1)].astype(np.uint8), prob, model.classes_)
    pred = S.plume_guard(pred, prob, model.classes_, lab, b)
    fin = S.apply_rule(pred, hot)
    conf = prob.max(-1)
    fin[S.fire_mask(b)] = 1
    ood = S.out_of_domain(mu)
    fin[ood] = 0

    t = track_id_from_path(hdf_path)
    npz_path = os.path.join(out_dir, f"t{t}_classes.npz")
    np.savez_compressed(npz_path, classes=fin, conf=conf.astype(np.float16), lat=lat, lon=lon)

    share = {name: round(100 * float((fin == k).mean()), 2) for k, name, _, _ in CLASS_INFO}

    rgb = np.dstack([np.clip(b[i] / np.percentile(b[i], 98), 0, 1) for i in (4, 2, 0)]) ** 0.8
    tick(1.0, "Done")
    return TrackResult(
        track_id=t,
        hdf_path=hdf_path,
        classes=fin,
        conf=conf,
        lat=lat,
        lon=lon,
        rgb=rgb,
        share_pct=share,
        npz_path=npz_path,
    )


def write_geotiff_track(npz_path: str, geotiff_dir: str) -> tuple[str, str]:
    """Single-track GeoTIFF export (same logic as code/write_geotiff.py)."""
    os.makedirs(geotiff_dir, exist_ok=True)
    t = os.path.basename(npz_path)[1:3]
    d = np.load(npz_path)
    cls, conf, lat, lon = d["classes"], d["conf"].astype(np.float32), d["lat"].astype(np.float64), d["lon"].astype(np.float64)
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90)
    lat0 = np.nanmean(lat[ok])
    kx = np.cos(np.radians(lat0))
    dy = np.nanmedian(np.hypot(np.diff(lat, axis=0), np.diff(lon, axis=0) * kx))
    dx = np.nanmedian(np.hypot(np.diff(lat, axis=1), np.diff(lon, axis=1) * kx))
    res = float(min(dx, dy))
    W, E, S, N = lon[ok].min(), lon[ok].max(), lat[ok].min(), lat[ok].max()
    nx = int(np.ceil((E - W) * kx / res)) + 1
    ny = int(np.ceil((N - S) / res)) + 1
    resx = res / kx
    tree = cKDTree(np.c_[lat[ok], lon[ok] * kx])
    gy, gx = np.mgrid[0:ny, 0:nx]
    glat = N - (gy + 0.5) * res
    glon = W + (gx + 0.5) * resx
    dist, idx = tree.query(np.c_[glat.ravel(), glon.ravel() * kx], distance_upper_bound=1.5 * max(dx, dy))
    hit = np.isfinite(dist)
    out_c = np.zeros(ny * nx, np.uint8)
    out_c[hit] = cls[ok][idx[hit]]
    out_f = np.full(ny * nx, np.nan, np.float32)
    out_f[hit] = conf[ok][idx[hit]]
    tr = from_origin(W, N, resx, res)
    prof = dict(driver="GTiff", height=ny, width=nx, count=1, crs="EPSG:4326", transform=tr, compress="deflate", tiled=True)
    classes_tif = os.path.join(geotiff_dir, f"t{t}_classes.tif")
    conf_tif = os.path.join(geotiff_dir, f"t{t}_conf.tif")
    with rasterio.open(classes_tif, "w", dtype="uint8", nodata=0, **prof) as w:
        w.write(out_c.reshape(ny, nx), 1)
        w.write_colormap(1, GTIFF_CMAP)
        w.update_tags(classes=json.dumps(GTIFF_NAMES), source="MASTER self-learned model (local app)")
    with rasterio.open(conf_tif, "w", dtype="float32", nodata=np.nan, **prof) as w:
        w.write(out_f.reshape(ny, nx), 1)
    return classes_tif, conf_tif


def _class_lut_rgb() -> np.ndarray:
    return np.array(
        [tuple(int(h[i : i + 2], 16) for i in (1, 3, 5)) for *_, h in CLASS_INFO],
        dtype=np.uint8,
    )


def render_overlay_preview_png(
    result: TrackResult, path: str, *, downsample: int = 2, alpha: float = 0.55
) -> str:
    """Frameless PNG for in-app compare (no axes, title, or letterboxing)."""
    from PIL import Image

    rgb = result.rgb[::downsample, ::downsample]
    fin = result.classes[::downsample, ::downsample]
    base = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    lut = _class_lut_rgb()
    over = lut[fin.clip(0, len(lut) - 1)].astype(np.float32)
    out = (base.astype(np.float32) * (1.0 - alpha) + over * alpha).astype(np.uint8)
    Image.fromarray(out, mode="RGB").save(path, optimize=True)
    return path


def render_mask_preview_png(result: TrackResult, path: str, *, downsample: int = 2) -> str:
    """Frameless class-mask PNG for in-app compare."""
    from PIL import Image

    fin = result.classes[::downsample, ::downsample]
    lut = _class_lut_rgb()
    Image.fromarray(lut[fin.clip(0, len(lut) - 1)], mode="RGB").save(path, optimize=True)
    return path


def render_overlay_png(result: TrackResult, path: str, *, downsample: int = 2, alpha: float = 0.55) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb = result.rgb[::downsample, ::downsample]
    fin = result.classes[::downsample, ::downsample]
    fig, ax = plt.subplots(1, 1, figsize=(12, 8), dpi=100)
    ax.imshow(rgb, aspect="auto")
    ax.imshow(fin, cmap=CMAP, vmin=0, vmax=7, aspect="auto", interpolation="nearest", alpha=alpha)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"Track {result.track_id}: true colour + classes")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    result.overlay_png = path
    return path


def render_mask_png(result: TrackResult, path: str, *, downsample: int = 2) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fin = result.classes[::downsample, ::downsample]
    fig, ax = plt.subplots(1, 1, figsize=(12, 8), dpi=100)
    ax.imshow(fin, cmap=CMAP, vmin=0, vmax=7, aspect="auto", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"Track {result.track_id}: class mask")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    result.mask_png = path
    return path


def share_markdown(share: dict) -> str:
    lines = ["| Class | Share (%) |", "| --- | ---: |"]
    for _k, name, label, _c in CLASS_INFO:
        if name in share:
            lines.append(f"| {label} | {share[name]:.2f} |")
    return "\n".join(lines)


def legend_markdown() -> str:
    return "\n".join(f"- **{label}**" for _k, _n, label, color in CLASS_INFO)


def legend_items() -> list[dict]:
    out: list[dict] = []
    for k, name, label, color in CLASS_INFO:
        title, help_text = CLASS_FRIENDLY.get(name, (label, ""))
        out.append(
            {
                "code": k,
                "key": name,
                "label": label,
                "title": title,
                "help": help_text,
                "color": color,
            }
        )
    return out


def sand_creek_track_ids() -> list[str]:
    paths = resolve_hdf_paths(os.path.join(_ROOT, DEFAULT_SAND_CREEK_GLOB))
    ids = sorted({track_id_from_path(p) for p in paths})
    return ids if ids else [f"{i:02d}" for i in range(1, 20)]


def run_batch(
    hdf_paths: Iterable[str],
    model_path: str,
    out_dir: str,
    *,
    write_geotiff: bool = True,
    progress: Optional[ProgressCb] = None,
) -> list[TrackResult]:
    paths = list(hdf_paths)
    results: list[TrackResult] = []
    n = len(paths)
    for i, p in enumerate(paths):
        base = 0.0 if n == 1 else i / n
        span = 1.0 if n == 1 else 1.0 / n

        def wrapped(pct: float, msg: str, _b=base, _s=span) -> None:
            if progress:
                progress(_b + _s * min(1.0, pct), msg)

        res = predict_one_track(p, model_path, out_dir, progress=wrapped)
        if write_geotiff:
            gt_dir = os.path.join(out_dir, "geotiff")
            classes_tif, conf_tif = write_geotiff_track(res.npz_path, gt_dir)
            res.classes_tif, res.conf_tif = classes_tif, conf_tif
        results.append(res)
    return results