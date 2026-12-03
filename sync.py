#!/usr/bin/env python3
"""Copy a new checkpoint from the MASTER working tree into this git repo.

Never writes back to the source tree. Does not commit or push.
Usage: ./sync.sh [/path/to/master-fire]
       python3 sync.py [/path/to/master-fire] [/path/to/repo]
"""
import os
import re
import sys
import shutil
from pathlib import Path

MAX_QA_BYTES = 2 * 1024 * 1024
MAX_VIEWER_BYTES = 5 * 1024 * 1024
MAX_FILE_BYTES = 50 * 1024 * 1024
# Version-suffix v1 only (do not treat NASA "V01" granule names as v1).
V1_NAME_RE = re.compile(r"(?:^|[/_\-])v1(?:[/_\-.]|$)")
FIGURE_NAMES = {
    "overview.png",
    "closeup_track09.png",
    "closeup_track10.png",
    "closeup_track11.png",
    "smoke_problem.png",
    "parity.png",
    "figure_stats.json",
}
LAYERS4_JSON = {
    "cluster_to_class4_v0.json",
    "class4_pixel_counts.json",
}
VRUN_ROOT_FILES = (
    "SHA256SUMS_copyback.txt",
    "SHA256SUMS_layers4_viewer_figures.txt",
    "mapped_class_pixel_counts.json",
)


def is_v1_name(name: str) -> bool:
    """True for v1 work-in-progress names; false for MASTER ...V01... granules."""
    return bool(V1_NAME_RE.search(name))


def copy_file(s: Path, d: Path) -> None:
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(s, d)


def sync_tree(sdir: Path, ddir: Path, *, predicate=None, wipe=True) -> None:
    if not sdir.is_dir():
        return
    wanted = []
    for root, dirs, files in os.walk(sdir):
        dirs[:] = [d for d in dirs if d not in {".pixi", ".git", "phase3", "__pycache__"}]
        for name in files:
            s = Path(root) / name
            rel = s.relative_to(sdir)
            if predicate and not predicate(s, rel):
                continue
            wanted.append(rel)
            copy_file(s, ddir / rel)
    if wipe and ddir.exists():
        existing = []
        for root, dirs, files in os.walk(ddir):
            dirs[:] = [d for d in dirs if d != ".git"]
            for name in files:
                existing.append((Path(root) / name).relative_to(ddir))
        for rel in existing:
            if rel not in wanted:
                (ddir / rel).unlink(missing_ok=True)
        for root, dirs, files in os.walk(ddir, topdown=False):
            if not dirs and not files and Path(root) != ddir:
                try:
                    Path(root).rmdir()
                except OSError:
                    pass


def main() -> int:
    repo_dir = Path(__file__).resolve().parent
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/master-fire").resolve()
    dest = Path(sys.argv[2] if len(sys.argv) > 2 else repo_dir).resolve()

    if not (src / "scripts").is_dir() or not (src / "STATUS.md").is_file():
        print(f"error: {src} does not look like the master-fire working tree", file=sys.stderr)
        return 1
    try:
        dest.relative_to(src)
        print("error: refusing to sync into the working tree itself", file=sys.stderr)
        return 1
    except ValueError:
        pass

    for name in ("STATUS.md", "RESULTS.md"):
        copy_file(src / name, dest / name)

    sync_tree(src / "scripts", dest / "scripts")
    sync_tree(src / "patches", dest / "patches")
    sync_tree(src / "manifests", dest / "manifests")
    sync_tree(src / "inventory", dest / "inventory")
    sync_tree(src / "logs", dest / "logs")
    sync_tree(src / "gpu-credit", dest / "gpu-credit")

    (dest / "env").mkdir(parents=True, exist_ok=True)
    (dest / "env-gpu").mkdir(parents=True, exist_ok=True)
    for name in ("pixi.toml", "pixi.lock"):
        copy_file(src / "env" / name, dest / "env" / name)
    gpu = src / "vast_run_26-681-00" / "env-gpu"
    if (gpu / "pixi.toml").is_file():
        for name in ("pixi.toml", "pixi.lock"):
            copy_file(gpu / name, dest / "env-gpu" / name)

    fig_src = src / "vast_run_26-681-00" / "figures"
    if fig_src.is_dir():
        def fig_ok(s, rel):
            if is_v1_name(s.name) or is_v1_name(rel.as_posix()):
                return False
            if rel.parts and rel.parts[0] == "src":
                return True
            if rel.name in FIGURE_NAMES:
                return True
            # v0 four-layer figures (exclude *v1*)
            return rel.name.startswith("layers4_") and rel.suffix.lower() == ".png"
        sync_tree(fig_src, dest / "figures", predicate=fig_ok)

    qa = src / "qa"
    if qa.is_dir():
        def qa_ok(s, rel):
            if is_v1_name(s.name):
                return False
            if s.suffix.lower() in {".tif", ".tiff"}:
                return False
            return s.stat().st_size <= MAX_QA_BYTES
        sync_tree(qa, dest / "qa", predicate=qa_ok)

    vast = src / "vast"
    if vast.is_dir():
        def vast_ok(s, rel):
            if is_v1_name(s.name):
                return False
            return s.suffix.lower() in {".py", ".sh", ".json"}
        sync_tree(vast, dest / "vast", predicate=vast_ok)

    vr_src = src / "vast_run_26-681-00"
    vr_dst = dest / "vast_run_26-681-00"
    if vr_src.is_dir():
        vr_dst.mkdir(parents=True, exist_ok=True)
        for name in VRUN_ROOT_FILES:
            if is_v1_name(name):
                continue
            if (vr_src / name).is_file():
                copy_file(vr_src / name, vr_dst / name)
        for sub in ("scripts", "inventory", "logs"):
            if (vr_src / sub).is_dir():
                def sub_ok(s, rel, _sub=sub):
                    return not is_v1_name(s.name)
                sync_tree(vr_src / sub, vr_dst / sub, predicate=sub_ok)
        pb = vr_src / "parity_box"
        if pb.is_dir():
            def pb_ok(s, rel):
                if is_v1_name(s.name):
                    return False
                return s.suffix.lower() in {".py", ".json"}
            sync_tree(pb, vr_dst / "parity_box", predicate=pb_ok)

        # v0 four-layer map: table, counts, and source only (no per-track tif masks)
        l4 = vr_src / "layers4"
        if l4.is_dir():
            def l4_ok(s, rel):
                if is_v1_name(s.name) or is_v1_name(rel.as_posix()):
                    return False
                if s.suffix.lower() in {".tif", ".tiff"}:
                    return False
                if rel.parts and rel.parts[0] == "src":
                    return True
                return rel.name in LAYERS4_JSON and len(rel.parts) == 1
            sync_tree(l4, vr_dst / "layers4", predicate=l4_ok)

        # HTML viewer + preview images, only if the total is under ~5 MB
        # and no file exceeds 50 MB. Never include rasters.
        viewer_src = vr_src / "viewer"
        if viewer_src.is_dir():
            candidates = []
            too_big = []
            total = 0
            for root, dirs, files in os.walk(viewer_src):
                dirs[:] = [d for d in dirs if d not in {".pixi", ".git", "phase3", "__pycache__"}]
                for name in files:
                    s = Path(root) / name
                    rel = s.relative_to(viewer_src)
                    if is_v1_name(s.name) or is_v1_name(rel.as_posix()):
                        continue
                    if s.suffix.lower() in {".tif", ".tiff"}:
                        continue
                    size = s.stat().st_size
                    if size > MAX_FILE_BYTES:
                        too_big.append((rel, size))
                        continue
                    candidates.append(rel)
                    total += size
            if too_big:
                print(
                    "warning: skipping viewer/; file(s) over 50 MB: "
                    + ", ".join(f"{r} ({n} bytes)" for r, n in too_big),
                    file=sys.stderr,
                )
            elif total > MAX_VIEWER_BYTES:
                print(
                    f"warning: skipping viewer/; {total} bytes exceeds the {MAX_VIEWER_BYTES} byte cap",
                    file=sys.stderr,
                )
            else:
                wanted = set(candidates)

                def viewer_ok(s, rel):
                    return rel in wanted

                sync_tree(viewer_src, vr_dst / "viewer", predicate=viewer_ok)
                print(f"Included viewer/: {len(wanted)} files, {total} bytes")

    # Safety: never keep Phase 3, v1 WIP, env caches, or the separate website tree
    for p in (dest / "phase3", dest / "env" / ".pixi", dest / "env-gpu" / ".pixi", dest / "wildfire-showcase"):
        if p.exists():
            shutil.rmtree(p)
    # Drop any *_v1* / *-v1* files that slipped in (not MASTER ...V01... names)
    for root, dirs, files in os.walk(dest, topdown=False):
        rootp = Path(root)
        if ".git" in rootp.parts:
            continue
        for name in files:
            if is_v1_name(name):
                (rootp / name).unlink(missing_ok=True)
        for name in dirs:
            if is_v1_name(name):
                shutil.rmtree(rootp / name, ignore_errors=True)

    print(f"Synced from {src} -> {dest}")
    print(f"Review with: git -C {dest} status")
    return 0


if __name__ == "__main__":
    sys.exit(main())
