#!/usr/bin/env python3
"""Copy a new checkpoint from the MASTER working tree into this git repo.

Never writes back to the source tree. Does not commit or push.
Usage: ./sync.sh [/path/to/master-fire]
       python3 sync.py [/path/to/master-fire] [/path/to/repo]
"""
import os
import sys
import shutil
from pathlib import Path

MAX_QA_BYTES = 2 * 1024 * 1024
FIGURE_NAMES = {
    "overview.png",
    "closeup_track09.png",
    "closeup_track10.png",
    "closeup_track11.png",
    "smoke_problem.png",
    "parity.png",
    "figure_stats.json",
}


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
            if rel.parts and rel.parts[0] == "src":
                return True
            return rel.name in FIGURE_NAMES
        sync_tree(fig_src, dest / "figures", predicate=fig_ok)

    qa = src / "qa"
    if qa.is_dir():
        def qa_ok(s, rel):
            if s.suffix.lower() in {".tif", ".tiff"}:
                return False
            return s.stat().st_size <= MAX_QA_BYTES
        sync_tree(qa, dest / "qa", predicate=qa_ok)

    vast = src / "vast"
    if vast.is_dir():
        def vast_ok(s, rel):
            return s.suffix.lower() in {".py", ".sh", ".json"}
        sync_tree(vast, dest / "vast", predicate=vast_ok)

    vr_src = src / "vast_run_26-681-00"
    vr_dst = dest / "vast_run_26-681-00"
    if vr_src.is_dir():
        vr_dst.mkdir(parents=True, exist_ok=True)
        for name in ("SHA256SUMS_copyback.txt", "mapped_class_pixel_counts.json"):
            if (vr_src / name).is_file():
                copy_file(vr_src / name, vr_dst / name)
        for sub in ("scripts", "inventory", "logs"):
            if (vr_src / sub).is_dir():
                sync_tree(vr_src / sub, vr_dst / sub)
        pb = vr_src / "parity_box"
        if pb.is_dir():
            def pb_ok(s, rel):
                return s.suffix.lower() in {".py", ".json"}
            sync_tree(pb, vr_dst / "parity_box", predicate=pb_ok)

    for p in (dest / "phase3", dest / "env" / ".pixi", dest / "env-gpu" / ".pixi"):
        if p.exists():
            shutil.rmtree(p)

    print(f"Synced from {src} -> {dest}")
    print(f"Review with: git -C {dest} status")
    return 0


if __name__ == "__main__":
    sys.exit(main())
