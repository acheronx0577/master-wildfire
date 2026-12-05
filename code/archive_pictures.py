"""No-loss picture archive (Hades, 2026-12-04: "do not lose a single one").

Append-only and content-addressed: every distinct image ever produced is stored once in pictures/files/,
named <first 12 hex of sha256>__<original name>. Nothing in pictures/ is ever deleted or overwritten.
pictures/MANIFEST.csv lists every (sha256, source) pair seen, where source is a disk path or git:<commit>:<path>,
so re-drawn figures keep all their old versions.

Sources: pictures/recovered_from_session (every image viewed in the working session, recovered from the
transcript, including versions later overwritten), the project tree (not venv / l1b / weights / sitfuse / pictures itself) and every commit of repo/.
Run after any run that draws figures:  python -I code/archive_pictures.py
"""
import csv, datetime, hashlib, os, shutil, subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ARC = os.path.join(ROOT, "pictures"); FILES = os.path.join(ARC, "files"); MAN = os.path.join(ARC, "MANIFEST.csv")
EXT = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf", ".tif", ".tiff", ".webp")
SKIP = {"venv", "l1b", "weights", "sitfuse", "pictures", ".git"}
os.makedirs(FILES, exist_ok=True)

seen = {}                                   # (sha, source) -> row
if os.path.exists(MAN):
    for r in csv.DictReader(open(MAN, encoding="utf-8")): seen[(r["sha256"], r["source"])] = r
have = {f.split("__")[0] for f in os.listdir(FILES)}
now = datetime.datetime.now().isoformat(timespec="seconds")
new_files = new_rows = 0

def store(data, name, source, when):
    global new_files, new_rows
    sha = hashlib.sha256(data).hexdigest(); key = sha[:12]
    if key not in have:
        open(os.path.join(FILES, f"{key}__{name}"), "wb").write(data); have.add(key); new_files += 1
    if (sha, source) not in seen:
        stored = next(f for f in os.listdir(FILES) if f.startswith(key + "__"))
        seen[(sha, source)] = {"sha256": sha, "archived_as": "files/" + stored, "source": source,
                               "bytes": len(data), "source_time": when, "archived_at": now}
        new_rows += 1

# 1. disk
for dp, dn, fn in os.walk(ROOT):
    rel = os.path.relpath(dp, ROOT)
    dn[:] = [d for d in dn if not (rel == "." and d in SKIP) and d != ".git"]
    if rel == ".": dn.append("pictures/recovered_from_session")   # images recovered from the session transcript
    for f in fn:
        if f.lower().endswith(EXT):
            p = os.path.join(dp, f)
            when = datetime.datetime.fromtimestamp(os.path.getmtime(p)).isoformat(timespec="seconds")
            store(open(p, "rb").read(), f, os.path.relpath(p, ROOT).replace("\\", "/"), when)

# 2. every version in git history of repo/
repo = os.path.join(ROOT, "repo")
def git(*a): return subprocess.run(["git", "-C", repo, *a], capture_output=True, check=True).stdout
for c in git("rev-list", "--all").decode().split():
    when = git("show", "-s", "--format=%cI", c).decode().strip()
    for line in git("ls-tree", "-r", c).decode().splitlines():
        meta, path = line.split("\t", 1)
        if path.lower().endswith(EXT) and meta.split()[1] == "blob":
            src = f"git:{c[:10]}:{path}"
            if any(s == src for (_, s) in seen): continue
            store(git("cat-file", "blob", meta.split()[2]), os.path.basename(path), src, when)

cols = ["sha256", "archived_as", "source", "bytes", "source_time", "archived_at"]
with open(MAN, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, cols); w.writeheader()
    for r in sorted(seen.values(), key=lambda r: (r["source"], r["source_time"])): w.writerow({k: r[k] for k in cols})
print(f"archive: {len(have)} distinct pictures, {len(seen)} source entries; new this run: {new_files} files, {new_rows} entries")
