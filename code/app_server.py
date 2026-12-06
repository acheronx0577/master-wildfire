"""FastAPI server for Smoke & Fire Map (v3 UI)."""

from __future__ import annotations

import os
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

_CODE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_CODE)
_APP = os.path.join(_ROOT, "app")
_RUNS = os.path.join(_ROOT, "out", "app_runs")
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)

import app_pipeline as P  # noqa: E402

os.makedirs(_RUNS, exist_ok=True)

app = FastAPI(title="Smoke & Fire Map", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=os.path.join(_APP, "static")), name="static")

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()

_STAGE_FOR_MSG = [
    ("Loading model", 1, "Getting the map maker ready"),
    ("Reading", 2, "Reading the flight file"),
    ("Building features", 3, "Measuring every pixel"),
    ("Classifier predict", 4, "Labelling every pixel"),
    ("Saving your maps", 5, "Saving your maps"),
]


def _cleanup_old_runs(keep: int = 5) -> None:
    try:
        dirs = [
            os.path.join(_RUNS, d)
            for d in os.listdir(_RUNS)
            if os.path.isdir(os.path.join(_RUNS, d)) and not d.endswith("_upload")
        ]
        dirs.sort(key=os.path.getmtime, reverse=True)
        for d in dirs[keep:]:
            shutil.rmtree(d, ignore_errors=True)
    except OSError:
        pass


def _list_samples() -> list[str]:
    found: list[str] = []
    for pat in (
        os.path.join(_ROOT, "l1b", "MASTERL1B_*.hdf"),
        os.path.join(_ROOT, "l1b_0828", "MASTERL1B_*.hdf"),
    ):
        found.extend(P.resolve_hdf_paths(pat))
    return [os.path.relpath(p, _ROOT) for p in sorted(set(found))[:20]]


def _sand_creek_paths_for_track(track: str) -> str:
    root = os.path.join(_ROOT, "l1b")
    if track == "all":
        return os.path.join(_ROOT, P.DEFAULT_SAND_CREEK_GLOB)
    return os.path.join(root, f"MASTERL1B_2668100_{track}_*.hdf")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = Path(os.path.join(_APP, "index.html")).read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.get("/api/config")
def api_config() -> dict[str, Any]:
    model_path = P.DEFAULT_MODEL
    tracks = P.sand_creek_track_ids()
    has_data = bool(P.resolve_hdf_paths(os.path.join(_ROOT, P.DEFAULT_SAND_CREEK_GLOB)))
    return {
        "app_name": "Smoke & Fire Map",
        "model_ready": os.path.isfile(model_path),
        "model_setup_command": P.MODEL_SETUP_COMMAND,
        "default_data_glob": P.DEFAULT_SAND_CREEK_GLOB,
        "sand_creek_tracks": tracks,
        "has_sample_data": has_data,
        "samples": _list_samples(),
        "idle_layers": {
            "photo": "/static/img/map-photo.webp",
            "swir": "/static/img/map-swir.webp",
            "thermal": "/static/img/map-thermal.webp",
            "classes": "/static/img/map-classes.png",
            "mini": "/static/img/map-mini.png",
        },
        "idle_grid": {"mw": 3080, "mh": 1180, "m_px": 34.52, "fire": {"x": 0.36, "y": 0.62}},
        "thumbs": {
            "photo": "/static/img/thumb-photo.png",
            "swir": "/static/img/thumb-swir.png",
            "thermal": "/static/img/thumb-thermal.png",
            "classes": "/static/img/thumb-classes.png",
        },
    }


def _set_job(job_id: str, **fields: Any) -> None:
    with _jobs_lock:
        _jobs[job_id].update(fields)


def _progress_meta(message: str, progress: float, track_i: int, track_n: int) -> dict[str, Any]:
    stage = 1
    stage_label = "Getting the map maker ready"
    for prefix, idx, label in _STAGE_FOR_MSG:
        if message.startswith(prefix) or prefix in message:
            stage = idx
            stage_label = label
            break
    if progress >= 0.99:
        stage = 5
        stage_label = "Saving your maps"
    return {
        "stage": stage,
        "stage_total": 5,
        "stage_label": stage_label,
        "track_index": track_i,
        "track_total": track_n,
        "progress": progress,
    }


def _run_job(
    job_id: str,
    *,
    path_text: str,
    model_path: str,
    write_geotiff: bool,
    upload_dir: str | None,
    started_at: float,
) -> None:
    work = os.path.join(_RUNS, job_id)
    os.makedirs(work, exist_ok=True)
    try:
        paths: list[str] = []
        if upload_dir:
            up_paths = P.resolve_hdf_paths(os.path.join(upload_dir, "*.hdf"))
            up_paths += P.resolve_hdf_paths(os.path.join(upload_dir, "*.he5"))
            if not up_paths:
                raise P.AppUserError(
                    "bad_file",
                    "We can’t read that file.",
                )
            paths = sorted(set(up_paths))
        elif path_text.strip():
            paths.extend(P.resolve_hdf_paths(path_text.strip()))
            if not paths:
                paths.extend(P.resolve_hdf_paths(os.path.join(_ROOT, path_text.strip())))
            paths = sorted(set(paths))
        if not paths:
            raise P.AppUserError(
                "no_data",
                "No flight photo files were found. Add Sand Creek files to the l1b folder or upload your own.",
            )

        track_n = len(paths)

        def tick(p: float, msg: str, *, ti: int = 1) -> None:
            elapsed = int(time.time() - started_at)
            meta = _progress_meta(msg, p, ti, track_n)
            _set_job(job_id, message=msg, elapsed_s=elapsed, **meta)

        tick(0.02, "Loading model", ti=1)
        track_slot = {"i": 1, "n": track_n}

        def on_track(i: int, n: int) -> None:
            track_slot["i"], track_slot["n"] = i, n

        results = P.run_batch(
            paths,
            model_path,
            work,
            write_geotiff=write_geotiff,
            progress=lambda p, m: tick(p, m, ti=track_slot["i"]),
            on_track=on_track,
        )

        tracks: dict[str, Any] = {}
        for ti, result in enumerate(results, start=1):

            def layer_tick(p: float, msg: str, _ti=ti) -> None:
                tick(p, msg, ti=_ti)

            layer_pack = P.export_track_layers(result, work, job_id, progress=layer_tick)
            downloads = [
                {"label": "Photo", "fmt": "PNG", "url": layer_pack["layers"]["photo"]["png"]},
                {"label": "Infrared", "fmt": "PNG", "url": layer_pack["layers"]["swir"]["png"]},
                {"label": "Heat", "fmt": "PNG", "url": layer_pack["layers"]["thermal"]["png"]},
                {"label": "Labelled map", "fmt": "PNG", "url": layer_pack["labelled_png"]},
            ]
            if result.classes_tif:
                downloads.append(
                    {
                        "label": "Map for GIS apps",
                        "fmt": "GeoTIFF",
                        "url": f"/api/jobs/{job_id}/file/geotiff/{os.path.basename(result.classes_tif)}",
                    }
                )
            if result.conf_tif:
                downloads.append(
                    {
                        "label": "How sure, per pixel",
                        "fmt": "GeoTIFF",
                        "url": f"/api/jobs/{job_id}/file/geotiff/{os.path.basename(result.conf_tif)}",
                    }
                )
            downloads.append(
                {
                    "label": "Raw numbers",
                    "fmt": "NPZ",
                    "url": f"/api/jobs/{job_id}/file/{os.path.basename(result.npz_path)}",
                }
            )
            tracks[result.track_id] = {**layer_pack, "downloads": downloads, "share_pct": result.share_pct}

        track_ids = [r.track_id for r in results]
        _set_job(
            job_id,
            status="ready",
            progress=1.0,
            message="Saving your maps",
            track_ids=track_ids,
            active_track=track_ids[0],
            tracks=tracks,
            elapsed_s=int(time.time() - started_at),
            stage=5,
            stage_total=5,
            stage_label="Saving your maps",
            track_index=track_n,
            track_total=track_n,
        )
        _cleanup_old_runs(5)
    except P.AppUserError as e:
        _set_job(
            job_id,
            status="error",
            error_kind=e.kind,
            error_message=str(e),
            message="Failed",
        )
    except Exception:
        _set_job(
            job_id,
            status="error",
            error_kind="bad_file",
            error_message="We can’t read that file.",
            message="Failed",
        )
    finally:
        if upload_dir and os.path.isdir(upload_dir):
            shutil.rmtree(upload_dir, ignore_errors=True)


@app.post("/api/jobs")
async def create_job(
    path_text: str = Form(""),
    data_source: str = Form("sample"),
    sand_track: str = Form("01"),
    model_path: str = Form(""),
    write_geotiff: str = Form("1"),
    uploads: list[UploadFile] = File(default=[]),
) -> dict[str, str]:
    model_path = model_path.strip() or P.DEFAULT_MODEL
    try:
        P.ensure_model(model_path)
    except P.AppUserError as e:
        raise HTTPException(
            status_code=400,
            detail={"kind": e.kind, "message": str(e)},
        ) from e

    upload_dir = None
    has_upload = any(uf.filename for uf in uploads)
    if data_source == "file" or has_upload:
        if not has_upload:
            raise HTTPException(
                status_code=400,
                detail={"kind": "bad_file", "message": "Choose a NASA flight photo file (.hdf) first."},
            )
        upload_dir = os.path.join(_RUNS, f"{uuid.uuid4().hex}_upload")
        os.makedirs(upload_dir, exist_ok=True)
        for uf in uploads:
            if not uf.filename:
                continue
            dest = os.path.join(upload_dir, os.path.basename(uf.filename))
            with open(dest, "wb") as out:
                shutil.copyfileobj(uf.file, out)
        path_text = ""
    elif data_source == "sample":
        if sand_track == "all":
            path_text = os.path.join(_ROOT, P.DEFAULT_SAND_CREEK_GLOB)
        else:
            path_text = _sand_creek_paths_for_track(sand_track)
        if not P.resolve_hdf_paths(path_text):
            raise HTTPException(
                status_code=400,
                detail={
                    "kind": "no_data",
                    "message": "Sand Creek sample files are missing from the l1b folder.",
                },
            )

    job_id = uuid.uuid4().hex
    started_at = time.time()
    with _jobs_lock:
        _jobs[job_id] = {
            "status": "running",
            "progress": 0.0,
            "message": "Loading model",
            "started_at": started_at,
            "elapsed_s": 0,
            "stage": 1,
            "stage_total": 5,
            "track_index": 1,
            "track_total": 1,
        }

    threading.Thread(
        target=_run_job,
        kwargs={
            "job_id": job_id,
            "path_text": path_text,
            "model_path": model_path,
            "write_geotiff": write_geotiff not in ("0", "false", "False"),
            "upload_dir": upload_dir,
            "started_at": started_at,
        },
        daemon=True,
    ).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job")
    return job


@app.get("/api/jobs/{job_id}/file/{asset_path:path}")
def job_file(job_id: str, asset_path: str) -> FileResponse:
    base = os.path.realpath(os.path.join(_RUNS, job_id))
    target = os.path.realpath(os.path.join(base, asset_path))
    if not target.startswith(base + os.sep) and target != base:
        raise HTTPException(status_code=403, detail="Invalid path")
    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="File missing")
    return FileResponse(target)