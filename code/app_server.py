"""FastAPI server for the Oreana-styled MASTER app UI."""

from __future__ import annotations

import os
import shutil
import sys
import threading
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

app = FastAPI(title="MASTER wildfire app", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=os.path.join(_APP, "static")), name="static")

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def _list_samples() -> list[str]:
    found: list[str] = []
    for pat in (
        os.path.join(_ROOT, "l1b", "MASTERL1B_*.hdf"),
        os.path.join(_ROOT, "l1b_0828", "MASTERL1B_*.hdf"),
    ):
        found.extend(P.resolve_hdf_paths(pat))
    return [os.path.relpath(p, _ROOT) for p in sorted(set(found))[:20]]


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = Path(os.path.join(_APP, "index.html")).read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.get("/api/config")
def api_config() -> dict[str, Any]:
    model_path = P.DEFAULT_MODEL
    return {
        "default_model": model_path,
        "model_ready": os.path.isfile(model_path),
        "model_setup_command": P.MODEL_SETUP_COMMAND,
        "default_data_glob": P.DEFAULT_SAND_CREEK_GLOB,
        "sand_creek_tracks": P.sand_creek_track_ids(),
        "legend": P.legend_items(),
        "samples": _list_samples(),
        "eta_seconds": 30,
    }


def _set_job(job_id: str, **fields: Any) -> None:
    with _jobs_lock:
        _jobs[job_id].update(fields)


def _run_job(
    job_id: str,
    *,
    path_text: str,
    model_path: str,
    device: str,
    write_geotiff: bool,
    upload_dir: str | None,
) -> None:
    work = os.path.join(_RUNS, job_id)
    os.makedirs(work, exist_ok=True)
    try:
        paths: list[str] = []
        if path_text.strip():
            paths.extend(P.resolve_hdf_paths(path_text.strip()))
            if not paths:
                paths.extend(P.resolve_hdf_paths(os.path.join(_ROOT, path_text.strip())))
        if upload_dir:
            paths.extend(P.resolve_hdf_paths(os.path.join(upload_dir, "*.hdf")))
            paths.extend(P.resolve_hdf_paths(os.path.join(upload_dir, "*.he5")))
        paths = sorted(set(paths))
        if not paths:
            raise FileNotFoundError("No MASTER L1B .hdf inputs found. Set a path or upload granules.")

        cpu = P.configure_device(device)

        def tick(p: float, msg: str) -> None:
            _set_job(job_id, progress=min(1.0, p), message=msg)

        _set_job(job_id, progress=0.02, message="Preparing run")
        results = P.run_batch(
            paths,
            model_path,
            work,
            write_geotiff=write_geotiff,
            progress=tick,
        )
        tracks: dict[str, Any] = {}
        for result in results:
            overlay_dl = os.path.join(work, f"t{result.track_id}_overlay.png")
            mask_dl = os.path.join(work, f"t{result.track_id}_mask.png")
            overlay_view = os.path.join(work, f"t{result.track_id}_overlay_view.png")
            mask_view = os.path.join(work, f"t{result.track_id}_mask_view.png")
            P.render_overlay_png(result, overlay_dl)
            P.render_mask_png(result, mask_dl)
            P.render_overlay_preview_png(result, overlay_view)
            P.render_mask_preview_png(result, mask_view)
            files = [
                {"name": os.path.basename(result.npz_path), "url": f"/api/jobs/{job_id}/file/{os.path.basename(result.npz_path)}"},
                {"name": os.path.basename(overlay_dl), "url": f"/api/jobs/{job_id}/file/{os.path.basename(overlay_dl)}"},
                {"name": os.path.basename(mask_dl), "url": f"/api/jobs/{job_id}/file/{os.path.basename(mask_dl)}"},
            ]
            if result.classes_tif:
                files.append(
                    {
                        "name": os.path.basename(result.classes_tif),
                        "url": f"/api/jobs/{job_id}/file/geotiff/{os.path.basename(result.classes_tif)}",
                    }
                )
            if result.conf_tif:
                files.append(
                    {
                        "name": os.path.basename(result.conf_tif),
                        "url": f"/api/jobs/{job_id}/file/geotiff/{os.path.basename(result.conf_tif)}",
                    }
                )
            tracks[result.track_id] = {
                "share_pct": result.share_pct,
                "overlay_url": f"/api/jobs/{job_id}/file/{os.path.basename(overlay_view)}",
                "mask_url": f"/api/jobs/{job_id}/file/{os.path.basename(mask_view)}",
                "files": files,
            }

        track_ids = [r.track_id for r in results]
        _set_job(
            job_id,
            status="done",
            progress=1.0,
            message="Complete",
            device=cpu,
            model_path=os.path.abspath(model_path),
            track_ids=track_ids,
            active_track=track_ids[0],
            tracks=tracks,
            legend=P.legend_items(),
        )
    except Exception as e:
        _set_job(job_id, status="error", error=str(e), message="Failed")
    finally:
        if upload_dir and os.path.isdir(upload_dir):
            shutil.rmtree(upload_dir, ignore_errors=True)


@app.post("/api/jobs")
async def create_job(
    path_text: str = Form(""),
    model_path: str = Form(""),
    device: str = Form("Auto"),
    write_geotiff: str = Form("1"),
    uploads: list[UploadFile] = File(default=[]),
) -> dict[str, str]:
    job_id = uuid.uuid4().hex
    model_path = model_path.strip() or P.DEFAULT_MODEL
    try:
        P.ensure_model(model_path)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e), headers={"X-Error-Kind": "model_missing"}) from e

    upload_dir = None
    if uploads:
        upload_dir = os.path.join(_RUNS, f"{job_id}_upload")
        os.makedirs(upload_dir, exist_ok=True)
        for uf in uploads:
            if not uf.filename:
                continue
            dest = os.path.join(upload_dir, os.path.basename(uf.filename))
            with open(dest, "wb") as out:
                shutil.copyfileobj(uf.file, out)

    with _jobs_lock:
        _jobs[job_id] = {
            "status": "running",
            "progress": 0.0,
            "message": "Queued",
        }

    threading.Thread(
        target=_run_job,
        kwargs={
            "job_id": job_id,
            "path_text": path_text,
            "model_path": model_path,
            "device": device,
            "write_geotiff": write_geotiff not in ("0", "false", "False"),
            "upload_dir": upload_dir,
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