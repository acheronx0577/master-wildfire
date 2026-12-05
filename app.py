#!/usr/bin/env python3
"""Local web UI for the MASTER wildfire / smoke model (wraps code/app_pipeline.py)."""

from __future__ import annotations

import os
import sys
import tempfile

import gradio as gr

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_APP_DIR, "code"))
import app_pipeline as P  # noqa: E402

ROOT = P.repo_root()
DEFAULT_MODEL = P.DEFAULT_MODEL


def _collect_upload_paths(files) -> list[str]:
    if not files:
        return []
    out: list[str] = []
    for f in files:
        path = f if isinstance(f, str) else getattr(f, "name", None)
        if path and os.path.isfile(path):
            out.append(path)
    return sorted(out)


def run_inference(
    path_text: str,
    uploads,
    model_path: str,
    device: str,
    write_geotiff: bool,
    track_choice: str,
    progress=gr.Progress(),
):
    P.configure_device(device)
    paths = _collect_upload_paths(uploads)
    if path_text.strip():
        paths = P.resolve_hdf_paths(path_text.strip())
    if not paths and path_text.strip():
        paths = P.resolve_hdf_paths(os.path.join(ROOT, path_text.strip()))
    if not paths:
        raise gr.Error("Pick at least one MASTER L1B .hdf file, a folder, or a glob (e.g. l1b/MASTERL1B_*.hdf).")

    work = tempfile.mkdtemp(prefix="master_app_")
    try:
        def tick(p: float, msg: str) -> None:
            progress(p, desc=msg)

        results = P.run_batch(paths, model_path, work, write_geotiff=write_geotiff, progress=tick)
        track_ids = [r.track_id for r in results]
        if track_choice and track_choice in track_ids:
            result = next(r for r in results if r.track_id == track_choice)
        else:
            result = results[0]

        overlay_path = os.path.join(work, f"t{result.track_id}_overlay.png")
        mask_path = os.path.join(work, f"t{result.track_id}_mask.png")
        P.render_overlay_png(result, overlay_path)
        P.render_mask_png(result, mask_path)

        downloads = [result.npz_path, overlay_path, mask_path]
        if result.classes_tif:
            downloads.append(result.classes_tif)
        if result.conf_tif:
            downloads.append(result.conf_tif)

        status = (
            f"**Device:** {P.configure_device(device)} (scikit-learn classifier; no GPU required)\n\n"
            f"**Tracks processed:** {', '.join(track_ids)}\n\n"
            f"**Showing:** track {result.track_id}\n\n"
            f"**Model:** `{os.path.abspath(model_path)}`"
        )
        track_update = gr.update(choices=track_ids, value=result.track_id)

        return (
            status,
            P.share_markdown(result.share_pct),
            overlay_path,
            mask_path,
            track_update,
            downloads,
        )
    except FileNotFoundError as e:
        raise gr.Error(str(e)) from e
    except Exception as e:
        raise gr.Error(f"Run failed: {e}") from e


def list_local_l1b():
    globs = [
        os.path.join(ROOT, "l1b", "MASTERL1B_*.hdf"),
        os.path.join(ROOT, "l1b_0828", "MASTERL1B_*.hdf"),
    ]
    found = []
    for g in globs:
        found.extend(P.resolve_hdf_paths(g))
    return sorted(set(found))[:40]


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="MASTER wildfire model", css=".legend { font-size: 0.9em; }") as demo:
        gr.Markdown(
            "# MASTER smoke / cloud / fire classifier\n"
            "Pick MASTER L1B data, run the **shipped** self-learned model (same steps as `code/run_flight.py`). "
            "**Column smoke** is the plume column connected to fire; other cold tops are detached cloud."
        )
        with gr.Row():
            with gr.Column(scale=2):
                path_text = gr.Textbox(
                    label="Path on this machine (file, folder, or glob)",
                    placeholder="l1b/MASTERL1B_2668100_01_*.hdf or l1b/",
                )
                uploads = gr.File(
                    label="Or upload L1B .hdf (one or more)",
                    file_count="multiple",
                    file_types=[".hdf", ".he5"],
                )
                model_path = gr.Textbox(label="Model pickle", value=DEFAULT_MODEL)
                device = gr.Radio(
                    label="Device",
                    choices=["Auto", "CPU", "GPU"],
                    value="Auto",
                    info="This pipeline runs on CPU (HistGradientBoosting). GPU selection uses CPU too.",
                )
                write_geotiff = gr.Checkbox(value=True, label="Write GeoTIFF outputs (EPSG:4326)")
                track_choice = gr.Dropdown(label="Preview track", choices=[], value=None)
                run_btn = gr.Button("Run", variant="primary")
            with gr.Column(scale=1):
                gr.Markdown("### Class legend", elem_classes=["legend"])
                gr.Markdown(P.legend_markdown())
        status = gr.Markdown()
        share_md = gr.Markdown(label="Class shares")
        with gr.Row():
            overlay = gr.Image(label="Overlay (true colour + classes)", type="filepath")
            mask = gr.Image(label="Class mask", type="filepath")
        downloads = gr.File(label="Download NPZ / PNG / GeoTIFF", file_count="multiple")

        local = list_local_l1b()
        if local:
            gr.Markdown(
                "Detected local L1B samples: "
                + ", ".join(f"`{os.path.relpath(p, ROOT)}`" for p in local[:5])
                + (" …" if len(local) > 5 else "")
            )

        run_btn.click(
            fn=run_inference,
            inputs=[path_text, uploads, model_path, device, write_geotiff, track_choice],
            outputs=[status, share_md, overlay, mask, track_choice, downloads],
        )
    return demo


def main() -> None:
    os.chdir(ROOT)
    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="127.0.0.1", show_error=True)


if __name__ == "__main__":
    main()