"""Local FastAPI server for RawMatch interactive Before/After studio and batch processing."""

from __future__ import annotations

import atexit
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
import webbrowser
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from rawmatch import __version__
from rawmatch.pipeline import (
    SUPPORTED_RAW_EXTENSIONS,
    VALID_FORMATS,
    VALID_METHODS,
    MatchConfig,
    MatchResult,
    _save_image_with_exif,
    discover_raw_files,
    process_batch,
    process_file_in_memory,
)


STATIC_DIR = Path(__file__).parent / "static"
_TMP_ROOT = Path(tempfile.mkdtemp(prefix="rawmatch_ui_"))
atexit.register(lambda: shutil.rmtree(_TMP_ROOT, ignore_errors=True))

_SESSIONS: Dict[str, dict] = {}
_BATCH_JOBS: Dict[str, dict] = {}
_LOCK = threading.Lock()


class ReprocessRequest(BaseModel):
    method: str = Field(default="bgu")
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
    clarity: float = Field(default=0.90, ge=0.0, le=1.5)
    sharpness: float = Field(default=0.75, ge=0.0, le=2.0)
    output_format: str = Field(default="jpg")
    jpg_quality: int = Field(default=95, ge=1, le=100)
    auto_align: bool = True
    crop_to_preview_aspect: bool = True
    preserve_exif: bool = True


class BrowseFolderRequest(BaseModel):
    title: str = "Select Folder"
    initial_dir: str = ""


class BatchRequest(BaseModel):
    input_dir: str
    output_dir: str
    method: str = "bgu"
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
    clarity: float = Field(default=0.90, ge=0.0, le=1.5)
    sharpness: float = Field(default=0.75, ge=0.0, le=2.0)
    output_format: str = "jpg"
    jpg_quality: int = Field(default=95, ge=1, le=100)
    workers: int = Field(default=0, ge=0, le=32)
    recursive: bool = False
    auto_align: bool = True
    preserve_exif: bool = True
    overwrite: bool = True


def _encode_web_jpeg(bgr: np.ndarray, quality: int = 92) -> bytes:
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG preview")
    return buf.tobytes()


def _render_session(sid: str, raw_path: Path, orig_name: str, cfg: MatchConfig) -> dict:
    res, matched_f32, raw_aligned_f32, preview_u8, exif_bytes = process_file_in_memory(raw_path, cfg)
    if not res.success or matched_f32 is None or raw_aligned_f32 is None or preview_u8 is None:
        raise HTTPException(status_code=422, detail=res.error or "Failed to process RAW file.")

    h, w = matched_f32.shape[:2]
    prev_upscaled = cv2.resize(preview_u8, (w, h), interpolation=cv2.INTER_CUBIC)

    sess_dir = _TMP_ROOT / sid
    sess_dir.mkdir(parents=True, exist_ok=True)

    ext_map = {"jpg": ".jpg", "png": ".png", "tiff16": ".tiff"}
    out_ext = ext_map.get(cfg.output_format.lower(), ".jpg")
    out_file = sess_dir / f"{Path(orig_name).stem}{cfg.suffix}{out_ext}"
    exif_written = _save_image_with_exif(
        matched_f32,
        out_file,
        cfg.output_format,
        cfg.jpg_quality,
        exif_bytes,
    )
    res.output_path = str(out_file)
    res.exif_preserved = exif_written

    matched_web = _encode_web_jpeg(matched_f32, quality=93)
    raw_web = _encode_web_jpeg(raw_aligned_f32, quality=90)
    preview_web = _encode_web_jpeg(prev_upscaled, quality=90)

    payload = {
        "session_id": sid,
        "filename": orig_name,
        "download_name": out_file.name,
        "download_bytes": out_file.stat().st_size,
        "config": asdict(cfg),
        "result": asdict(res),
    }
    with _LOCK:
        _SESSIONS[sid] = {
            "raw_path": raw_path,
            "orig_name": orig_name,
            "out_file": out_file,
            "matched_web": matched_web,
            "raw_web": raw_web,
            "preview_web": preview_web,
            "meta": payload,
        }
    return payload


def _open_native_folder_dialog(title: str = "Select Folder", initial_dir: str = "") -> Optional[str]:
    """Open a thread-safe native OS folder picker on macOS, Windows, or Linux."""
    safe_title = title.replace('"', "'").replace("\\", "")
    init_path = Path(initial_dir).expanduser() if initial_dir else None
    if init_path and not init_path.exists():
        init_path = init_path.parent if init_path.parent.exists() else None

    if sys.platform == "darwin":
        loc_clause = ""
        if init_path and init_path.is_dir():
            safe_loc = str(init_path).replace('"', '\\"')
            loc_clause = f' default location (POSIX file "{safe_loc}")'
        script = f'POSIX path of (choose folder with prompt "{safe_title}"{loc_clause})'
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0:
            chosen = proc.stdout.strip().rstrip("/")
            return chosen or "/"
        return None

    if sys.platform == "win32":
        ps_init = f'$f.SelectedPath = "{str(init_path)}";' if init_path and init_path.is_dir() else ""
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms;"
            "$f = New-Object System.Windows.Forms.FolderBrowserDialog;"
            f'$f.Description = "{safe_title}";'
            f"{ps_init}"
            "if ($f.ShowDialog() -eq 'OK') { Write-Output $f.SelectedPath }"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
        return None

    # Linux: try zenity -> kdialog -> tkinter in isolated subprocess
    if shutil.which("zenity"):
        cmd = ["zenity", "--file-selection", "--directory", f"--title={safe_title}"]
        if init_path and init_path.is_dir():
            cmd.append(f"--filename={str(init_path)}/")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
        return None

    if shutil.which("kdialog"):
        cmd = ["kdialog", "--getexistingdirectory", str(init_path or Path.home()), "--title", safe_title]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
        return None

    py_code = (
        "import tkinter as tk, tkinter.filedialog as fd; "
        "r = tk.Tk(); r.withdraw(); "
        f"p = fd.askdirectory(title={safe_title!r}, initialdir={str(init_path or Path.home())!r}); "
        "print(p or '')"
    )
    proc = subprocess.run([sys.executable, "-c", py_code], capture_output=True, text=True, timeout=120)
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return None


def create_app() -> FastAPI:
    app = FastAPI(title="RawMatch Local Studio", version=__version__)

    @app.get("/", response_class=HTMLResponse)
    def index():
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/favicon.svg")
    def favicon():
        svg_path = STATIC_DIR / "favicon.svg"
        return Response(content=svg_path.read_bytes(), media_type="image/svg+xml")

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "version": __version__,
            "methods": list(VALID_METHODS),
            "formats": list(VALID_FORMATS),
            "extensions": sorted(SUPPORTED_RAW_EXTENSIONS),
        }

    @app.post("/api/upload")
    async def upload_raw(
        file: UploadFile = File(...),
        method: str = Form("bgu"),
        strength: float = Form(1.0),
        clarity: float = Form(0.90),
        sharpness: float = Form(0.75),
        output_format: str = Form("jpg"),
        jpg_quality: int = Form(95),
        auto_align: bool = Form(True),
        preserve_exif: bool = Form(True),
    ):
        orig_name = Path(file.filename or "photo.dng").name
        suffix = Path(orig_name).suffix.lower()
        if suffix not in SUPPORTED_RAW_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported extension '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_RAW_EXTENSIONS))}",
            )
        if method not in VALID_METHODS:
            raise HTTPException(status_code=400, detail=f"Invalid method '{method}'.")
        if output_format not in VALID_FORMATS:
            raise HTTPException(status_code=400, detail=f"Invalid format '{output_format}'.")

        sid = uuid.uuid4().hex[:12]
        sess_dir = _TMP_ROOT / sid
        sess_dir.mkdir(parents=True, exist_ok=True)
        raw_path = sess_dir / orig_name

        content = await file.read()
        raw_path.write_bytes(content)

        cfg = MatchConfig(
            method=method,
            strength=float(np.clip(strength, 0.0, 1.0)),
            clarity=float(np.clip(clarity, 0.0, 1.5)),
            sharpness=float(np.clip(sharpness, 0.0, 2.0)),
            output_format=output_format,
            jpg_quality=int(np.clip(jpg_quality, 1, 100)),
            auto_align=auto_align,
            preserve_exif=preserve_exif,
        )
        return JSONResponse(_render_session(sid, raw_path, orig_name, cfg))

    @app.post("/api/session/{sid}/reprocess")
    def reprocess_session(sid: str, req: ReprocessRequest):
        with _LOCK:
            sess = _SESSIONS.get(sid)
        if not sess:
            raise HTTPException(status_code=404, detail="Session not found.")
        if req.method not in VALID_METHODS:
            raise HTTPException(status_code=400, detail=f"Invalid method '{req.method}'.")
        if req.output_format not in VALID_FORMATS:
            raise HTTPException(status_code=400, detail=f"Invalid format '{req.output_format}'.")

        cfg = MatchConfig(
            method=req.method,
            strength=req.strength,
            clarity=req.clarity,
            sharpness=req.sharpness,
            output_format=req.output_format,
            jpg_quality=req.jpg_quality,
            auto_align=req.auto_align,
            crop_to_preview_aspect=req.crop_to_preview_aspect,
            preserve_exif=req.preserve_exif,
        )
        return JSONResponse(_render_session(sid, sess["raw_path"], sess["orig_name"], cfg))

    @app.get("/api/session/{sid}/image/{kind}")
    def get_session_image(sid: str, kind: str):
        with _LOCK:
            sess = _SESSIONS.get(sid)
        if not sess:
            raise HTTPException(status_code=404, detail="Session not found.")
        key_map = {"matched": "matched_web", "raw": "raw_web", "preview": "preview_web"}
        key = key_map.get(kind)
        if not key:
            raise HTTPException(status_code=400, detail="Invalid image kind.")
        return Response(
            content=sess[key],
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/session/{sid}/download")
    def download_session_file(sid: str):
        with _LOCK:
            sess = _SESSIONS.get(sid)
        if not sess or not sess["out_file"].exists():
            raise HTTPException(status_code=404, detail="Processed file not found.")
        return FileResponse(path=sess["out_file"], filename=sess["out_file"].name)

    @app.post("/api/browse-folder")
    def browse_folder(req: BrowseFolderRequest):
        try:
            chosen = _open_native_folder_dialog(req.title, req.initial_dir)
            return {"path": chosen, "cancelled": chosen is None}
        except subprocess.TimeoutExpired:
            raise HTTPException(status_code=408, detail="Folder picker timed out.")
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Could not open folder picker: {exc}")

    @app.post("/api/batch")
    def start_batch(req: BatchRequest):
        in_dir = Path(req.input_dir).expanduser()
        if not in_dir.exists() or not in_dir.is_dir():
            raise HTTPException(status_code=400, detail=f"Input directory does not exist: {in_dir}")
        out_dir = Path(req.output_dir).expanduser()
        files = discover_raw_files([in_dir], recursive=req.recursive)
        if not files:
            raise HTTPException(status_code=400, detail="No supported RAW files found in input directory.")

        cfg = MatchConfig(
            method=req.method,
            strength=req.strength,
            clarity=req.clarity,
            sharpness=req.sharpness,
            output_format=req.output_format,
            jpg_quality=req.jpg_quality,
            auto_align=req.auto_align,
            preserve_exif=req.preserve_exif,
            overwrite=req.overwrite,
        )
        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "status": "running",
            "done": 0,
            "total": len(files),
            "output_dir": str(out_dir.resolve()),
            "results": [],
            "error": None,
        }
        with _LOCK:
            _BATCH_JOBS[job_id] = job

        def _worker():
            try:
                def _on_progress(done: int, total: int, r: MatchResult):
                    with _LOCK:
                        job["done"] = done
                        job["results"].append(
                            {
                                "file": Path(r.input_path).name,
                                "success": r.success,
                                "method_used": r.method_used,
                                "transform": r.transform_name,
                                "preview_size": f"{r.preview_size[0]}x{r.preview_size[1]}",
                                "output_size": f"{r.output_size[0]}x{r.output_size[1]}",
                                "psnr_db": round(r.psnr_db, 2),
                                "delta_e": round(r.delta_e, 2),
                                "exif": r.exif_preserved,
                                "elapsed_s": round(r.elapsed_s, 2),
                                "warning": r.warning,
                                "error": r.error,
                            }
                        )

                process_batch(
                    files,
                    out_dir,
                    config=cfg,
                    workers=req.workers or None,
                    recursive=False,
                    progress_cb=_on_progress,
                )
                with _LOCK:
                    job["status"] = "completed"
            except Exception as exc:
                with _LOCK:
                    job["status"] = "failed"
                    job["error"] = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "total": len(files)}

    @app.get("/api/batch/{job_id}")
    def get_batch_status(job_id: str):
        with _LOCK:
            job = _BATCH_JOBS.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Batch job not found.")
            return dict(job)

    return app


def run_server(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    import uvicorn

    url = f"http://{host}:{port}"
    print(f"Starting RawMatch Local Studio at {url}  (Press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")
