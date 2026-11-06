#!/usr/bin/env python3
"""Local Web UI server for MCP-imageGen (Qwen Image 2.1, low-RAM mflux).

Provides REST and SSE streaming endpoints for image generation,
metadata persistence, image gallery serving, and the HTML UI.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import stat
import sys
import threading
import time
from typing import Any, AsyncIterator, Dict, List, Optional
import webbrowser

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

import image_runtime

PROJECT_DIR = Path(__file__).resolve().parent
GENERATED_DIR = PROJECT_DIR / "work" / "generated"
GALLERY_META_PATH = PROJECT_DIR / "work" / "gallery_meta.json"
UI_DIR = PROJECT_DIR / "ui"
INDEX_HTML_PATH = UI_DIR / "index.html"


def ensure_work_dirs() -> None:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    UI_DIR.mkdir(parents=True, exist_ok=True)


def _load_raw_gallery_meta() -> Dict[str, Dict[str, Any]]:
    if not GALLERY_META_PATH.is_file():
        return {}
    try:
        with open(GALLERY_META_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    except Exception as exc:
        print(f"[ui_server] Warning: error reading gallery_meta.json: {exc}", file=sys.stderr)
    return {}


def _save_raw_gallery_meta(meta: Dict[str, Dict[str, Any]]) -> None:
    GALLERY_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = GALLERY_META_PATH.with_suffix(".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, GALLERY_META_PATH)
    except Exception as exc:
        print(f"[ui_server] Warning: error saving gallery_meta.json: {exc}", file=sys.stderr)


def get_all_gallery_images() -> List[Dict[str, Any]]:
    """Scan work/generated for regular PNG files and reconcile with gallery_meta."""
    ensure_work_dirs()
    meta = _load_raw_gallery_meta()
    dirty = False

    disk_files: Dict[str, os.stat_result] = {}
    for p in GENERATED_DIR.glob("*.png"):
        try:
            st = p.lstat()
            if stat.S_ISREG(st.st_mode):
                disk_files[p.name] = st
        except OSError:
            pass

    # Remove deleted images from meta
    for fname in list(meta.keys()):
        if fname not in disk_files:
            del meta[fname]
            dirty = True

    # Index any unindexed disk images
    from PIL import Image

    for fname, st in disk_files.items():
        if fname not in meta:
            w, h = 1024, 1024
            try:
                with Image.open(GENERATED_DIR / fname) as img:
                    w, h = img.size
            except Exception:
                pass
            meta[fname] = {
                "filename": fname,
                "prompt": "Unrecorded prompt (prior generation)",
                "width": w,
                "height": h,
                "steps": image_runtime.DEFAULT_STEPS,
                "seed": None,
                "created_at": st.st_mtime,
                "created_at_iso": datetime.fromtimestamp(st.st_mtime).isoformat(),
                "size_bytes": st.st_size,
                "wall_time_seconds": None,
                "max_rss_bytes": None,
            }
            dirty = True
        else:
            # Ensure size is accurate
            if meta[fname].get("size_bytes") != st.st_size:
                meta[fname]["size_bytes"] = st.st_size
                dirty = True

    if dirty:
        _save_raw_gallery_meta(meta)

    items = list(meta.values())
    items.sort(key=lambda x: x.get("created_at", 0), reverse=True)
    return items


def record_generated_image(
    filename: str,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    seed: Optional[int],
    wall_time_seconds: Optional[float],
    max_rss_bytes: Optional[int],
) -> Dict[str, Any]:
    meta = _load_raw_gallery_meta()
    target = GENERATED_DIR / filename
    size_bytes = 0
    mtime = time.time()
    try:
        st = target.stat()
        size_bytes = st.st_size
        mtime = st.st_mtime
    except OSError:
        pass

    entry = {
        "filename": filename,
        "prompt": prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "seed": seed,
        "created_at": mtime,
        "created_at_iso": datetime.fromtimestamp(mtime).isoformat(),
        "size_bytes": size_bytes,
        "wall_time_seconds": wall_time_seconds,
        "max_rss_bytes": max_rss_bytes,
    }
    meta[filename] = entry
    _save_raw_gallery_meta(meta)
    return entry


class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="Prompt text")
    aspect_ratio: str = Field(default=image_runtime.DEFAULT_ASPECT_RATIO)
    steps: int = Field(default=image_runtime.DEFAULT_STEPS, ge=image_runtime.MIN_STEPS, le=image_runtime.MAX_STEPS)
    seed: Optional[int] = Field(default=None, ge=0, le=image_runtime.MAX_SEED)


def record_generated_result(result: Dict[str, Any], req: "GenerateRequest") -> Dict[str, Any]:
    """Record the generated image in the gallery."""
    return record_generated_image(
        filename=Path(str(result["output_path"])).name,
        prompt=req.prompt,
        width=int(result["width"]),
        height=int(result["height"]),
        steps=int(result.get("steps", req.steps)),
        seed=int(result["seed"]) if result.get("seed") is not None else None,
        wall_time_seconds=float(result.get("wall_time_seconds", 0.0)),
        max_rss_bytes=int(result.get("max_rss_bytes", 0)),
    )


def create_app() -> FastAPI:
    ensure_work_dirs()
    app = FastAPI(
        title="MCP-imageGen Studio",
        description="Local Qwen Image 2.1 (low-RAM mflux) image generation UI and API",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
    async def serve_index() -> HTMLResponse:
        if not INDEX_HTML_PATH.is_file():
            return HTMLResponse(
                "<h3>MCP-imageGen UI is starting... please refresh once index.html is written.</h3>",
                status_code=503,
            )
        content = INDEX_HTML_PATH.read_text(encoding="utf-8")
        return HTMLResponse(content)

    @app.get("/api/status")
    async def api_status() -> Dict[str, Any]:
        ready, reason = image_runtime.check_snapshot_ready()
        items = get_all_gallery_images()
        total_size = sum(item.get("size_bytes", 0) for item in items)
        return {
            "ok": True,
            "ready": ready,
            "reason": reason,
            "model_id": image_runtime.MODEL_ID,
            "aspect_ratios": {k: list(v) for k, v in image_runtime.ASPECT_RATIOS.items()},
            "default_steps": image_runtime.DEFAULT_STEPS,
            "total_images": len(items),
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "output_dir": str(GENERATED_DIR.resolve()),
        }

    @app.get("/api/images")
    async def api_get_images() -> Dict[str, Any]:
        images = get_all_gallery_images()
        return {
            "ok": True,
            "count": len(images),
            "images": images,
        }

    @app.api_route("/api/images/{filename}", methods=["GET", "HEAD"])
    async def api_serve_image(filename: str) -> FileResponse:
        if not filename.endswith(".png") or "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename parameter")
        target = (GENERATED_DIR / filename).resolve()
        if target.parent != GENERATED_DIR.resolve() or not target.is_file():
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(
            str(target),
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.delete("/api/images/{filename}")
    async def api_delete_image(filename: str) -> Dict[str, Any]:
        if not filename.endswith(".png") or "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename parameter")
        target = (GENERATED_DIR / filename).resolve()
        if target.parent == GENERATED_DIR.resolve() and target.is_file():
            target.unlink(missing_ok=True)
        meta = _load_raw_gallery_meta()
        if filename in meta:
            del meta[filename]
            _save_raw_gallery_meta(meta)
        return {"ok": True, "deleted": filename}

    @app.post("/api/generate")
    async def api_generate(req: GenerateRequest) -> JSONResponse:
        result = await image_runtime.generate_image(
            prompt=req.prompt,
            aspect_ratio=req.aspect_ratio,
            steps=req.steps,
            seed=req.seed,
        )
        if result.get("ok") is not True:
            status_code = 400
            if result.get("error_type") == "busy":
                status_code = 503
            elif result.get("error_type") == "timeout":
                status_code = 504
            return JSONResponse(result, status_code=status_code)

        meta_entry = record_generated_result(result, req)
        filename = meta_entry["filename"]

        return JSONResponse(
            {
                "ok": True,
                "status": "completed",
                "image": meta_entry,
                "image_url": f"/api/images/{filename}",
                "images": [meta_entry],
                "result": result,
            }
        )

    @app.post("/api/generate/stream")
    async def api_generate_stream(req: GenerateRequest) -> StreamingResponse:
        """Stream progress updates via SSE during generation."""
        queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

        async def progress_reporter(value: float, message: str) -> None:
            await queue.put({"type": "progress", "percent": value, "message": message})

        async def run_task() -> None:
            try:
                result = await image_runtime.generate_image(
                    prompt=req.prompt,
                    aspect_ratio=req.aspect_ratio,
                    steps=req.steps,
                    seed=req.seed,
                    progress=progress_reporter,
                )
                if result.get("ok") is not True:
                    await queue.put({"type": "error", "error": result})
                    return

                meta_entry = record_generated_result(result, req)
                filename = meta_entry["filename"]
                await queue.put({
                    "type": "completed",
                    "image": meta_entry,
                    "image_url": f"/api/images/{filename}",
                    "images": [meta_entry],
                    "result": result,
                })
            except Exception as exc:
                await queue.put({
                    "type": "error",
                    "error": {"ok": False, "error_type": "server_error", "error": str(exc)},
                })
            finally:
                await queue.put({"type": "done"})

        asyncio.create_task(run_task())

        async def event_generator() -> AsyncIterator[str]:
            while True:
                item = await queue.get()
                if item.get("type") == "done":
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP-imageGen Web UI Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind (default: 7860)")
    parser.add_argument("--open-browser", action="store_true", help="Automatically open browser")
    args = parser.parse_args()

    ensure_work_dirs()
    port = args.port
    app = create_app()

    url = f"http://{args.host}:{port}"
    print(f"\n========================================================")
    print(f"  🎨 MCP-imageGen Studio (Qwen Image 2.1, low-RAM)")
    print(f"  🌐 URL: {url}")
    print(f"  📁 Output Directory: {GENERATED_DIR.resolve()}")
    print(f"========================================================\n")

    if args.open_browser:
        def _open() -> None:
            time.sleep(0.8)
            if sys.platform == "darwin":
                try:
                    import subprocess
                    subprocess.run(["open", url], check=False)
                    return
                except Exception:
                    pass
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(app, host=args.host, port=port, log_level="info")


if __name__ == "__main__":
    main()
