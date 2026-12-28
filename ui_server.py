#!/usr/bin/env python3
"""Local Web UI server for MCP-imageGen (Qwen Image 2.1, low-RAM mflux).

Provides REST and SSE streaming endpoints for image generation,
metadata persistence, image gallery serving, and the HTML UI.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from datetime import datetime
import io
import json
import os
from pathlib import Path
import re
import stat
import sys
import threading
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional
import webbrowser

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel, Field
import uvicorn

import image_runtime
import text_overlay

PROJECT_DIR = Path(__file__).resolve().parent
GENERATED_DIR = image_runtime.WORK_DIR / "generated"
GALLERY_META_PATH = image_runtime.WORK_DIR / "gallery_meta.json"
REFERENCE_DIR = image_runtime.WORK_DIR / "references"   # the ONE reference picture the UI uploaded (newest few kept)
REFERENCE_KEEP = 10
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
REFERENCE_ID_RE = re.compile(r"^[0-9a-f]{32}\.(png|jpg|jpeg|webp)$")
UI_DIR = PROJECT_DIR / "ui"
INDEX_HTML_PATH = UI_DIR / "index.html"


def ensure_work_dirs() -> None:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)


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


def text_entry(record: Dict[str, Any]) -> Dict[str, Any]:
    """What the page needs of a picture with words on it: the words, and the picture below them when it can be opened here."""

    if isinstance(record.get("design"), str):
        return {"prompt": f"งานออกแบบ: {record.get('title', '')}", "designed": True}
    text = record.get("text")
    if not isinstance(text, dict):
        return {}
    entry: Dict[str, Any] = {"prompt": "ข้อความ: " + str(text.get("title", "")).replace("*", ""), "text": text}
    original = Path(str(record.get("original_path", "")))
    if original.parent == GENERATED_DIR.resolve():
        entry["text_on"] = {"reference_filename": original.name}
    elif original.parent == REFERENCE_DIR.resolve() and REFERENCE_ID_RE.match(original.name):
        entry["text_on"] = {"reference_id": original.name}
    return entry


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
    for fname, st in disk_files.items():
        if fname not in meta:
            w, h = 1024, 1024
            try:
                with Image.open(GENERATED_DIR / fname) as img:
                    w, h = img.size
            except Exception:
                pass
            record = image_runtime.read_record(str(GENERATED_DIR / fname))  # made by an agent or the CLI
            meta[fname] = {
                "filename": fname,
                "prompt": record.get("prompt") or "Unrecorded prompt (prior generation)",
                **text_entry(record),
                "width": w,
                "height": h,
                "steps": record.get("steps", image_runtime.DEFAULT_STEPS),
                "quality": record.get("quality"),
                "seed": record.get("seed"),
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
    reference: Optional[str] = None,
    quality: str = image_runtime.DEFAULT_QUALITY,
    continued_from: Optional[str] = None,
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
        "quality": quality,
        "seed": seed,
        "created_at": mtime,
        "created_at_iso": datetime.fromtimestamp(mtime).isoformat(),
        "size_bytes": size_bytes,
        "wall_time_seconds": wall_time_seconds,
        "max_rss_bytes": max_rss_bytes,
    }
    if reference is not None:
        entry["reference"] = reference  # a reference-mode picture: "upload" or the gallery picture it came from
    if continued_from is not None:
        entry["continued_from"] = continued_from
    meta[filename] = entry
    _save_raw_gallery_meta(meta)
    return entry


class GenerateRequest(BaseModel):
    prompt: Optional[str] = Field(default=None, description="Prompt text (one picture, or count variations)")
    prompts: Optional[List[str]] = Field(
        default=None,
        description="One prompt per picture (1-5); instead of prompt/count",
    )
    aspect_ratio: str = Field(default=image_runtime.DEFAULT_ASPECT_RATIO)
    steps: int = Field(default=image_runtime.DEFAULT_STEPS, ge=image_runtime.MIN_STEPS, le=image_runtime.MAX_STEPS)
    quality: str = Field(default=image_runtime.DEFAULT_QUALITY, pattern="^(" + "|".join(image_runtime.QUALITIES) + ")$")
    seed: Optional[int] = Field(default=None, ge=0, le=image_runtime.MAX_SEED)
    count: int = Field(default=image_runtime.DEFAULT_COUNT, ge=image_runtime.MIN_COUNT, le=image_runtime.MAX_COUNT)
    # Reference mode (ONE picture): an uploaded file (reference_id from POST /api/reference) OR a gallery picture
    # (reference_filename). At most one of the two; with either, count must be 1 and prompts is not used.
    reference_id: Optional[str] = Field(default=None, description="id returned by POST /api/reference")
    reference_filename: Optional[str] = Field(default=None, description="a picture already in the gallery")
    # Finish 1-5 gallery pictures in high quality, one after another; size, prompt and seed are each picture's own.
    continue_filenames: Optional[List[str]] = Field(
        default=None, min_length=1, max_length=image_runtime.MAX_COUNT, description="gallery pictures to finish in high quality"
    )


class TextRequest(BaseModel):
    """Words over ONE picture: an uploaded one (reference_id) or one of the gallery (reference_filename)."""

    reference_id: Optional[str] = None
    reference_filename: Optional[str] = None
    template: str
    title: str
    subtitle: Optional[str] = None
    label: Optional[str] = None
    detail: Optional[str] = None
    points: Optional[List[str]] = None
    position: Optional[str] = None
    color: Optional[str] = None
    preview: bool = Field(default=False, description="only show it: a small picture inside the answer, nothing is stored")


class ReferenceError(Exception):
    """The reference the request names is not usable (the message is shown to the user)."""


def resolve_reference(req: "GenerateRequest | TextRequest") -> Optional[str]:
    """The absolute path of the request's ONE reference picture, or None when it has none.

    Only files this server itself stored are accepted (work/references/<id> or work/generated/<name>.png), never a
    client-supplied path."""

    if req.reference_id is None and req.reference_filename is None:
        return None
    if req.reference_id is not None and req.reference_filename is not None:
        raise ReferenceError("Only ONE reference picture is accepted: choose an uploaded file or a gallery picture, not both.")
    if isinstance(req, GenerateRequest) and (req.prompts or req.count != image_runtime.DEFAULT_COUNT):
        raise ReferenceError("Reference mode renders ONE image per call: turn off multi-prompt and set the count to 1.")
    if req.reference_id is not None:
        if not REFERENCE_ID_RE.match(req.reference_id):
            raise ReferenceError("Invalid reference id.")
        target = (REFERENCE_DIR / req.reference_id).resolve()
        if target.parent != REFERENCE_DIR.resolve() or not target.is_file():
            raise ReferenceError("The uploaded reference picture is gone: upload it again.")
        return str(target)
    return gallery_picture(req.reference_filename)


def small_picture(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as picture:
        shown = picture.convert("RGB")
    shown.thumbnail((1200, 1200))
    buffer = io.BytesIO()
    shown.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def gallery_picture(name: str) -> str:
    """The absolute path of a picture in the gallery; a client never names a path."""

    if not name.endswith(".png") or "/" in name or "\\" in name or ".." in name:
        raise ReferenceError("Invalid gallery filename.")
    target = (GENERATED_DIR / name).resolve()
    if target.parent != GENERATED_DIR.resolve() or not target.is_file():
        raise ReferenceError("The chosen gallery picture no longer exists.")
    return str(target)


def reference_label(req: "GenerateRequest") -> Optional[str]:
    if req.reference_filename is not None:
        return req.reference_filename
    return "upload" if req.reference_id is not None else None


def record_generated_result(result: Dict[str, Any], req: "GenerateRequest") -> Dict[str, Any]:
    """Record the generated image in the gallery."""
    return record_generated_image(
        filename=Path(str(result["output_path"])).name,
        prompt=str(result.get("prompt") or req.prompt or ""),
        width=int(result["width"]),
        height=int(result["height"]),
        steps=int(result.get("steps", req.steps)),
        seed=int(result["seed"]) if result.get("seed") is not None else None,
        wall_time_seconds=float(result.get("wall_time_seconds", 0.0)),
        max_rss_bytes=int(result.get("max_rss_bytes", 0)),
        reference=reference_label(req),
        quality=str(result.get("quality", req.quality)),
        continued_from=Path(str(result["continued_from"])).name if result.get("continued_from") else None,
    )


def record_missing_images(
    result: Dict[str, Any], recorded: List[Dict[str, Any]], req: "GenerateRequest"
) -> None:
    """Make sure every image of a finished result is in the gallery, in result order.

    on_image normally records each image the moment it is done; this catches any image that
    was not handed over (so a result is never reported without its pictures in the gallery).
    """
    listed = result.get("images")
    items = listed if isinstance(listed, list) and listed else [result]
    have = {entry["filename"] for entry in recorded}
    for item in items:
        merged = {**result, **item} if isinstance(item, dict) else result
        if Path(str(merged["output_path"])).name not in have:
            recorded.append(record_generated_result(merged, req))
            have.add(recorded[-1]["filename"])


def create_app() -> FastAPI:
    ensure_work_dirs()
    app = FastAPI(
        title="MCP-imageGen Studio",
        description="Local Qwen Image 2.1 (low-RAM mflux) image generation UI and API",
        version="1.0.0",
    )

    @app.middleware("http")
    async def own_page_only(request: Request, call_next):
        """No other web site may read, make or delete pictures here (until 2026-12-27 any page open in a browser could)."""
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if host.rsplit(":", 1)[0] not in LOCAL_HOSTS or (origin is not None and origin != f"http://{host}"):
            return JSONResponse({"ok": False, "error": "only the page of this program may ask"}, status_code=403)
        return await call_next(request)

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

    @app.post("/api/reference")
    async def api_upload_reference(request: Request) -> JSONResponse:
        """Store ONE reference picture (the raw request body; the extension comes from X-File-Name).

        The body is read in chunks and refused past the 25 MB input cap, so a huge upload never sits in memory; the file is then
        validated like any edit source (type, size, pixels, aspect). Only the newest few uploads are kept."""

        name = request.headers.get("x-file-name", "")
        suffix = Path(name).suffix.lower()
        if suffix not in image_runtime.INPUT_EXTENSIONS:
            return JSONResponse({"ok": False, "error": "The reference must be a PNG, JPEG or WebP picture."}, status_code=400)
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > image_runtime.MAX_INPUT_BYTES:
            return JSONResponse({"ok": False, "error": "The picture is larger than 25 MB."}, status_code=413)
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        reference_id = uuid.uuid4().hex + (".jpg" if suffix == ".jpeg" else suffix)
        target = REFERENCE_DIR / reference_id
        written = 0
        try:
            with open(target, "wb") as handle:
                async for chunk in request.stream():
                    written += len(chunk)
                    if written > image_runtime.MAX_INPUT_BYTES:
                        raise ReferenceError("The picture is larger than 25 MB.")
                    handle.write(chunk)
            if written == 0:
                raise ReferenceError("The upload is empty.")
            prepared, size, error = image_runtime.prepare_edit_source(str(target))
            if error is not None:
                raise ReferenceError(str(error.get("error", "The picture is not usable.")).replace("image_path", "the picture"))
            if prepared is not None:
                prepared.unlink(missing_ok=True)  # only a validation pass: generation prepares its own copy
        except ReferenceError as exc:
            target.unlink(missing_ok=True)
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=413 if "25 MB" in str(exc) else 400)
        except OSError:
            target.unlink(missing_ok=True)
            return JSONResponse({"ok": False, "error": "Could not store the picture."}, status_code=500)
        kept = sorted((f for f in REFERENCE_DIR.iterdir() if f.is_file()), key=lambda f: f.stat().st_mtime, reverse=True)
        for stale in kept[REFERENCE_KEEP:]:
            stale.unlink(missing_ok=True)
        return JSONResponse({"ok": True, "reference_id": reference_id, "bytes": written, "name": name[:120]})

    @app.get("/api/reference/{reference_id}")
    async def api_serve_reference(reference_id: str) -> FileResponse:
        if not REFERENCE_ID_RE.match(reference_id):
            raise HTTPException(status_code=400, detail="Invalid reference id")
        target = (REFERENCE_DIR / reference_id).resolve()
        if target.parent != REFERENCE_DIR.resolve() or not target.is_file():
            raise HTTPException(status_code=404, detail="Reference not found")
        media = {".png": "image/png", ".webp": "image/webp"}.get(target.suffix, "image/jpeg")
        return FileResponse(str(target), media_type=media, headers={"Cache-Control": "no-store"})

    @app.get("/api/text/templates")
    async def api_text_templates() -> Dict[str, Any]:
        return {
            "ok": True,
            "colors": text_overlay.COLORS,
            "max_points": text_overlay.MAX_POINTS,
            "templates": [
                {
                    "id": name,
                    "name": about.get("th", {}).get("name", name),
                    "use": about.get("th", {}).get("use", about["use"]),
                    "fields": {**about["fields"], **about.get("th", {}).get("fields", {})},
                    "good_length": text_overlay.field_limits(name),
                    "positions": about["positions"],
                    "color": about["color"],
                }
                for name, about in text_overlay.TEMPLATES.items()
            ],
        }

    text_lock = asyncio.Lock()  # one browser at a time, however fast someone types

    @app.post("/api/text")
    async def api_text(req: TextRequest) -> JSONResponse:
        """The user chose template, words, place and colour on the page; only what cannot be drawn is refused."""

        try:
            picture = resolve_reference(req)
            if picture is None:
                raise ReferenceError("Choose a picture first.")
        except ReferenceError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        fields = {name: getattr(req, name) for name in ("title", "subtitle", "label", "detail")}
        async with text_lock:
            if req.preview:
                data, laid_out, error = await text_overlay.compose(
                    picture, req.template, fields, req.points, req.position, req.color, by_user=True
                )
            else:
                error = result = await text_overlay.add_text(
                    picture, req.template, **fields, points=req.points, position=req.position, color=req.color, by_user=True
                )
                if result.get("ok") is True:
                    name = Path(str(result["output_path"])).name
                    entry = next(item for item in get_all_gallery_images() if item["filename"] == name)
                    return JSONResponse({"ok": True, "image": entry})
        if error is not None:
            if error.get("too_long"):
                error = {**error, "error": "ข้อความยาวเกินกว่าที่แบบนี้ใส่ได้ ลองย่อข้อความ หรือเลือกแบบอื่น"}
            return JSONResponse(error, status_code=400 if error.get("error_type") == "validation_error" else 500)
        return JSONResponse(
            {
                "ok": True,
                "image": await asyncio.to_thread(small_picture, data),
                **{key: laid_out[key] for key in ("position", "small", "covers_person")},
            }
        )

    @app.post("/api/generate")
    async def api_generate(req: GenerateRequest) -> JSONResponse:
        try:
            reference_path = resolve_reference(req)
            continue_paths = [gallery_picture(name) for name in req.continue_filenames] if req.continue_filenames else None
        except ReferenceError as exc:
            return JSONResponse({"ok": False, "error_type": "validation_error", "error": str(exc)}, status_code=400)
        recorded: List[Dict[str, Any]] = []

        async def on_image(image_result: Dict[str, Any]) -> None:
            recorded.append(record_generated_result(image_result, req))

        result = await image_runtime.generate_image(
            prompt=req.prompt,
            prompts=req.prompts,
            aspect_ratio=req.aspect_ratio,
            steps=req.steps,
            seed=req.seed,
            count=req.count,
            reference_image=reference_path,
            continue_from=continue_paths,
            quality=req.quality,
            on_image=on_image,
        )
        if result.get("ok") is not True:
            status_code = 400
            if result.get("error_type") == "busy":
                status_code = 503
            elif result.get("error_type") == "timeout":
                status_code = 504
            return JSONResponse(result, status_code=status_code)

        record_missing_images(result, recorded, req)
        meta_entry = recorded[0]
        filename = meta_entry["filename"]

        return JSONResponse(
            {
                "ok": True,
                "status": result.get("status", "completed"),
                "image": meta_entry,
                "image_url": f"/api/images/{filename}",
                "images": recorded,
                "result": result,
            }
        )

    @app.post("/api/generate/stream")
    async def api_generate_stream(req: GenerateRequest) -> StreamingResponse:
        """Stream progress updates via SSE during generation."""
        try:
            reference_path = resolve_reference(req)
            continue_paths = [gallery_picture(name) for name in req.continue_filenames] if req.continue_filenames else None
        except ReferenceError as exc:
            return JSONResponse({"ok": False, "error_type": "validation_error", "error": str(exc)}, status_code=400)
        queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

        async def progress_reporter(value: float, message: str) -> None:
            message, preview = image_runtime.split_preview(message)
            await queue.put({"type": "progress", "percent": value, "message": message})
            if preview is not None:
                try:
                    data = base64.b64encode(preview.read_bytes()).decode("ascii")
                except OSError:
                    return
                await queue.put({"type": "preview", "message": message, "image": f"data:image/jpeg;base64,{data}"})

        recorded: List[Dict[str, Any]] = []

        async def on_image(image_result: Dict[str, Any]) -> None:
            # Each finished image is saved and announced at once, while the queue keeps rendering.
            entry = record_generated_result(image_result, req)
            recorded.append(entry)
            await queue.put({
                "type": "image",
                "index": len(recorded),
                "count": len(req.continue_filenames or req.prompts or ()) or req.count,
                "image": entry,
                "image_url": f"/api/images/{entry['filename']}",
            })

        async def run_task() -> None:
            try:
                result = await image_runtime.generate_image(
                    prompt=req.prompt,
                    prompts=req.prompts,
                    aspect_ratio=req.aspect_ratio,
                    steps=req.steps,
                    seed=req.seed,
                    count=req.count,
                    reference_image=reference_path,
                    continue_from=continue_paths,
                    quality=req.quality,
                    progress=progress_reporter,
                    on_image=on_image,
                )
                if result.get("ok") is not True:
                    await queue.put({"type": "error", "error": result})
                    return

                record_missing_images(result, recorded, req)
                meta_entry = recorded[0]
                filename = meta_entry["filename"]
                await queue.put({
                    "type": "completed",
                    "status": result.get("status", "completed"),
                    "count_requested": len(req.continue_filenames or req.prompts or ()) or req.count,
                    "count_completed": len(recorded),
                    "image": meta_entry,
                    "image_url": f"/api/images/{filename}",
                    "images": recorded,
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
