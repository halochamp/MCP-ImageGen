"""Validated, isolated runtime for offline Qwen Image 2.1 (mflux, 4-bit) generation and editing."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import secrets
import stat
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable, Mapping, cast

from PIL import Image, ImageOps


PROJECT_DIR = Path(__file__).resolve().parent
GENERATED_DIR = PROJECT_DIR / "work" / "generated"
WORKER_PATH = PROJECT_DIR / "worker.py"
# Appended to every successful result so the calling agent delivers the image to the user.
SEND_FILE_HINT = (
    "REQUIRED NEXT STEP: call the send_file tool now with path={path} so the "
    "user receives this image in the chat, then mention the path in your answer."
)

MODEL_ID = "Qwen-Image-2.1 (mflux 4-bit)"
# Converted weights (never downloaded here; tools/convert_weights.py makes them from the
# mlx-community checkpoint). The byte sizes pin the exact files the worker was measured and judged with.
MODEL_DIR = Path(
    os.environ.get("MCP_IMAGEGEN_MODEL_DIR")
    or Path.home() / "Models" / "ImageStudio" / "Qwen-Image-2.1-MLX-4bit-mflux"
)
PINNED_FILE_SIZES = {
    "model_index.json": 447,
    "processor/tokenizer.json": 11_422_654,
    "scheduler/scheduler_config.json": 485,
    "text_encoder/config.json": 1_621,
    "text_encoder/model.safetensors": 4_257_768_960,
    "transformer/config.json": 474,
    "transformer/model.safetensors": 4_002_363_816,
    "vae/config.json": 2_100,
    "vae/model.safetensors": 1_350_989_232,
}

# Editing uses the separately converted edit checkpoint (text encoder with the vision tower,
# 5.1 GB); its VAE is byte-identical to the generation one, so decoding reuses MODEL_DIR.
EDIT_MODEL_DIR = Path(
    os.environ.get("MCP_IMAGEGEN_EDIT_MODEL_DIR")
    or Path.home() / "Models" / "ImageStudio" / "Qwen-Image-2.1-MLX-4bit-mflux-edit"
)
EDIT_PINNED_FILE_SIZES = {
    "model_index.json": 447,
    "processor/tokenizer.json": 11_422_654,
    "scheduler/scheduler_config.json": 485,
    "text_encoder/config.json": 1_621,
    "text_encoder/model.safetensors": 5_127_767_708,
    "transformer/config.json": 474,
    "transformer/model.safetensors": 4_148_573_734,
    "vae/config.json": 2_100,
    "vae/model.safetensors": 1_350_989_232,
}
# Edit resolution (output area ~ EDIT_RESOLUTION^2): measured process-tree footprint with CFG
# is 6.7 GiB at 768 (7.9 GiB at 1024, 14.7 GiB for stock mflux); 1024 would not fit beside a ~35 GB local LLM.
EDIT_RESOLUTION = 768
INPUT_DIR = PROJECT_DIR / "work" / "inputs"
INPUT_RETENTION_SECONDS = 60 * 60
MAX_INPUT_BYTES = 25 * 1024 * 1024
MAX_INPUT_PIXELS = 50_000_000
MIN_INPUT_SIDE = 64
MAX_INPUT_ASPECT = 4.0
INPUT_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")

# Seconds. One image takes ~3 min at ~1 MP (25 steps, CFG on); cold weights add more.
GENERATION_TIMEOUT_SECONDS = 600.0
HOST_LOCK_WAIT_SECONDS = 900.0
HEARTBEAT_SECONDS = 10.0
TERMINATE_GRACE_SECONDS = 2.0
KILL_GRACE_SECONDS = 2.0
MAX_PROMPT_LENGTH = 4_000
MAX_PROMPT_TOKENS = 512
# Width x height per aspect ratio: multiples of 16, <= ~1.05 MP so memory never
# exceeds the measured 1:1 case.
ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "4:3": (1152, 864),
    "16:9": (1280, 720),
    "9:16": (720, 1280),
}
DEFAULT_ASPECT_RATIO = "1:1"
DEFAULT_STEPS = 25
MIN_STEPS = 25  # fewer steps at CFG give under-converged faces/scenes (measured)
MAX_STEPS = 40
GUIDANCE = 3.0
NEGATIVE_PROMPT = (
    "blurry, low quality, deformed hands, extra fingers, bad anatomy, "
    "distorted face, watermark, text artifacts"
)
MAX_SEED = 2_147_483_647
OUTPUT_RETENTION_SECONDS = 7 * 24 * 60 * 60
MAX_GENERATED_OUTPUT_BYTES = 1 * 1024 * 1024 * 1024
HOST_LOCK_PATH = PROJECT_DIR / "work" / ".generation.lock"

# Worker stage -> (progress start, progress end, Thai status text shown to the user).
STAGES: dict[str, tuple[float, float, str]] = {
    "loading": (15, 22, "กำลังโหลดโมเดล Qwen Image"),
    "encoding": (22, 28, "กำลังแปลง prompt"),
    "denoising": (28, 90, "กำลังสร้างภาพ"),
    "decoding": (90, 97, "กำลังถอดรหัสเป็นภาพ"),
    "saving": (97, 99, "กำลังบันทึกไฟล์"),
}

ProgressReporter = Callable[[float, str], Awaitable[None]]
_GENERATION_LOCK = asyncio.Lock()


class HostLockTimeoutError(RuntimeError):
    """Raised when another server process owns the host generation slot."""


def _error(error_type: str, message: str) -> dict[str, object]:
    return {
        "ok": False,
        "status": "error",
        "error_type": error_type,
        "error": message,
    }


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_request(
    prompt: object,
    aspect_ratio: object,
    steps: object,
    seed: object,
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    """Return normalized internal request and a stable validation error."""

    if not isinstance(prompt, str):
        return None, _error("validation_error", "prompt must be a string.")
    normalized_prompt = prompt.strip()
    if not normalized_prompt:
        return None, _error("validation_error", "prompt must not be blank.")
    if len(normalized_prompt) > MAX_PROMPT_LENGTH:
        return None, _error("validation_error", "prompt exceeds 4000 characters.")

    if not isinstance(aspect_ratio, str) or aspect_ratio not in ASPECT_RATIOS:
        return None, _error(
            "validation_error",
            "aspect_ratio must be one of " + ", ".join(ASPECT_RATIOS) + ".",
        )
    width, height = ASPECT_RATIOS[aspect_ratio]

    if not _is_int(steps) or not MIN_STEPS <= steps <= MAX_STEPS:
        return None, _error(
            "validation_error",
            f"steps must be an integer from {MIN_STEPS} to {MAX_STEPS}.",
        )

    if seed is not None and (not _is_int(seed) or not 0 <= seed <= MAX_SEED):
        return None, _error(
            "validation_error", "seed must be null or an integer from 0 to 2147483647."
        )

    return (
        {
            "prompt": normalized_prompt,
            "aspect_ratio": aspect_ratio,
            "width": width,
            "height": height,
            "steps": steps,
            "seed": seed if seed is not None else secrets.randbelow(MAX_SEED + 1),
        },
        None,
    )


@lru_cache(maxsize=1)
def _load_tokenizer(model_dir: str):
    """Load only the local Qwen tokenizer file (no model id, never remote)."""

    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(model_dir) / "processor" / "tokenizer.json"))


def validate_prompt_context(prompt: str, model_dir: Path) -> dict[str, object] | None:
    """Reject prompts longer than the context the runtime is sized for."""

    try:
        token_count = len(_load_tokenizer(str(model_dir)).encode(prompt).ids)
    except Exception as exc:
        print(
            f"[MCP-imageGen prompt validation] {type(exc).__name__}",
            file=sys.stderr,
        )
        return _error(
            "worker_error", "Could not validate the local model prompt context."
        )
    if token_count > MAX_PROMPT_TOKENS:
        return _error(
            "validation_error",
            f"prompt is {token_count} tokens; the limit is {MAX_PROMPT_TOKENS}. Shorten it.",
        )
    return None


def check_snapshot_ready(
    snapshot: Path | None = None, sizes: Mapping[str, int] | None = None
) -> tuple[bool, str]:
    """Check the pinned model files without attempting any network operation."""

    snapshot_path = (snapshot or MODEL_DIR).expanduser().resolve()
    if not snapshot_path.is_dir():
        return False, "pinned model directory is missing"
    for relative_path, expected_size in (sizes or PINNED_FILE_SIZES).items():
        path = snapshot_path / relative_path
        try:
            if not path.is_file():
                return False, f"required model file is missing: {relative_path}"
            if path.stat().st_size != expected_size:
                return False, f"model file does not match the pinned size: {relative_path}"
        except OSError:
            return False, f"required model file is unreadable: {relative_path}"
    return True, "ready"


def _controlled_output_dir() -> Path:
    directory = Path(GENERATED_DIR).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _regular_png_files(directory: Path) -> list[tuple[Path, os.stat_result]]:
    files: list[tuple[Path, os.stat_result]] = []
    try:
        candidates = directory.glob("*.png")
        for path in candidates:
            info = path.lstat()
            if stat.S_ISREG(info.st_mode):
                files.append((path, info))
    except OSError as exc:
        print(f"[MCP-imageGen cleanup] {type(exc).__name__}", file=sys.stderr)
    return files


def cleanup_generated_files(
    directory: Path | None = None, *, now: float | None = None
) -> int:
    """Prune only regular stale PNGs, then enforce a bounded output footprint."""

    output_dir = (directory or _controlled_output_dir()).resolve()
    current_time = time.time() if now is None else now
    removed = 0
    files = _regular_png_files(output_dir)
    for path, info in files:
        if current_time - info.st_mtime > OUTPUT_RETENTION_SECONDS:
            _safe_unlink(path)
            removed += 1

    files = _regular_png_files(output_dir)
    total_bytes = sum(info.st_size for _, info in files)
    for path, info in sorted(files, key=lambda item: item[1].st_mtime):
        if total_bytes <= MAX_GENERATED_OUTPUT_BYTES:
            break
        _safe_unlink(path)
        total_bytes -= info.st_size
        removed += 1
    return removed


def allocate_output_path() -> Path:
    """Allocate a UUID PNG path and prove it remains inside the output root."""

    directory = _controlled_output_dir()
    candidate = (directory / f"{uuid.uuid4().hex}.png").resolve()
    try:
        candidate.relative_to(directory)
    except ValueError as exc:
        raise RuntimeError(
            "controlled output path escaped its output directory"
        ) from exc
    return candidate


def _worker_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    return environment


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _unlink_all(paths: list[Path]) -> None:
    for path in paths:
        _safe_unlink(path)


def _try_acquire_host_lock(path: Path) -> int | None:
    """Acquire a non-blocking advisory lock shared by all local server processes."""

    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return descriptor
    except BlockingIOError:
        os.close(descriptor)
        return None
    except Exception:
        os.close(descriptor)
        raise


@contextlib.asynccontextmanager
async def host_generation_lock(
    path: Path | None = None,
    *,
    timeout_seconds: float = HOST_LOCK_WAIT_SECONDS,
) -> AsyncIterator[None]:
    """Wait boundedly for a host-wide generation slot without blocking the loop."""

    lock_path = HOST_LOCK_PATH if path is None else path
    deadline = time.monotonic() + timeout_seconds
    descriptor: int | None = None
    while descriptor is None:
        descriptor = _try_acquire_host_lock(lock_path)
        if descriptor is not None:
            break
        if time.monotonic() >= deadline:
            raise HostLockTimeoutError(
                "Timed out waiting for the local generation slot."
            )
        await asyncio.sleep(0.1)
    try:
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _diagnostic_tail(stderr: bytes | str) -> str:
    if isinstance(stderr, bytes):
        text = stderr.decode("utf-8", errors="replace")
    else:
        text = stderr
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:500] if lines else ""


async def _wait_for_process(process: object, timeout: float) -> bool:
    try:
        await asyncio.wait_for(process.wait(), timeout)  # type: ignore[attr-defined]
        return True
    except (asyncio.TimeoutError, ProcessLookupError, OSError):
        return False


async def terminate_and_reap(process: object) -> None:
    """Terminate, bounded-wait, and if necessary kill only this owned worker."""

    if getattr(process, "returncode", None) is None:
        try:
            process.terminate()  # type: ignore[attr-defined]
        except (ProcessLookupError, OSError):
            pass
        if await _wait_for_process(process, TERMINATE_GRACE_SECONDS):
            return

    if getattr(process, "returncode", None) is None:
        try:
            process.kill()  # type: ignore[attr-defined]
        except (ProcessLookupError, OSError):
            pass
    await _wait_for_process(process, KILL_GRACE_SECONDS)


def _stage_report(stage: str, step: int, total: int, elapsed: float | None = None) -> tuple[float, str]:
    """Map a worker stage to (progress 0-100, status text for the user)."""

    low, high, text = STAGES.get(stage, (15, 90, "กำลังสร้างภาพ"))
    fraction = step / total if total > 0 else 0.0
    value = low + (high - low) * min(max(fraction, 0.0), 1.0)
    message = f"{text} {step}/{total}" if total > 0 else text
    if elapsed is not None:
        message += f" · ผ่านไป {int(elapsed)} วินาที"
    return value, message


async def _run_worker(
    request: Mapping[str, object],
    *,
    timeout_seconds: float,
    progress: "ProgressReporter | None" = None,
) -> dict[str, object]:
    output_paths = [Path(str(request["output"])).resolve()]
    process: object | None = None
    started = time.perf_counter()
    result: dict[str, object] | None = None
    stderr_chunks: list[bytes] = []

    async def drain_stderr() -> None:
        stderr_chunks.append(await process.stderr.read())  # type: ignore[attr-defined]

    async def pump() -> None:
        nonlocal result
        last = ("loading", 0, 0)
        while True:
            try:
                line = await asyncio.wait_for(
                    process.stdout.readline(), HEARTBEAT_SECONDS  # type: ignore[attr-defined]
                )
            except asyncio.TimeoutError:
                # Silent worker (cold model load): keep the user informed with elapsed time.
                value, message = _stage_report(*last, elapsed=time.perf_counter() - started)
                await _report(progress, value, message)
                continue
            if not line:
                break
            try:
                data = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            if data.get("event") == "progress":
                last = (str(data.get("stage", "")), int(data.get("step", 0)), int(data.get("total", 0)))
                value, message = _stage_report(*last)
                await _report(progress, value, message)
            elif "ok" in data:
                result = data
        await process.wait()  # type: ignore[attr-defined]

    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            str(WORKER_PATH),
            cwd=str(PROJECT_DIR),
            env=_worker_environment(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        request_bytes = (json.dumps(dict(request), ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        process.stdin.write(request_bytes)  # type: ignore[attr-defined]
        await process.stdin.drain()  # type: ignore[attr-defined]
        process.stdin.close()  # type: ignore[attr-defined]
        stderr_task = asyncio.create_task(drain_stderr())
        try:
            await asyncio.wait_for(pump(), timeout_seconds)
        finally:
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await stderr_task
    except asyncio.TimeoutError:
        if process is not None:
            await terminate_and_reap(process)
        _unlink_all(output_paths)
        return _error("timeout", "Image generation timed out.")
    except asyncio.CancelledError:
        if process is not None:
            await terminate_and_reap(process)
        _unlink_all(output_paths)
        raise
    except Exception as exc:
        if process is not None:
            await terminate_and_reap(process)
        _unlink_all(output_paths)
        return _error(
            "worker_error", f"Could not run image worker: {type(exc).__name__}."
        )

    elapsed = time.perf_counter() - started
    returncode = getattr(process, "returncode", None)
    if returncode != 0:
        diagnostic = _diagnostic_tail(b"".join(stderr_chunks))
        if diagnostic:
            print(f"[MCP-imageGen worker] {diagnostic}", file=sys.stderr)
        _unlink_all(output_paths)
        return _error("worker_error", f"Image worker exited with code {returncode}.")

    if not isinstance(result, dict) or result.get("ok") is not True:
        _unlink_all(output_paths)
        return _error("worker_error", "Image worker did not complete successfully.")

    return {
        "ok": True,
        "wall_time_seconds": float(result.get("wall_time_seconds", elapsed)),
        "max_rss_bytes": int(result.get("max_rss_bytes", 0)),
    }


def _verify_png(path: Path, width: int, height: int) -> tuple[bool, str]:
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False, "generated PNG is missing or empty"
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.format != "PNG":
                return False, "generated file is not PNG"
            if image.size != (width, height):
                return False, "generated PNG dimensions do not match the request"
    except (OSError, SyntaxError, ValueError):
        return False, "generated PNG failed validation"
    return True, "valid"


async def _report(
    progress: ProgressReporter | None, value: float, message: str
) -> None:
    if progress is not None:
        await progress(value, message)


async def generate_image(
    prompt: str,
    aspect_ratio: str = DEFAULT_ASPECT_RATIO,
    steps: int = DEFAULT_STEPS,
    seed: int | None = None,
    *,
    progress: ProgressReporter | None = None,
    timeout_seconds: float = GENERATION_TIMEOUT_SECONDS,
) -> dict[str, object]:
    """Validate and run one isolated offline generation of a single image."""

    await _report(progress, 5, "กำลังตรวจคำขอสร้างภาพ")
    request, validation_error = validate_request(prompt, aspect_ratio, steps, seed)
    if validation_error is not None:
        return validation_error
    assert request is not None

    snapshot_ready, _reason = check_snapshot_ready()
    if not snapshot_ready:
        return _error(
            "model_not_ready",
            "Pinned Qwen Image model files are missing or do not match the pinned sizes.",
        )

    normalized_prompt = cast(str, request["prompt"])
    context_error = validate_prompt_context(normalized_prompt, MODEL_DIR)
    if context_error is not None:
        return context_error

    output_path: Path | None = None
    async with _GENERATION_LOCK:
        try:
            await _report(progress, 10, "กำลังรอคิวสร้างภาพของเครื่อง")
            async with host_generation_lock(timeout_seconds=HOST_LOCK_WAIT_SECONDS):
                cleanup_generated_files()
                output_path = allocate_output_path()
                worker_request = {
                    **request,
                    "negative_prompt": NEGATIVE_PROMPT,
                    "guidance": GUIDANCE,
                    "output": str(output_path),
                    "snapshot": str(MODEL_DIR.resolve()),
                }
                await _report(progress, 15, "เริ่มสร้างภาพ")
                worker_result = await _run_worker(
                    worker_request,
                    timeout_seconds=timeout_seconds,
                    progress=progress,
                )
                if worker_result.get("ok") is not True:
                    return worker_result

                await _report(progress, 99, "ตรวจไฟล์ภาพ")
                valid, _reason = _verify_png(
                    output_path, int(request["width"]), int(request["height"])
                )
                if not valid:
                    _unlink_all([output_path])
                    return _error("worker_error", "Generated output failed validation.")

            await _report(progress, 100, "ภาพพร้อมแล้ว")
            return {
                "ok": True,
                "status": "completed",
                "output_path": str(output_path),
                "next_action": SEND_FILE_HINT.format(path=output_path),
                "mime_type": "image/png",
                "aspect_ratio": request["aspect_ratio"],
                "width": request["width"],
                "height": request["height"],
                "steps": request["steps"],
                "seed": request["seed"],
                "model": MODEL_ID,
                "wall_time_seconds": worker_result["wall_time_seconds"],
                "max_rss_bytes": worker_result["max_rss_bytes"],
            }
        except HostLockTimeoutError:
            return _error(
                "busy",
                "Timed out waiting for another local image generation to finish.",
            )
        except asyncio.CancelledError:
            if output_path is not None:
                _unlink_all([output_path])
            raise
        except OSError:
            if output_path is not None:
                _unlink_all([output_path])
            return _error(
                "worker_error", "Could not allocate or validate image output."
            )
        except RuntimeError:
            if output_path is not None:
                _unlink_all([output_path])
            return _error("worker_error", "Could not allocate controlled image output.")


# ------------------------------------------------------------------------- editing


def edit_dimensions(resolution: int, ratio: float) -> tuple[int, int]:
    """mflux's output size for a source of aspect `ratio` (multiples of 32, area ~ resolution^2)."""

    import math

    width = math.sqrt(resolution * resolution * ratio)
    return max(32, round(width / 32) * 32), max(32, round(width / ratio / 32) * 32)


def validate_edit_request(
    prompt: object, image_path: object, steps: object, seed: object
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    """Return the normalized edit request and a stable validation error."""

    if not isinstance(prompt, str):
        return None, _error("validation_error", "prompt must be a string.")
    normalized_prompt = prompt.strip()
    if not normalized_prompt:
        return None, _error("validation_error", "prompt must not be blank.")
    if len(normalized_prompt) > MAX_PROMPT_LENGTH:
        return None, _error("validation_error", "prompt exceeds 4000 characters.")
    if not isinstance(image_path, str) or not image_path.strip():
        return None, _error("validation_error", "image_path must be a non-empty string.")
    if not _is_int(steps) or not MIN_STEPS <= steps <= MAX_STEPS:
        return None, _error(
            "validation_error",
            f"steps must be an integer from {MIN_STEPS} to {MAX_STEPS}.",
        )
    if seed is not None and (not _is_int(seed) or not 0 <= seed <= MAX_SEED):
        return None, _error(
            "validation_error", "seed must be null or an integer from 0 to 2147483647."
        )
    return (
        {
            "prompt": normalized_prompt,
            "image_path": image_path.strip(),
            "steps": steps,
            "seed": seed if seed is not None else secrets.randbelow(MAX_SEED + 1),
        },
        None,
    )


def cleanup_input_files(directory: Path | None = None, *, now: float | None = None) -> int:
    """Remove prepared edit sources that a crashed run left behind."""

    root = (directory or INPUT_DIR)
    current_time = time.time() if now is None else now
    removed = 0
    try:
        candidates = list(root.glob("*.png")) if root.is_dir() else []
    except OSError:
        return 0
    for path in candidates:
        try:
            info = path.lstat()
            if stat.S_ISREG(info.st_mode) and current_time - info.st_mtime > INPUT_RETENTION_SECONDS:
                _safe_unlink(path)
                removed += 1
        except OSError:
            continue
    return removed


def prepare_edit_source(
    image_path: str, directory: Path | None = None
) -> tuple[Path | None, tuple[int, int] | None, dict[str, object] | None]:
    """Validate the user's picture and save a clean RGB PNG at the edit resolution.

    The worker never sees the original file: EXIF orientation is applied, alpha is
    flattened on white, metadata is dropped and the picture is resized to the size
    mflux would use. Returns (prepared path, output size of the edit, error).
    """

    target_dir = directory or INPUT_DIR
    try:
        source = Path(image_path).expanduser()
        if not source.is_absolute():
            return None, None, _error("validation_error", "image_path must be an absolute path.")
        source = source.resolve()
        if source.suffix.lower() not in INPUT_EXTENSIONS:
            return None, None, _error(
                "validation_error", "image_path must be a PNG, JPEG or WebP file."
            )
        if not source.is_file():
            return None, None, _error("validation_error", "image_path does not point to an existing file.")
        if source.stat().st_size > MAX_INPUT_BYTES:
            return None, None, _error("validation_error", "the picture is larger than 25 MB.")
        with Image.open(source) as probe:
            if probe.width * probe.height > MAX_INPUT_PIXELS:
                return None, None, _error("validation_error", "the picture has more than 50 megapixels.")
            probe.verify()
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened)
            if image.mode in ("RGBA", "LA", "P"):
                rgba = image.convert("RGBA")
                flat = Image.new("RGB", rgba.size, (255, 255, 255))
                flat.paste(rgba, mask=rgba.getchannel("A"))
                image = flat
            else:
                image = image.convert("RGB")
            width, height = image.size
            if min(width, height) < MIN_INPUT_SIDE:
                return None, None, _error("validation_error", f"the picture is smaller than {MIN_INPUT_SIDE} px.")
            ratio = width / height
            if ratio > MAX_INPUT_ASPECT or ratio < 1 / MAX_INPUT_ASPECT:
                return None, None, _error(
                    "validation_error", "the picture's aspect ratio is more extreme than 4:1."
                )
            prepared_size = edit_dimensions(EDIT_RESOLUTION, ratio)
            resized = image.resize(prepared_size, Image.Resampling.LANCZOS)
        target_dir.mkdir(parents=True, exist_ok=True)
        prepared = (target_dir / f"{uuid.uuid4().hex}.png").resolve()
        resized.save(prepared, format="PNG")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None, None, _error("validation_error", "the picture could not be read as an image.")
    # mflux derives the output size from the aspect ratio of the file it is given.
    output_size = edit_dimensions(EDIT_RESOLUTION, prepared_size[0] / prepared_size[1])
    return prepared, output_size, None


async def edit_image(
    prompt: str,
    image_path: str,
    steps: int = DEFAULT_STEPS,
    seed: int | None = None,
    *,
    progress: ProgressReporter | None = None,
    timeout_seconds: float = GENERATION_TIMEOUT_SECONDS,
) -> dict[str, object]:
    """Validate and run one isolated offline edit of an existing picture."""

    await _report(progress, 5, "กำลังตรวจคำขอแก้ไขภาพ")
    request, validation_error = validate_edit_request(prompt, image_path, steps, seed)
    if validation_error is not None:
        return validation_error
    assert request is not None

    for directory, sizes in ((EDIT_MODEL_DIR, EDIT_PINNED_FILE_SIZES), (MODEL_DIR, PINNED_FILE_SIZES)):
        ready, _reason = check_snapshot_ready(directory, sizes)
        if not ready:
            return _error(
                "model_not_ready",
                "Pinned Qwen Image edit model files are missing or do not match the pinned sizes.",
            )
    context_error = validate_prompt_context(cast(str, request["prompt"]), MODEL_DIR)
    if context_error is not None:
        return context_error

    source_path, output_size, source_error = prepare_edit_source(cast(str, request["image_path"]))
    if source_error is not None:
        return source_error
    assert source_path is not None and output_size is not None

    output_path: Path | None = None
    async with _GENERATION_LOCK:
        try:
            await _report(progress, 10, "กำลังรอคิวสร้างภาพของเครื่อง")
            async with host_generation_lock(timeout_seconds=HOST_LOCK_WAIT_SECONDS):
                cleanup_generated_files()
                cleanup_input_files()
                output_path = allocate_output_path()
                worker_request = {
                    "mode": "edit",
                    "prompt": request["prompt"],
                    "steps": request["steps"],
                    "seed": request["seed"],
                    "negative_prompt": NEGATIVE_PROMPT,
                    "guidance": GUIDANCE,
                    "source": str(source_path),
                    "output_resolution": EDIT_RESOLUTION,
                    "output": str(output_path),
                    "snapshot": str(EDIT_MODEL_DIR.resolve()),
                    "decode_snapshot": str(MODEL_DIR.resolve()),
                }
                await _report(progress, 15, "เริ่มแก้ไขภาพ")
                worker_result = await _run_worker(
                    worker_request,
                    timeout_seconds=timeout_seconds,
                    progress=progress,
                )
                if worker_result.get("ok") is not True:
                    return worker_result

                await _report(progress, 99, "ตรวจไฟล์ภาพ")
                valid, _reason = _verify_png(output_path, output_size[0], output_size[1])
                if not valid:
                    _unlink_all([output_path])
                    return _error("worker_error", "Edited output failed validation.")

            await _report(progress, 100, "ภาพพร้อมแล้ว")
            return {
                "ok": True,
                "status": "completed",
                "output_path": str(output_path),
                "next_action": SEND_FILE_HINT.format(path=output_path),
                "mime_type": "image/png",
                "width": output_size[0],
                "height": output_size[1],
                "steps": request["steps"],
                "seed": request["seed"],
                "model": MODEL_ID + " edit",
                "wall_time_seconds": worker_result["wall_time_seconds"],
                "max_rss_bytes": worker_result["max_rss_bytes"],
            }
        except HostLockTimeoutError:
            return _error(
                "busy",
                "Timed out waiting for another local image generation to finish.",
            )
        except asyncio.CancelledError:
            if output_path is not None:
                _unlink_all([output_path])
            raise
        except (OSError, RuntimeError):
            if output_path is not None:
                _unlink_all([output_path])
            return _error("worker_error", "Could not allocate or validate edited image output.")
        finally:
            _safe_unlink(source_path)
