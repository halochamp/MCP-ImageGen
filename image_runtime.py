"""Validated, isolated runtime for offline Qwen Image 2.1 (mflux, 4-bit) generation and editing."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import secrets
import stat
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Awaitable, Callable, Mapping, cast

from PIL import Image, ImageOps


PROJECT_DIR = Path(__file__).resolve().parent
# Pictures and their records. MCP_IMAGEGEN_WORK_DIR: another place, for a program folder that may not be written to (a signed app).
WORK_DIR = Path(os.environ.get("MCP_IMAGEGEN_WORK_DIR") or PROJECT_DIR / "work").expanduser()
GENERATED_DIR = WORK_DIR / "generated"
WORKER_PATH = PROJECT_DIR / "worker.py"
# The Python that draws (MLX + mflux), when it is not the one that runs the server.
WORKER_PYTHON = os.environ.get("MCP_IMAGEGEN_WORKER_PYTHON") or sys.executable
# Appended to every successful result so the calling agent delivers the image to the user.
SEND_FILE_HINT = (
    "REQUIRED NEXT STEP: call the send_file tool now with path={path} so the "
    "user receives this image in the chat, then mention the path in your answer."
)

# A progress message line that tells the host "this output file is finished" (see server.py).
FILE_READY_PREFIX = "file-ready: "
# Same, for the picture as it looks after the step just done: a small JPEG, replaced by the next step and gone when the
# picture is finished. It has the name of the finished picture, so a host can swap one for the other.
PREVIEW_READY_PREFIX = "preview-ready: "

# Same, when one call returned several images (count > 1): one send_file call takes them all.
SEND_FILES_HINT = (
    "REQUIRED NEXT STEP: call the send_file tool now ONCE with paths={paths} so the "
    "user receives all {n} images in the chat, then mention the paths in your answer."
)

# After a new picture: the words the user wants on it come from add_text (text_overlay.py), never from the model.
ADD_TEXT_HINT = (
    " If the user asked for words on the picture: look at it first, then call add_text with image_path={path} "
    "and send that result instead."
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
    "text_encoder/model.safetensors": (5_127_767_708, 5_127_768_128),   # written by MLX 0.32 / 0.33: other header, same weights
    "transformer/config.json": 474,
    "transformer/model.safetensors": (4_148_573_734, 4_148_574_056),
    "vae/config.json": 2_100,
    "vae/model.safetensors": 1_350_989_232,
}
# Edit resolution (output area ~ EDIT_RESOLUTION^2): measured process-tree footprint with CFG
# is 6.7 GiB at 768 (7.9 GiB at 1024, 14.7 GiB for stock mflux); 1024 would not fit beside a ~35 GB local LLM.
EDIT_RESOLUTION = 768
# Reference-picture generation (generate_image with reference_image) uses the edit stage too. Its two memory/speed knobs are
# measured, not guessed (see README "Reference mode"): the resolution (output area ~ RESOLUTION^2) and whether the reference
# tokens' K/V cache is on (faster per step, but +4.4 GiB at 768 px). Env overrides exist only for measuring. Shipped
# (measured beside a running ~35 GB local LLM): 512 px with the cache ON = 53.5 s / 7.92 GiB tree peak, vs 96.2 s /
# 6.40 GiB with it off, under the project's 10 GiB ceiling. 768 px + cache is 10.81 GiB (over it), so 768 px stays cache-off only.
REFERENCE_RESOLUTION = int(os.environ.get("MCP_IMAGEGEN_REFERENCE_RESOLUTION", 512))
REFERENCE_KV_CACHE = os.environ.get("MCP_IMAGEGEN_REFERENCE_KV_CACHE", "1") == "1"
# Plain text-to-image only: mflux's TeaCache-style step reuse skips this fraction of the denoise steps (0 = off). Shipped 0.25,
# measured 1:1 1024x1024 beside a ~35 GB local LLM: 178.2 s -> 136.9 s (-23%), RAM unchanged (6.12 vs 6.08 GiB), PSNR 33.7 dB vs the
# uncached picture (0.4 = 114.1 s, 28.7 dB). Set MCP_IMAGEGEN_STEP_CACHE_RATIO=0 for the exact uncached picture.
STEP_CACHE_RATIO = float(os.environ.get("MCP_IMAGEGEN_STEP_CACHE_RATIO", "0.25"))
INPUT_DIR = WORK_DIR / "inputs"
PREVIEW_DIR = WORK_DIR / "previews"
INPUT_RETENTION_SECONDS = 60 * 60
MAX_INPUT_BYTES = 25 * 1024 * 1024
MAX_INPUT_PIXELS = 50_000_000
MIN_INPUT_SIDE = 64
MAX_INPUT_ASPECT = 4.0
INPUT_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")

# Seconds. One image takes ~3 min at ~1 MP (25 steps, CFG on); cold weights add more.
GENERATION_TIMEOUT_SECONDS = 600.0
HIGH_TIMEOUT_SECONDS = 1200.0  # quality "high": about twice the work of a standard picture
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
# quality of a picture. "standard" = 25 steps with the step cache. "quick" (the default) = a distilled LoRA in 4 fixed steps without CFG; "high" = about 1.7 megapixels, every step
# computed (no step cache). Measurements: README "Quality modes".
QUALITIES = ("quick", "standard", "high")
DEFAULT_QUALITY = "quick"
HIGH_ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1328, 1328),
    "4:3": (1472, 1104),
    "16:9": (1664, 928),
    "9:16": (928, 1664),
}
# Continuing an earlier picture in high quality: it is enlarged to the high size, noised as far as
# this share of the steps and finished by the full model. Later = closer to the old picture but less new detail (README).
CONTINUE_START = 0.76
HIGH_EDIT_RESOLUTION = 1024  # edit and reference pictures; without the K/V cache
QUICK_REFERENCE_RESOLUTION = 768
# The nodes the LoRA was trained on; other steps, CFG or a step cache would break it. The file is the original one of
# https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning (never downloaded here), pinned by its size.
QUICK_SIGMA_NODES = (1.0, 0.75, 0.5, 0.25)
QUICK_LORA_PATH = Path(
    os.environ.get("MCP_IMAGEGEN_QUICK_LORA")
    or Path.home() / "Models" / "ImageStudio" / "Qwen-Image-2.1-Lightning" / "pytorch_lora_weights.safetensors"
)
QUICK_LORA_SIZE = 67_144_280
NEGATIVE_PROMPT = (
    "blurry, low quality, deformed hands, extra fingers, bad anatomy, "
    "distorted face, watermark, text artifacts"
)
MAX_SEED = 2_147_483_647
MIN_COUNT = 1
MAX_COUNT = 5  # images per generate_image call; they render one after another
DEFAULT_COUNT = 1
OUTPUT_RETENTION_SECONDS = 3 * 24 * 60 * 60
MAX_GENERATED_OUTPUT_BYTES = 1 * 1024 * 1024 * 1024

# Worker stage -> (progress start, progress end, Thai status text shown to the user).
STAGES: dict[str, tuple[float, float, str]] = {
    "loading": (15, 22, "กำลังโหลดโมเดล Qwen Image"),
    "encoding": (22, 28, "กำลังแปลง prompt"),
    "denoising": (28, 90, "กำลังสร้างภาพ"),
    "decoding": (90, 97, "กำลังถอดรหัสเป็นภาพ"),
    "saving": (97, 99, "กำลังบันทึกไฟล์"),
}

ProgressReporter = Callable[[float, str], Awaitable[None]]
ImageCallback = Callable[[dict[str, object]], Awaitable[None]]


def _error(error_type: str, message: str) -> dict[str, object]:
    if error_type == "model_not_ready":  # a program that brings its own way to the weights says where it is
        message += " " + os.environ.get("MCP_IMAGEGEN_MODEL_HINT", "")
        message = message.strip()
    return {
        "ok": False,
        "status": "error",
        "error_type": error_type,
        "error": message,
    }


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_quality(quality: object) -> dict[str, object] | None:
    """Stable error for an unknown quality or a quick mode whose add-on file is not here, or None."""

    if not isinstance(quality, str) or quality not in QUALITIES:
        return _error("validation_error", "quality must be one of " + ", ".join(QUALITIES) + ".")
    if quality == "quick" and not quick_ready()[0]:
        return _error(
            "model_not_ready",
            "quick mode needs its add-on file (see README \"Quality modes\"); call again with quality=\"standard\".",
        )
    return None


def quick_ready() -> tuple[bool, str]:
    """Is the pinned quick-mode add-on on this machine?"""

    try:
        if not QUICK_LORA_PATH.is_file():
            return False, "quick-mode add-on file is missing"
        if QUICK_LORA_PATH.stat().st_size != QUICK_LORA_SIZE:
            return False, "quick-mode add-on file does not match the pinned size"
    except OSError:
        return False, "quick-mode add-on file is unreadable"
    return True, "ready"


def _denoise_settings(quality: object) -> dict[str, object]:
    """What the worker needs beside the prompt: guidance and, in quick mode, the LoRA with its own schedule."""

    if quality == "quick":
        return {
            "negative_prompt": "",
            "guidance": 1.0,
            "lora": str(QUICK_LORA_PATH.resolve()),
            "sigma_nodes": list(QUICK_SIGMA_NODES),
        }
    return {"negative_prompt": NEGATIVE_PROMPT, "guidance": GUIDANCE}


def _steps_error(steps: object, quality: str) -> dict[str, object] | None:
    """quick has its own fixed steps, so `steps` is not looked at there."""

    if quality == "quick" or (_is_int(steps) and MIN_STEPS <= steps <= MAX_STEPS):  # type: ignore[operator]
        return None
    return _error(
        "validation_error",
        f"steps must be an integer from {MIN_STEPS} to {MAX_STEPS} (for a fast picture use quality=\"quick\").",
    )


_SHAPE_IN_PROMPT = re.compile(
    r"(?<![\d:])(16:9|9:16|4:3|1:1)(?![\d:])[\s,-]*(?:\w+\s+)?(?:aspect|ratio|format|composition|frame|framing|orientation|portrait|landscape|poster)"
    r"|(?:aspect ratio|ratio|format|vertical|portrait|horizontal|landscape|widescreen)[\s,:(]*(16:9|9:16|4:3|1:1)(?![\d:])",
    re.IGNORECASE,
)


def shape_in_prompt(*prompts: object) -> str:
    """The shape for a call that names none: the one its prompt asks for ("vertical 9:16 composition"), else the default.

    The model draws in the shape of the call, never in the one the prompt describes (live 2026-12-27: a square "vertical" poster)."""

    found = {first or second for prompt in prompts if isinstance(prompt, str) for first, second in _SHAPE_IN_PROMPT.findall(prompt)}
    return found.pop() if len(found) == 1 else DEFAULT_ASPECT_RATIO


def validate_request(
    prompt: object,
    aspect_ratio: object,
    steps: object,
    seed: object,
    quality: str = DEFAULT_QUALITY,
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
    width, height = (HIGH_ASPECT_RATIOS if quality == "high" else ASPECT_RATIOS)[aspect_ratio]

    steps_error = _steps_error(steps, quality)
    if steps_error is not None:
        return None, steps_error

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
            "steps": len(QUICK_SIGMA_NODES) if quality == "quick" else steps,
            "quality": quality,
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
    snapshot: Path | None = None, sizes: Mapping[str, int | tuple[int, ...]] | None = None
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
            if path.stat().st_size not in (expected_size if isinstance(expected_size, tuple) else (expected_size,)):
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


def _records_dir() -> Path:
    """Beside the pictures: prompt and seed of each one, so that it can be continued."""

    return Path(GENERATED_DIR).resolve().parent / "records"


def write_record(output_path: Path, request: Mapping[str, object], *, described: bool = True) -> None:
    """Keep what a later continuation of this picture needs. Never inside the PNG: pictures get published.

    `described` False (an edit): the prompt names a change, not the picture, so it is not kept."""

    record = {key: request[key] for key in ("seed", "steps", "quality")}
    if described:
        record["prompt"] = request["prompt"]
    store_record(output_path, record)


def store_record(output_path: Path, record: Mapping[str, object]) -> None:
    """Write the record of one picture and drop those of pictures that are gone."""

    if output_path.parent != Path(GENERATED_DIR).resolve():
        return
    try:
        records = _records_dir()
        records.mkdir(parents=True, exist_ok=True)
        (records / f"{output_path.stem}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        for path in records.glob("*.json"):
            if not (output_path.parent / f"{path.stem}.png").exists():
                _safe_unlink(path)
    except OSError as exc:
        print(f"[MCP-imageGen record] {type(exc).__name__}", file=sys.stderr)


def read_record(picture: str) -> dict[str, object]:
    """Prompt and seed of a picture this server made, {} for any other picture."""

    try:
        path = Path(picture).expanduser().resolve()
        if path.parent != GENERATED_DIR.resolve():
            return {}
        record = json.loads((_records_dir() / f"{path.stem}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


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


def split_preview(message: str) -> tuple[str, Path | None]:
    """A progress message without its preview line, and the preview file that line named."""

    text, found, path = message.partition(f"\n{PREVIEW_READY_PREFIX}")
    return text, Path(path) if found else None


def _preview_path(output: Path) -> Path | None:
    """Where the worker puts the preview of `output`; None (no previews) when the folder cannot be made."""

    try:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        for stale in PREVIEW_DIR.iterdir():  # left behind by a run that was killed
            if time.time() - stale.stat().st_mtime > HIGH_TIMEOUT_SECONDS:
                _safe_unlink(stale)
    except OSError:
        return None
    return PREVIEW_DIR.resolve() / f"{output.stem}.jpg"


async def _no_room() -> str:
    """Why nothing may be drawn now, "" = go on. MCP_IMAGEGEN_ROOM_COMMAND (a JSON list) asks the program this server belongs to:
    it knows what else is in memory. It says why on its standard output and ends with 1; any other end is no refusal."""

    command = os.environ.get("MCP_IMAGEGEN_ROOM_COMMAND")
    if not command:
        return ""
    try:
        process = await asyncio.create_subprocess_exec(
            *json.loads(command), stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
        out, _ = await asyncio.wait_for(process.communicate(), 30)
    except (OSError, ValueError, asyncio.TimeoutError):
        return ""
    return out.decode("utf-8", "replace").strip() if process.returncode == 1 else ""


async def _run_worker(
    request: Mapping[str, object],
    *,
    timeout_seconds: float,
    progress: "ProgressReporter | None" = None,
) -> dict[str, object]:
    refusal = await _no_room()
    if refusal:
        return _error("not_enough_memory", refusal)
    output_paths = [Path(str(request["output"])).resolve()]
    preview = _preview_path(output_paths[0]) if progress is not None else None
    if preview is not None:
        request = {**request, "preview": str(preview)}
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
                if preview is not None and data.get("preview") is True:
                    message += f"\n{PREVIEW_READY_PREFIX}{preview}"
                await _report(progress, value, message)
            elif "ok" in data:
                result = data
        await process.wait()  # type: ignore[attr-defined]

    try:
        process = await asyncio.create_subprocess_exec(
            WORKER_PYTHON,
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
    finally:
        if preview is not None:
            _unlink_all([preview, preview.with_suffix(".part")])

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


def validate_count(count: object) -> dict[str, object] | None:
    """Stable validation error for a bad `count`, or None when it is usable."""

    if not _is_int(count) or not MIN_COUNT <= count <= MAX_COUNT:  # type: ignore[operator]
        return _error(
            "validation_error",
            f"count must be an integer from {MIN_COUNT} to {MAX_COUNT}.",
        )
    return None


def _scaled_progress(
    progress: ProgressReporter | None, index: int, total: int
) -> ProgressReporter | None:
    """Map one image's 0-100 progress into its slice of a whole queued batch."""

    if progress is None or total == 1:
        return progress

    async def scaled(value: float, message: str) -> None:
        inner = max(0.0, min(100.0, float(value))) / 100.0
        await progress(
            (index + inner) / total * 100.0, f"ภาพที่ {index + 1}/{total}: {message}"
        )

    return scaled


async def _generate_one(
    request: dict[str, object],
    *,
    progress: ProgressReporter | None,
    timeout_seconds: float,
) -> dict[str, object]:
    """Render ONE already-validated request; success dict or error dict."""

    output_path: Path | None = None
    try:
        cleanup_generated_files()
        output_path = allocate_output_path()
        worker_request = {
            **request,
            **_denoise_settings(request["quality"]),
            "step_cache_ratio": STEP_CACHE_RATIO if request["quality"] == "standard" else 0,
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
            output_path, int(request["width"]), int(request["height"])  # type: ignore[arg-type]
        )
        if not valid:
            _unlink_all([output_path])
            return _error("worker_error", "Generated output failed validation.")

        write_record(output_path, request)
        await _report(progress, 100, "ภาพพร้อมแล้ว")
        return {
            "ok": True,
            "status": "completed",
            "output_path": str(output_path),
            "next_action": SEND_FILE_HINT.format(path=output_path) + ADD_TEXT_HINT.format(path=output_path)
            + _continue_hint(request["quality"], "this path"),
            "prompt": request["prompt"],
            "mime_type": "image/png",
            "aspect_ratio": request["aspect_ratio"],
            "width": request["width"],
            "height": request["height"],
            "steps": request["steps"],
            "quality": request["quality"],
            "seed": request["seed"],
            "model": MODEL_ID,
            "wall_time_seconds": worker_result["wall_time_seconds"],
            "max_rss_bytes": worker_result["max_rss_bytes"],
        }
    except asyncio.CancelledError:
        if output_path is not None:
            _unlink_all([output_path])
        raise
    except OSError:
        if output_path is not None:
            _unlink_all([output_path])
        return _error("worker_error", "Could not allocate or validate image output.")
    except RuntimeError:
        if output_path is not None:
            _unlink_all([output_path])
        return _error("worker_error", "Could not allocate controlled image output.")


def _continue_hint(quality: object, path: str) -> str:
    if quality != "quick":
        return ""
    return (
        " This is a quick picture. When the user likes it and wants it in good quality, call generate_image with only "
        f"continue_from = {path}: the same picture, larger and finer."
    )


def _batch_result(
    requests: list[dict[str, object]],
    images: list[dict[str, object]],
    failure: dict[str, object] | None,
) -> dict[str, object]:
    """One result for a queued batch: every finished image, plus why it stopped early."""

    count = len(requests)
    first = requests[0]
    paths = [str(image["output_path"]) for image in images]
    next_action = SEND_FILES_HINT.format(paths=json.dumps(paths), n=len(paths)) + _continue_hint(
        first["quality"], "the path of the one they chose (a list of paths for several)"
    )
    if failure is not None:
        next_action += (
            f" Only {len(images)} of {count} images were created ({failure.get('error_type')}: "
            f"{failure.get('error')}); tell the user and do not retry automatically."
        )
    result: dict[str, object] = {
        "ok": True,
        "status": "completed" if failure is None else "partial",
        "count_requested": count,
        "count_completed": len(images),
        # First image under the single-image keys so a client that reads output_path still works.
        "output_path": paths[0],
        "output_paths": paths,
        "images": [
            {
                key: image[key]
                for key in (
                    "output_path",
                    "continued_from",
                    "prompt",
                    "seed",
                    "width",
                    "height",
                    "wall_time_seconds",
                    "max_rss_bytes",
                )
                if key in image
            }
            for image in images
        ],
        "next_action": next_action,
        "mime_type": "image/png",
        # The first image's; only continued pictures can differ in size.
        "aspect_ratio": first["aspect_ratio"],
        "width": first["width"],
        "height": first["height"],
        "steps": first["steps"],
        "quality": first["quality"],
        "seed": first["seed"],
        "model": MODEL_ID,
        "wall_time_seconds": round(
            sum(float(image["wall_time_seconds"]) for image in images), 2  # type: ignore[arg-type]
        ),
        "max_rss_bytes": max(int(image["max_rss_bytes"]) for image in images),  # type: ignore[call-overload]
    }
    if failure is not None:
        result["stopped_because"] = {
            "error_type": failure.get("error_type"),
            "error": failure.get("error"),
        }
    return result


def validate_prompts(
    prompt: object, prompts: object, count: object
) -> dict[str, object] | None:
    """Stable validation error for the prompt / prompts / count combination, or None."""

    if prompts is None:
        return None
    if prompt is not None and not (isinstance(prompt, str) and not prompt.strip()):
        return _error(
            "validation_error",
            "send either prompt (one picture, or count variations) or prompts (one "
            "picture per prompt), not both.",
        )
    if not isinstance(prompts, list) or not MIN_COUNT <= len(prompts) <= MAX_COUNT:
        return _error(
            "validation_error",
            f"prompts must be a list of {MIN_COUNT} to {MAX_COUNT} prompt strings.",
        )
    if count != DEFAULT_COUNT:
        return _error(
            "validation_error",
            "count cannot be combined with prompts: the number of pictures is the number of prompts.",
        )
    return None


def _build_requests(
    prompt: object,
    prompts: object,
    count: int,
    aspect_ratio: object,
    steps: object,
    seed: object,
    quality: str = DEFAULT_QUALITY,
) -> tuple[list[dict[str, object]] | None, dict[str, object] | None]:
    """Validated per-image requests, in queue order; every image shares size and steps."""

    if prompts is not None:
        requests: list[dict[str, object]] = []
        for index, item in enumerate(cast(list[object], prompts)):
            item_seed = seed if seed is None else (int(cast(int, seed)) + index) % (MAX_SEED + 1)
            request, error = validate_request(item, aspect_ratio, steps, item_seed, quality)
            if error is not None:
                return None, {**error, "error": f"prompts[{index}]: {error['error']}"}
            assert request is not None
            requests.append(request)
        return requests, None

    request, error = validate_request(prompt, aspect_ratio, steps, seed, quality)
    if error is not None:
        return None, error
    assert request is not None
    base_seed = int(cast(int, request["seed"]))
    return [
        {**request, "seed": (base_seed + index) % (MAX_SEED + 1)} for index in range(count)
    ], None


def _timeout(timeout_seconds: float | None, quality: str) -> float:
    if timeout_seconds is not None:
        return timeout_seconds
    return HIGH_TIMEOUT_SECONDS if quality == "high" else GENERATION_TIMEOUT_SECONDS


async def generate_image(
    prompt: str | None = None,
    aspect_ratio: str = DEFAULT_ASPECT_RATIO,
    steps: int = DEFAULT_STEPS,
    seed: int | None = None,
    *,
    count: int = DEFAULT_COUNT,
    prompts: list[str] | None = None,
    reference_image: object = None,
    continue_from: object = None,
    quality: str = DEFAULT_QUALITY,
    progress: ProgressReporter | None = None,
    on_image: ImageCallback | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, object]:
    """Validate, then render a queue of images one after another (isolated runs).

    `quality`: "quick" (4 steps, the default), "standard" or "high" (larger, no step cache); it holds for every image
    of the call and for a reference picture too.

    With `continue_from` (one picture path or a list of 1-5, usually quick ones) it finishes THOSE pictures in high
    quality, one after another; see `continue_pictures`.

    With `reference_image` (ONE picture path) it renders ONE new picture of the same person/subject in the scene `prompt`
    describes (the low-RAM edit stage, ~768 px area); `count` and `prompts` are not accepted with it.

    Either `prompt` (+ `count` variations of it) or `prompts` (one picture per prompt, 1-5);
    all images share aspect_ratio and steps. Every prompt is validated before the first
    worker starts. on_image, when given, is awaited with each image's own result as soon as
    that image is finished (so a UI can show it while the rest of the queue still renders).

    One image returns the single-image result unchanged. With several, image i uses seed + i
    (wrapping) when a seed is given and its own random seed otherwise (prompts mode) or
    consecutive seeds from one random base (count mode); the first failure stops the queue
    and the finished images are returned as a partial result.
    """

    if continue_from is not None:
        if prompts is not None or count != DEFAULT_COUNT or reference_image is not None:
            return _error(
                "validation_error",
                "continue_from makes one picture per path: leave out count, prompts and reference_image.",
            )
        return await continue_pictures(
            continue_from, prompt, steps, seed, progress=progress, on_image=on_image, timeout_seconds=timeout_seconds
        )
    quality_error = validate_quality(quality)
    if quality_error is not None:
        return quality_error
    if reference_image is not None:
        if prompts is not None or count != DEFAULT_COUNT:
            return _error(
                "validation_error",
                "reference mode renders ONE image per call: leave out count and prompts (call again for another picture).",
            )
        reference_result = await generate_from_reference(
            cast(str, prompt), cast(str, reference_image), aspect_ratio, steps, seed,
            quality=quality, progress=progress, timeout_seconds=timeout_seconds,
        )
        if on_image is not None and reference_result.get("ok") is True:
            await on_image(reference_result)
        return reference_result

    await _report(progress, 5, "กำลังตรวจคำขอสร้างภาพ")
    count_error = validate_count(count)
    if count_error is not None:
        return count_error
    prompts_error = validate_prompts(prompt, prompts, count)
    if prompts_error is not None:
        return prompts_error
    requests, validation_error = _build_requests(
        prompt, prompts, count, aspect_ratio, steps, seed, quality
    )
    if validation_error is not None:
        return validation_error
    assert requests is not None
    timeout_seconds = _timeout(timeout_seconds, quality)

    snapshot_ready, _reason = check_snapshot_ready()
    if not snapshot_ready:
        return _error(
            "model_not_ready",
            "Pinned Qwen Image model files are missing or do not match the pinned sizes.",
        )

    for index, request in enumerate(requests):
        context_error = validate_prompt_context(cast(str, request["prompt"]), MODEL_DIR)
        if context_error is not None:
            if prompts is not None:
                return {**context_error, "error": f"prompts[{index}]: {context_error['error']}"}
            return context_error

    total = len(requests)
    if total == 1:
        single_result = await _generate_one(
            requests[0], progress=progress, timeout_seconds=timeout_seconds
        )
        if on_image is not None and single_result.get("ok") is True:
            await on_image(single_result)
        return single_result
    images: list[dict[str, object]] = []
    failure: dict[str, object] | None = None
    for index, request in enumerate(requests):
        result = await _generate_one(
            request,
            progress=_scaled_progress(progress, index, total),
            timeout_seconds=timeout_seconds,
        )
        if result.get("ok") is not True:
            failure = result
            break
        images.append(result)
        if on_image is not None:
            await on_image(result)
    if not images:
        return cast(dict[str, object], failure)
    return _batch_result(requests, images, failure)


# ------------------------------------------------------------------------- editing


def edit_dimensions(resolution: int, ratio: float) -> tuple[int, int]:
    """mflux's output size for a source of aspect `ratio` (multiples of 32, area ~ resolution^2)."""

    import math

    width = math.sqrt(resolution * resolution * ratio)
    return max(32, round(width / 32) * 32), max(32, round(width / ratio / 32) * 32)


def validate_edit_request(
    prompt: object, image_path: object, steps: object, seed: object, quality: str = DEFAULT_QUALITY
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
    steps_error = _steps_error(steps, quality)
    if steps_error is not None:
        return None, steps_error
    if seed is not None and (not _is_int(seed) or not 0 <= seed <= MAX_SEED):
        return None, _error(
            "validation_error", "seed must be null or an integer from 0 to 2147483647."
        )
    return (
        {
            "prompt": normalized_prompt,
            "image_path": image_path.strip(),
            "steps": len(QUICK_SIGMA_NODES) if quality == "quick" else steps,
            "quality": quality,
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


def open_picture(image_path: str) -> tuple[Image.Image | None, dict[str, object] | None]:
    """The user's picture as clean RGB pixels, or an error: upright (EXIF), alpha flattened on white, no metadata."""

    try:
        source = Path(image_path).expanduser()
        if not source.is_absolute():
            return None, _error("validation_error", "image_path must be an absolute path.")
        source = source.resolve()
        if source.suffix.lower() not in INPUT_EXTENSIONS:
            return None, _error("validation_error", "image_path must be a PNG, JPEG or WebP file.")
        if not source.is_file():
            return None, _error("validation_error", "image_path does not point to an existing file.")
        if source.stat().st_size > MAX_INPUT_BYTES:
            return None, _error("validation_error", "the picture is larger than 25 MB.")
        with Image.open(source) as probe:
            if probe.width * probe.height > MAX_INPUT_PIXELS:
                return None, _error("validation_error", "the picture has more than 50 megapixels.")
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
            return None, _error("validation_error", f"the picture is smaller than {MIN_INPUT_SIDE} px.")
        if max(width, height) / min(width, height) > MAX_INPUT_ASPECT:
            return None, _error("validation_error", "the picture's aspect ratio is more extreme than 4:1.")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None, _error("validation_error", "the picture could not be read as an image.")
    return image, None


def prepare_edit_source(
    image_path: str, directory: Path | None = None, resolution: int = EDIT_RESOLUTION,
    size_for: Callable[[float], tuple[int, int]] | None = None,
) -> tuple[Path | None, tuple[int, int] | None, dict[str, object] | None]:
    """Validate the user's picture and save a clean RGB PNG at the edit resolution.

    The worker never sees the original file: EXIF orientation is applied, alpha is
    flattened on white, metadata is dropped and the picture is resized to the size
    mflux would use. Returns (prepared path, output size of the edit, error).
    """

    target_dir = directory or INPUT_DIR
    image, error = open_picture(image_path)
    if image is None:
        return None, None, error
    ratio = image.width / image.height
    try:
        if size_for is not None:  # exactly this size: a hair is cropped, nothing is stretched
            prepared_size = size_for(ratio)
            resized = ImageOps.fit(image, prepared_size, Image.Resampling.LANCZOS)
        else:
            prepared_size = edit_dimensions(resolution, ratio)
            resized = image.resize(prepared_size, Image.Resampling.LANCZOS)
        target_dir.mkdir(parents=True, exist_ok=True)
        prepared = (target_dir / f"{uuid.uuid4().hex}.png").resolve()
        resized.save(prepared, format="PNG")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None, None, _error("validation_error", "the picture could not be read as an image.")
    if size_for is not None:
        return prepared, prepared_size, None
    # mflux derives the output size from the aspect ratio of the file it is given.
    output_size = edit_dimensions(resolution, prepared_size[0] / prepared_size[1])
    return prepared, output_size, None


def continue_size(ratio: float) -> tuple[int, int]:
    """The high-quality size for a picture of this shape."""

    for width, height in HIGH_ASPECT_RATIOS.values():
        if abs(width / height / ratio - 1) < 0.03:
            return width, height
    side = HIGH_ASPECT_RATIOS["1:1"][0]
    return edit_dimensions(side, ratio)


def _continue_request(
    picture: object, prompt: object, steps: object, seed: object
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    """One checked picture to continue. Prompt and seed are looked up when this server made it."""

    if not isinstance(picture, str) or not picture.strip() or any(sign in picture for sign in "\n\r\x00"):
        return None, _error("validation_error", "continue_from must be an absolute file path, or a list of them.")
    record = read_record(picture.strip())
    if prompt is None or (isinstance(prompt, str) and not prompt.strip()):
        prompt = record.get("prompt")
        if not prompt and record.get("design"):
            return None, _error("validation_error", "this picture was drawn by design_image and is sharp already.")
        if not prompt and record.get("text"):
            return None, _error(
                "validation_error",
                f"this picture has words written on it. Continue the one below them, {record.get('original_path')}, then add_text again.",
            )
        if not prompt:
            return None, _error(
                "validation_error",
                "the prompt of this picture is not known here: send it alone, with prompt describing the whole picture as it is.",
            )
    request, error = validate_edit_request(prompt, picture, steps, record.get("seed") if seed is None else seed, "high")
    if error is None:
        assert request is not None
        error = validate_prompt_context(cast(str, request["prompt"]), MODEL_DIR)
    if error is not None:
        return None, {**error, "error": str(error.get("error", "")).replace("image_path", "continue_from")}
    return {**cast(dict[str, object], request), "picture": picture.strip()}, None


async def _continue_one(
    request: Mapping[str, object], *, progress: ProgressReporter | None, timeout_seconds: float
) -> dict[str, object]:
    source, size, error = prepare_edit_source(cast(str, request["image_path"]), size_for=continue_size)
    if error is not None:
        return {**error, "error": str(error.get("error", "")).replace("image_path", "continue_from")}
    assert source is not None and size is not None
    try:
        cleanup_input_files()
        result = await _generate_one(
            {
                "prompt": request["prompt"],
                "steps": request["steps"],
                "seed": request["seed"],
                "quality": "high",
                "aspect_ratio": next((name for name, high in HIGH_ASPECT_RATIOS.items() if high == size), "custom"),
                "width": size[0],
                "height": size[1],
                "source": str(source),
                "start_step": round(cast(int, request["steps"]) * CONTINUE_START),
            },
            progress=progress,
            timeout_seconds=timeout_seconds,
        )
    finally:
        _safe_unlink(source)
    if result.get("ok") is not True:
        return result
    return {**result, "mode": "continue", "continued_from": request["picture"]}


async def continue_pictures(
    pictures: object,
    prompt: object = None,
    steps: object = DEFAULT_STEPS,
    seed: object = None,
    *,
    progress: ProgressReporter | None = None,
    on_image: ImageCallback | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, object]:
    """Finish existing pictures (quick ones, as a rule) in high quality: the same scenes, larger and with finer detail.

    Each picture is enlarged to the high size and the full model draws the last part of its steps on it. Several pictures
    render one after another, each in processes of its own, so the memory is that of one picture. All are checked before
    the first one starts; a failure part-way returns the finished ones."""

    await _report(progress, 5, "กำลังตรวจภาพที่จะทำต่อ")
    paths = list(dict.fromkeys(pictures)) if _is_path_list(pictures) else [pictures]
    if isinstance(pictures, list) and not (_is_path_list(pictures) and MIN_COUNT <= len(paths) <= MAX_COUNT):
        return _error("validation_error", f"continue_from takes {MIN_COUNT} to {MAX_COUNT} absolute file paths.")
    if len(paths) > 1 and (prompt is not None or seed is not None):
        return _error(
            "validation_error",
            "several pictures are continued with their own prompts and seeds: leave out prompt and seed.",
        )
    ready, _reason = check_snapshot_ready()
    if not ready:
        return _error("model_not_ready", "Pinned Qwen Image model files are missing or do not match the pinned sizes.")
    requests: list[dict[str, object]] = []
    for index, path in enumerate(paths):
        request, error = _continue_request(path, prompt, steps, seed)
        if error is not None:
            return error if len(paths) == 1 else {**error, "error": f"continue_from[{index}]: {error['error']}"}
        requests.append(cast(dict[str, object], request))

    images: list[dict[str, object]] = []
    failure: dict[str, object] | None = None
    for index, request in enumerate(requests):
        result = await _continue_one(
            request,
            progress=progress if len(requests) == 1 else _scaled_progress(progress, index, len(requests)),
            timeout_seconds=_timeout(timeout_seconds, "high"),
        )
        if result.get("ok") is not True:
            failure = result
            break
        images.append(result)
        if on_image is not None:
            await on_image(result)
    if not images:
        return cast(dict[str, object], failure)
    if len(requests) == 1:
        return images[0]
    return {**_batch_result(images + requests[len(images):], images, failure), "mode": "continue"}


def _is_path_list(value: object) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) for item in value)


async def edit_image(
    prompt: str,
    image_path: str,
    steps: int = DEFAULT_STEPS,
    seed: int | None = None,
    *,
    quality: str = DEFAULT_QUALITY,
    progress: ProgressReporter | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, object]:
    """Validate and run one isolated offline edit of an existing picture."""

    await _report(progress, 5, "กำลังตรวจคำขอแก้ไขภาพ")
    quality_error = validate_quality(quality)
    if quality_error is not None:
        return quality_error
    request, validation_error = validate_edit_request(prompt, image_path, steps, seed, quality)
    if validation_error is not None:
        return validation_error
    assert request is not None
    return await _run_edit_pipeline(
        request,
        output_size=None,
        model_label=MODEL_ID + " edit",
        resolution=HIGH_EDIT_RESOLUTION if quality == "high" else EDIT_RESOLUTION,
        progress=progress,
        timeout_seconds=_timeout(timeout_seconds, quality),
    )


def reference_resolution(quality: str) -> int:
    return {"quick": QUICK_REFERENCE_RESOLUTION, "high": HIGH_EDIT_RESOLUTION}.get(quality, REFERENCE_RESOLUTION)


def reference_output_size(aspect_ratio: str, quality: str = DEFAULT_QUALITY) -> tuple[int, int]:
    """Output size of a reference-picture generation: the edit area (~768 px squared) in the requested aspect ratio.

    Same pixel budget as an edit, so the measured edit footprint (6.7 GiB) holds: 1:1 768x768, 4:3 896x672,
    16:9 1024x576, 9:16 576x1024 (multiples of 32)."""

    width, height = ASPECT_RATIOS[aspect_ratio]
    return edit_dimensions(reference_resolution(quality), width / height)


def validate_reference_request(
    prompt: object, reference_image: object, aspect_ratio: object, steps: object, seed: object,
    quality: str = DEFAULT_QUALITY,
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    """The normalized reference request: ONE picture (a single path string), never a list: each extra picture adds tokens
    (RAM) to the denoise stage, so the tool accepts exactly one."""

    if isinstance(reference_image, (list, tuple, set, dict)):
        return None, _error(
            "validation_error",
            "reference_image must be ONE absolute file path (a string); only one reference picture is accepted.",
        )
    if isinstance(reference_image, str) and ("\n" in reference_image or "\r" in reference_image or "\x00" in reference_image):
        return None, _error("validation_error", "reference_image must be ONE absolute file path (a single line).")
    request, error = validate_edit_request(prompt, reference_image, steps, seed, quality)
    if error is not None:
        message = str(error.get("error", "")).replace("image_path", "reference_image")
        return None, {**error, "error": message}
    if not isinstance(aspect_ratio, str) or aspect_ratio not in ASPECT_RATIOS:
        return None, _error("validation_error", "aspect_ratio must be one of " + ", ".join(ASPECT_RATIOS) + ".")
    assert request is not None
    return {**request, "aspect_ratio": aspect_ratio}, None


async def generate_from_reference(
    prompt: str,
    reference_image: str,
    aspect_ratio: str = DEFAULT_ASPECT_RATIO,
    steps: int = DEFAULT_STEPS,
    seed: int | None = None,
    *,
    quality: str = DEFAULT_QUALITY,
    progress: ProgressReporter | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, object]:
    """One new picture conditioned on ONE reference picture (the same person/subject in a new scene)."""

    await _report(progress, 5, "กำลังตรวจคำขอสร้างภาพจากภาพอ้างอิง")
    request, validation_error = validate_reference_request(prompt, reference_image, aspect_ratio, steps, seed, quality)
    if validation_error is not None:
        return validation_error
    assert request is not None
    result = await _run_edit_pipeline(
        request,
        output_size=reference_output_size(cast(str, request["aspect_ratio"]), quality),
        model_label=MODEL_ID + " reference",
        resolution=reference_resolution(quality),
        kv_cache=REFERENCE_KV_CACHE and quality == "standard",  # the cache fits under the RAM ceiling at 512 px only
        progress=progress,
        timeout_seconds=_timeout(timeout_seconds, quality),
    )
    if result.get("ok") is True:
        result["mode"] = "reference"
        result["aspect_ratio"] = request["aspect_ratio"]
    return result


async def _run_edit_pipeline(
    request: dict[str, object],
    *,
    output_size: tuple[int, int] | None,
    model_label: str,
    progress: ProgressReporter | None,
    timeout_seconds: float,
    resolution: int = EDIT_RESOLUTION,
    kv_cache: bool = False,
) -> dict[str, object]:
    """The edit stage shared by edit_image and generate_from_reference.

    `output_size` None = the size mflux derives from the picture (an edit); a size = that width x height (a reference picture
    generation). Either way the denoise stage is the low-RAM edit stage."""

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

    source_path, prepared_output_size, source_error = prepare_edit_source(
        cast(str, request["image_path"]), resolution=resolution
    )
    if source_error is not None:
        return source_error
    assert source_path is not None and prepared_output_size is not None
    if output_size is None:
        output_size = prepared_output_size

    output_path: Path | None = None
    try:
        cleanup_generated_files()
        cleanup_input_files()
        output_path = allocate_output_path()
        worker_request = {
            "mode": "edit",
            "prompt": request["prompt"],
            "steps": request["steps"],
            "seed": request["seed"],
            **_denoise_settings(request["quality"]),
            "source": str(source_path),
            "output_resolution": resolution,
            "kv_cache": kv_cache,
            **({"width": output_size[0], "height": output_size[1]} if prepared_output_size != output_size else {}),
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
        described = "aspect_ratio" in request  # a reference picture; an edit's prompt only names the change
        write_record(output_path, request, described=described)

        await _report(progress, 100, "ภาพพร้อมแล้ว")
        return {
            "ok": True,
            "status": "completed",
            "output_path": str(output_path),
            "next_action": SEND_FILE_HINT.format(path=output_path)
            + (_continue_hint(request["quality"], "this path") if described else ""),
            "mime_type": "image/png",
            "width": output_size[0],
            "height": output_size[1],
            "steps": request["steps"],
            "quality": request["quality"],
            "seed": request["seed"],
            "model": model_label,
            "wall_time_seconds": worker_result["wall_time_seconds"],
            "max_rss_bytes": worker_result["max_rss_bytes"],
        }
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
