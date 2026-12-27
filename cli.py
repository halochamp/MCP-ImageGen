#!/usr/bin/env python3
"""CLI entry point for MCP-ImageGen (local Qwen Image 2.1 generation and editing)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Sequence, cast

import image_runtime
import free_design
import text_overlay


def _resolve_input_path(raw: str | None) -> str | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped or "\n" in stripped or "\r" in stripped or "\x00" in stripped:
        return raw
    return os.path.abspath(os.path.expanduser(stripped))


def _copy_outputs(result: dict[str, object], output_arg: str) -> list[str]:
    """Copy generated PNG(s) to the user-requested destination path or directory."""

    target = Path(output_arg).expanduser().resolve()
    raw_paths = result.get("output_paths")
    if isinstance(raw_paths, list) and len(raw_paths) > 1:
        if target.exists() and not target.is_dir():
            raise ValueError("--output must be a directory when generating multiple images.")
        target.mkdir(parents=True, exist_ok=True)
        copied: list[str] = []
        for index, src in enumerate(raw_paths, start=1):
            src_path = Path(str(src))
            dest = target / f"{index:02d}_{src_path.name}"
            shutil.copy2(src_path, dest)
            copied.append(str(dest))
        return copied

    src_path = Path(str(result["output_path"]))
    if target.exists() and target.is_dir():
        dest = target / src_path.name
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        dest = target
    shutil.copy2(src_path, dest)
    return [str(dest)]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="imagegen",
        description="Local Qwen Image 2.1 CLI (generate, edit, reference mode, text over a picture, status).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- generate ----
    gen = sub.add_parser(
        "generate",
        aliases=["gen"],
        help="Generate one or more PNG images from prompt(s), optionally conditioned on a reference image.",
    )
    gen.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="English visual prompt (omit when using --prompts).",
    )
    gen.add_argument(
        "-p",
        "--prompt",
        dest="prompt_opt",
        default=None,
        help="Prompt string (alternative to positional prompt).",
    )
    gen.add_argument(
        "--prompts",
        action="append",
        default=None,
        help="Pass multiple times (1-5) to generate one image per prompt.",
    )
    gen.add_argument(
        "-a",
        "--aspect-ratio",
        default=image_runtime.DEFAULT_ASPECT_RATIO,
        choices=tuple(image_runtime.ASPECT_RATIOS.keys()),
        help=f"Aspect ratio (default: {image_runtime.DEFAULT_ASPECT_RATIO}).",
    )
    gen.add_argument(
        "-s",
        "--steps",
        type=int,
        default=image_runtime.DEFAULT_STEPS,
        help=f"Inference steps ({image_runtime.MIN_STEPS}-{image_runtime.MAX_STEPS}, default: {image_runtime.DEFAULT_STEPS}).",
    )
    gen.add_argument(
        "-Q",
        "--quality",
        default=image_runtime.DEFAULT_QUALITY,
        choices=image_runtime.QUALITIES,
        help="quick (default) = about half a minute; standard = 2-4 minutes; high = larger, 5-7 minutes.",
    )
    gen.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (0-2147483647).",
    )
    gen.add_argument(
        "-n",
        "--count",
        type=int,
        default=image_runtime.DEFAULT_COUNT,
        help=f"Number of variations ({image_runtime.MIN_COUNT}-{image_runtime.MAX_COUNT}, default: {image_runtime.DEFAULT_COUNT}).",
    )
    gen.add_argument(
        "-r",
        "--reference-image",
        default=None,
        help="Path to ONE reference image (makes one new picture of the same subject).",
    )
    gen.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional destination file (single image) or directory (batch) to copy output PNG(s) into.",
    )
    gen.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"Per-image worker timeout in seconds (default: {int(image_runtime.GENERATION_TIMEOUT_SECONDS)}, high: {int(image_runtime.HIGH_TIMEOUT_SECONDS)}).",
    )
    gen.add_argument("--json", action="store_true", help="Print the full result as JSON to stdout.")
    gen.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output on stderr.")

    # ---- continue ----
    co = sub.add_parser(
        "continue",
        help="Finish earlier pictures (quick ones, as a rule) in high quality: the same scenes, larger and finer.",
    )
    co.add_argument("image_path", nargs="+", help="Path(s) to 1-5 pictures; they render one after another.")
    co.add_argument("-p", "--prompt", default=None, help="Only for ONE picture not made here: describe it in English.")
    co.add_argument("-s", "--steps", type=int, default=image_runtime.DEFAULT_STEPS, help=argparse.SUPPRESS)
    co.add_argument("--seed", type=int, default=None, help="Random seed (default: the picture's own).")
    co.add_argument("-o", "--output", default=None, help="Optional destination file or directory to copy the PNG into.")
    co.add_argument("--timeout", type=float, default=None, help=f"Worker timeout in seconds (default: {int(image_runtime.HIGH_TIMEOUT_SECONDS)}).")
    co.add_argument("--json", action="store_true", help="Print the full result as JSON to stdout.")
    co.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output on stderr.")

    # ---- edit ----
    ed = sub.add_parser(
        "edit",
        help="Edit an existing PNG/JPEG/WebP image by English instruction.",
    )
    ed.add_argument("image_path", help="Path to the source image to edit.")
    ed.add_argument("prompt", help="English editing instruction.")
    ed.add_argument(
        "-s",
        "--steps",
        type=int,
        default=image_runtime.DEFAULT_STEPS,
        help=f"Inference steps ({image_runtime.MIN_STEPS}-{image_runtime.MAX_STEPS}, default: {image_runtime.DEFAULT_STEPS}).",
    )
    ed.add_argument(
        "-Q",
        "--quality",
        default=image_runtime.DEFAULT_QUALITY,
        choices=image_runtime.QUALITIES,
        help="quick (default) = about half a minute; standard = 2-4 minutes; high = larger, 5-7 minutes.",
    )
    ed.add_argument("--seed", type=int, default=None, help="Random seed (0-2147483647).")
    ed.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional destination file or directory to copy the edited PNG into.",
    )
    ed.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"Worker timeout in seconds (default: {int(image_runtime.GENERATION_TIMEOUT_SECONDS)}, high: {int(image_runtime.HIGH_TIMEOUT_SECONDS)}).",
    )
    ed.add_argument("--json", action="store_true", help="Print the full result as JSON to stdout.")
    ed.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output on stderr.")

    # ---- text ----
    tx = sub.add_parser(
        "text",
        help="Write text over a picture with a ready template (about a second).",
        description="Templates:\n" + text_overlay.template_guide(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    tx.add_argument("image_path", help="Path to the picture; it is not changed.")
    tx.add_argument("template", choices=list(text_overlay.TEMPLATES), help="The design.")
    tx.add_argument("title", help="The main words. \\n starts a new line, *words* get the accent colour.")
    for name in ("subtitle", "label", "detail"):
        tx.add_argument(f"--{name}", default=None, help=f"{name} (see the template's fields).")
    tx.add_argument("--point", action="append", dest="points", default=None, help="One point of a list; pass it several times.")
    tx.add_argument("--position", default=None, help="Where the words go, if the template has a choice.")
    tx.add_argument("--color", default=None, help=f"Accent colour: {', '.join(text_overlay.COLORS)} or #RRGGBB.")
    tx.add_argument("-o", "--output", default=None, help="Optional destination file or directory to copy the PNG into.")
    tx.add_argument("--json", action="store_true", help="Print the full result as JSON to stdout.")
    tx.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output on stderr.")

    # ---- design ----
    de = sub.add_parser("design", help="Draw your own HTML and CSS as a PNG (about a second).", description=free_design.GUIDE)
    de.add_argument("html", help="An .html file, or the HTML itself.")
    de.add_argument("-W", "--width", type=int, default=1080)
    de.add_argument("-H", "--height", type=int, default=1080)
    de.add_argument("-i", "--image", action="append", dest="images", default=None, help="A picture for the page: image1, image2, ... (up to 4).")
    de.add_argument("-o", "--output", default=None, help="Optional destination file or directory to copy the PNG into.")
    de.add_argument("--json", action="store_true", help="Print the full result as JSON to stdout.")
    de.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output on stderr.")

    # ---- status ----
    st = sub.add_parser("status", help="Check local pinned model readiness and runtime settings.")
    st.add_argument("--json", action="store_true", help="Print status as JSON to stdout.")

    return parser


def _make_reporters(quiet: bool):
    shown = None

    async def progress(value: float, message: str) -> None:
        nonlocal shown
        if not quiet:
            text, preview = image_runtime.split_preview(message)
            print(f"[{int(value):3d}%] {text}", file=sys.stderr, flush=True)
            if preview is not None and preview != shown:
                shown = preview  # one file per picture, replaced after each step
                print(f"[preview] {preview}", file=sys.stderr, flush=True)

    async def on_image(item: dict[str, object]) -> None:
        if not quiet:
            print(f"[ready] {item['output_path']}", file=sys.stderr, flush=True)

    return progress, on_image


def _emit_result(result: dict[str, object], *, as_json: bool, quiet: bool) -> int:
    ok = result.get("ok") is True
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    if not ok:
        error_type = result.get("error_type", "error")
        error_msg = result.get("error", "Unknown error")
        print(f"Error ({error_type}): {error_msg}", file=sys.stderr)
        return 1

    copied = result.get("copied_to")
    if isinstance(copied, list) and copied:
        for path in copied:
            print(path)
    elif isinstance(result.get("output_paths"), list):
        for path in result["output_paths"]:  # type: ignore[union-attr]
            print(path)
    else:
        print(result["output_path"])

    if not quiet:
        status = result.get("status", "completed")
        wall = result.get("wall_time_seconds")
        seed = result.get("seed")
        meta = f"status={status}"
        if seed is not None:
            meta += f" seed={seed}"
        if isinstance(wall, (int, float)):
            meta += f" time={wall:.1f}s"
        print(meta, file=sys.stderr)
        if status == "partial" and isinstance(result.get("stopped_because"), dict):
            stopped = result["stopped_because"]
            print(
                f"Warning: batch stopped early ({stopped.get('error_type')}: {stopped.get('error')})",
                file=sys.stderr,
            )
    return 0


def _cmd_status(as_json: bool) -> int:
    gen_ready, gen_reason = image_runtime.check_snapshot_ready()
    edit_ready, edit_reason = image_runtime.check_snapshot_ready(
        image_runtime.EDIT_MODEL_DIR, image_runtime.EDIT_PINNED_FILE_SIZES
    )
    quick_ok, quick_reason = image_runtime.quick_ready()
    payload: dict[str, object] = {
        "ok": gen_ready and edit_ready,
        "model": image_runtime.MODEL_ID,
        "generate_model": {
            "ready": gen_ready,
            "reason": gen_reason,
            "path": str(image_runtime.MODEL_DIR.expanduser().resolve()),
        },
        "edit_model": {
            "ready": edit_ready,
            "reason": edit_reason,
            "path": str(image_runtime.EDIT_MODEL_DIR.expanduser().resolve()),
        },
        "quick_mode": {
            "ready": quick_ok,
            "reason": quick_reason,
            "path": str(image_runtime.QUICK_LORA_PATH.expanduser().resolve()),
        },
        "defaults": {
            "quality": image_runtime.DEFAULT_QUALITY,
            "aspect_ratio": image_runtime.DEFAULT_ASPECT_RATIO,
            "steps": image_runtime.DEFAULT_STEPS,
            "step_cache_ratio": image_runtime.STEP_CACHE_RATIO,
            "reference_resolution": image_runtime.REFERENCE_RESOLUTION,
            "reference_kv_cache": image_runtime.REFERENCE_KV_CACHE,
        },
        "generated_dir": str(image_runtime.GENERATED_DIR.resolve()),
    }
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Model:          {payload['model']}")
        print(f"Generate model: {'READY' if gen_ready else 'NOT READY'} ({gen_reason}) -> {image_runtime.MODEL_DIR}")
        print(f"Edit model:     {'READY' if edit_ready else 'NOT READY'} ({edit_reason}) -> {image_runtime.EDIT_MODEL_DIR}")
        print(f"Quick mode:     {'READY' if quick_ok else 'NOT READY'} ({quick_reason}) -> {image_runtime.QUICK_LORA_PATH}")
        print(f"Output dir:     {image_runtime.GENERATED_DIR}")
        print(
            f"Defaults:       aspect_ratio={image_runtime.DEFAULT_ASPECT_RATIO}, "
            f"steps={image_runtime.DEFAULT_STEPS}, step_cache={image_runtime.STEP_CACHE_RATIO}, "
            f"ref={image_runtime.REFERENCE_RESOLUTION}px (kv_cache={'on' if image_runtime.REFERENCE_KV_CACHE else 'off'})"
        )
    return 0 if (gen_ready and edit_ready) else 1


async def _run_async(args: argparse.Namespace) -> int:
    if args.command == "status":
        return _cmd_status(args.json)

    progress, on_image = _make_reporters(args.quiet)

    if args.command in ("generate", "gen"):
        if args.prompt is not None and args.prompt_opt is not None:
            result = image_runtime._error(
                "validation_error",
                "pass either positional prompt or --prompt, not both.",
            )
            return _emit_result(result, as_json=args.json, quiet=args.quiet)
        prompt = args.prompt_opt if args.prompt_opt is not None else args.prompt
        ref_path = _resolve_input_path(args.reference_image)
        result = await image_runtime.generate_image(
            prompt,
            aspect_ratio=args.aspect_ratio,
            steps=args.steps,
            seed=args.seed,
            count=args.count,
            prompts=args.prompts,
            reference_image=ref_path,
            quality=args.quality,
            progress=progress,
            on_image=on_image,
            timeout_seconds=args.timeout,
        )
    elif args.command == "continue":
        result = await image_runtime.generate_image(
            args.prompt,
            steps=args.steps,
            seed=args.seed,
            continue_from=[cast(str, _resolve_input_path(path)) for path in args.image_path],
            progress=progress,
            on_image=on_image,
            timeout_seconds=args.timeout,
        )
    elif args.command == "edit":
        img_path = _resolve_input_path(args.image_path)
        assert img_path is not None
        result = await image_runtime.edit_image(
            args.prompt,
            img_path,
            steps=args.steps,
            seed=args.seed,
            quality=args.quality,
            progress=progress,
            timeout_seconds=args.timeout,
        )
    elif args.command == "text":
        result = await text_overlay.add_text(
            cast(str, _resolve_input_path(args.image_path)), args.template, args.title, args.subtitle, args.label, args.detail,
            args.points, args.position, args.color, progress=progress,
        )
    elif args.command == "design":
        is_file = args.html.lower().endswith((".html", ".htm"))
        result = await free_design.design_image(
            cast(str, _resolve_input_path(args.html)) if is_file else args.html, args.width, args.height,
            [cast(str, _resolve_input_path(path)) for path in args.images or []], progress=progress,
        )
    else:  # pragma: no cover
        return 2

    if result.get("ok") is True and args.output:
        try:
            copied = _copy_outputs(result, args.output)
            result["copied_to"] = copied
        except (OSError, ValueError) as exc:
            error_result = image_runtime._error("output_error", f"Could not copy output: {exc}")
            return _emit_result(error_result, as_json=args.json, quiet=args.quiet)

    return _emit_result(result, as_json=args.json, quiet=args.quiet)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run_async(args))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
