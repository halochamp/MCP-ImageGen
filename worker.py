#!/usr/bin/env python3
"""One-shot internal worker: one Qwen Image 2.1 generation through mflux's native API.

Low-RAM recipe (measured at 1024x1024, footprint ~5.8 GiB versus ~23.5 GiB for stock
mflux, same images: mean abs diff ~1/255, no tile seams):

* the prompt embeddings are evaluated BEFORE mflux frees the text encoder; left lazy
  they keep the 4 GiB encoder alive and it overlaps the 4 GiB transformer (7.7 GiB);
* the VAE decodes in 256 px tiles instead of one untiled pass (19 GiB at 1024x1024);
* the VAE decode runs in its OWN process. Freeing the transformer inside the process
  that used it is not reliable: under memory pressure (cold page cache beside the 35B)
  MLX kept ~2.4 GiB of its weights alive after every Python reference was gone, which
  put the decode at 7.3 GiB. A process exit returns that memory for certain.

Run without arguments this file is a light orchestrator (it imports no MLX): it reads
the JSON request on stdin, runs ``--denoise`` (or ``--edit`` when the request has
``"mode": "edit"``) and then ``--decode`` as child processes one after the other, and
forwards their progress.

Editing (``--edit``) measured at 768x768 with CFG: footprint 6.7 GiB (1024x1024: 7.9 GiB;
stock mflux 14.7 GiB) from three changes: the reference image is VAE-encoded in 256 px
tiles (full: +3.5 GiB), the K/V cache of the reference tokens is off (+8 GiB at 1024x1024,
+4.4 GiB at 768), and the same eval/own-process rules as generation apply. Progress goes out as JSON lines on
stdout (``{"event": "progress", ...}``); the last line is the result object.
"""

from __future__ import annotations

import json
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping

DECODE_TILE_PX = 256
MLX_CACHE_LIMIT_BYTES = 1000**3
# The tiled decode allocates and frees buffers per tile; without a cap MLX keeps them all
# cached (measured: 6.4 GiB footprint for a 4.0 GiB decode).
DECODE_CACHE_LIMIT_BYTES = 256 * 2**20
# After the text encoder is freed nothing but small tensors may remain before the
# transformer loads (the weights are lazy, so only the encoder is resident at that point).
RELEASED_ACTIVE_BYTES = 1.0 * 2**30
# The edit stage keeps the 1 GiB VAE (it encoded the reference image) resident.
EDIT_RELEASED_ACTIVE_BYTES = 2.0 * 2**30
RELEASE_WAIT_SECONDS = 30.0
ENCODE_TILE_PX = 256
ENCODE_TILE_OVERLAP_PX = 64


def _emit(payload: Mapping[str, object]) -> None:
    sys.stdout.write(json.dumps(dict(payload), ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _progress(stage: str, step: int = 0, total: int = 0) -> None:
    _emit({"event": "progress", "stage": stage, "step": step, "total": total})


def _max_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux reports KiB. The production target is macOS,
    # but keeping the fallback makes local unit/manual execution intelligible.
    return value if sys.platform == "darwin" else value * 1024


def _latents_path(request: Mapping[str, object]) -> Path:
    return Path(str(request["output"])).with_suffix(".latents.safetensors")


def _wait_until_released(limit_bytes: float) -> None:
    """Block (bounded) until MLX's active memory is back under `limit_bytes`."""
    import gc

    import mlx.core as mx

    deadline = time.monotonic() + RELEASE_WAIT_SECONDS
    while True:
        mx.synchronize()
        gc.collect()
        mx.clear_cache()
        if mx.get_active_memory() <= limit_bytes or time.monotonic() >= deadline:
            return
        time.sleep(0.1)


# ---------------------------------------------------------------- stage: denoise


class _StopBeforeDecode(Exception):
    """Raised by the patched VAE decode once the final latents are saved."""


def _run_denoise(request: Mapping[str, object]) -> dict[str, object]:
    import mlx.core as mx
    from mflux.callbacks.instances.memory_saver import MemorySaver
    from mflux.models.qwen21.variants.txt2img import qwen_image_21
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21

    steps = int(request["steps"])
    latents_path = _latents_path(request)

    def wait_until_released() -> None:
        _wait_until_released(RELEASED_ACTIVE_BYTES)

    class LowMemoryQwenImage(QwenImage21):
        """QwenImage21 that materialises the prompt embeddings right after encoding."""

        def _encode_prompt(self, prompt: str):
            _progress("encoding")
            embeds, mask = super()._encode_prompt(prompt)
            mx.eval(embeds, mask)
            return embeds, mask

    class Progress:
        def call_before_loop(self, seed, prompt, latents, config, **_kwargs) -> None:
            wait_until_released()  # the text encoder must be gone before the transformer loads
            _progress("denoising", 0, steps)

        def call_in_loop(self, t, seed, prompt, latents, config, time_steps, **_kwargs) -> None:
            _progress("denoising", t + 1, steps)

    def save_latents_and_stop(vae, latent, tiling_config=None):
        mx.save_safetensors(str(latents_path), {"latents": latent})
        raise _StopBeforeDecode

    qwen_image_21.VAEUtil.decode = staticmethod(save_latents_and_stop)  # decode runs in its own process

    _progress("loading")
    model = LowMemoryQwenImage(model_path=request["snapshot"])
    model.callbacks.register(
        MemorySaver(
            model=model,
            keep_transformer=False,
            cache_limit_bytes=MLX_CACHE_LIMIT_BYTES,
            num_seeds=1,
        )
    )
    model.callbacks.register(Progress())
    try:
        model.generate_image(
            seed=int(request["seed"]),
            prompt=request["prompt"],
            negative_prompt=request["negative_prompt"],
            width=int(request["width"]),
            height=int(request["height"]),
            guidance=float(request["guidance"]),
            num_inference_steps=steps,
        )
    except _StopBeforeDecode:
        pass
    else:
        raise RuntimeError("denoise finished without producing latents")
    return {"mlx_peak_bytes": int(mx.get_peak_memory())}


# ------------------------------------------------------------------ stage: edit


def _run_edit(request: Mapping[str, object]) -> dict[str, object]:
    import mlx.core as mx
    from mflux.callbacks.instances.memory_saver import MemorySaver
    from mflux.models.common.vae.tiling_config import TilingConfig
    from mflux.models.common.vae.vae_tiler import VAETiler
    from mflux.models.qwen21.variants.edit import qwen_image_21_edit

    steps = int(request["steps"])
    latents_path = _latents_path(request)

    class LowMemoryQwenEdit(qwen_image_21_edit.QwenImage21Edit):
        """QwenImage21Edit that materialises the prompt embeddings right after encoding."""

        def _encode_prompt(self, prompt, images):
            _progress("encoding")
            encoded = super()._encode_prompt(prompt, images)
            mx.eval(*encoded)  # the CFG negative prompt included: mflux only evals the positive one
            return encoded

    class Progress:
        def call_before_loop(self, seed, prompt, latents, config, **_kwargs) -> None:
            _wait_until_released(EDIT_RELEASED_ACTIVE_BYTES)  # the encoder must be gone first
            _progress("denoising", 0, steps)

        def call_in_loop(self, t, seed, prompt, latents, config, time_steps, **_kwargs) -> None:
            _progress("denoising", t + 1, steps)

    def save_latents_and_stop(vae, latent, tiling_config=None):
        mx.save_safetensors(str(latents_path), {"latents": latent})
        raise _StopBeforeDecode

    qwen_image_21_edit.VAEUtil.decode = staticmethod(save_latents_and_stop)  # decode runs in its own process

    _progress("loading")
    model = LowMemoryQwenEdit(model_path=request["snapshot"])
    model.tiling_config = TilingConfig(vae_decode_tile_size=DECODE_TILE_PX)

    # mflux encodes the reference image with one untiled VAE pass (+3.5 GiB at 1024 px).
    encode_fn = model.vae.encode

    def encode_tiled(pixels):
        result = VAETiler.encode_image_tiled(
            image=pixels,
            encode_fn=encode_fn,
            latent_channels=getattr(model.vae, "latent_channels", 16),
            tile_size=(ENCODE_TILE_PX, ENCODE_TILE_PX),
            tile_overlap=(ENCODE_TILE_OVERLAP_PX, ENCODE_TILE_OVERLAP_PX),
            spatial_scale=getattr(model.vae, "spatial_scale", 8),
        )
        mx.eval(result)
        return result

    model.vae.encode = encode_tiled
    model.callbacks.register(
        MemorySaver(
            model=model,
            keep_transformer=False,
            cache_limit_bytes=MLX_CACHE_LIMIT_BYTES,
            num_seeds=1,
        )
    )
    model.callbacks.register(Progress())
    try:
        model.generate_image(
            seed=int(request["seed"]),
            prompt=request["prompt"],
            negative_prompt=request["negative_prompt"],
            guidance=float(request["guidance"]),
            num_inference_steps=steps,
            image_paths=[request["source"]],
            output_resolution=int(request["output_resolution"]),
            use_kv_cache=False,  # the reference K/V cache costs +4.4 GiB at 768 px (+8 at 1024 px)
        )
    except _StopBeforeDecode:
        pass
    else:
        raise RuntimeError("edit finished without producing latents")
    return {"mlx_peak_bytes": int(mx.get_peak_memory())}


# ----------------------------------------------------------------- stage: decode


def _run_decode(request: Mapping[str, object]) -> dict[str, object]:
    import mlx.core as mx
    from mflux.models.common.vae.tiling_config import TilingConfig
    from mflux.models.common.vae.vae_util import VAEUtil
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
    from mflux.utils.image_util import ImageUtil

    latents_path = _latents_path(request)
    mx.set_cache_limit(DECODE_CACHE_LIMIT_BYTES)
    _progress("decoding")
    # Only the VAE is ever evaluated: the other components stay lazy and cost no memory.
    # The edit and generation checkpoints share a byte-identical VAE.
    model = QwenImage21(model_path=request.get("decode_snapshot") or request["snapshot"])
    latents = mx.load(str(latents_path))["latents"]
    decoded = VAEUtil.decode(
        vae=model.vae,
        latent=latents,
        tiling_config=TilingConfig(vae_decode_tile_size=DECODE_TILE_PX),
    )
    image = ImageUtil.to_pil(decoded)
    _progress("saving")
    image.save(str(request["output"]), format="PNG")
    return {"mlx_peak_bytes": int(mx.get_peak_memory())}


def _stage_main(stage: str) -> int:
    started = time.perf_counter()
    try:
        request = json.load(sys.stdin)
        if not isinstance(request, dict):
            raise ValueError("worker request must be a JSON object")
        runners = {"--denoise": _run_denoise, "--edit": _run_edit, "--decode": _run_decode}
        extra = runners[stage](request)
        _emit(
            {
                "ok": True,
                "wall_time_seconds": time.perf_counter() - started,
                "max_rss_bytes": _max_rss_bytes(),
                **extra,
            }
        )
        return 0
    except Exception as exc:
        print(
            f"native image generation failed: {type(exc).__name__}: {str(exc)[:500]}",
            file=sys.stderr,
        )
        _emit({"ok": False, "error": "Native image generation failed."})
        return 1


# ------------------------------------------------------------------ orchestrator

_current_child: subprocess.Popen | None = None


def _terminate_child(*_args: object) -> None:
    child = _current_child
    if child is not None and child.poll() is None:
        child.kill()
    raise SystemExit(143)


def _run_stage(stage: str, request: Mapping[str, object]) -> dict[str, object]:
    """Run one stage in a child process, forward its progress, return its result line."""
    global _current_child
    child = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), stage],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=os.environ.copy(),
    )
    _current_child = child
    try:
        assert child.stdin is not None and child.stdout is not None
        child.stdin.write(json.dumps(dict(request), ensure_ascii=False) + "\n")
        child.stdin.close()
        result: dict[str, object] | None = None
        for line in child.stdout:
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            if data.get("event") == "progress":
                _emit(data)
            elif "ok" in data:
                result = data
        child.wait()
    finally:
        _current_child = None
        if child.poll() is None:
            child.kill()
            child.wait()
    if child.returncode != 0 or not isinstance(result, dict) or result.get("ok") is not True:
        raise RuntimeError(f"{stage} stage failed (exit {child.returncode})")
    return result


def _orchestrate() -> int:
    started = time.perf_counter()
    signal.signal(signal.SIGTERM, _terminate_child)
    latents_path: Path | None = None
    try:
        request = json.load(sys.stdin)
        if not isinstance(request, dict):
            raise ValueError("worker request must be a JSON object")
        latents_path = _latents_path(request)
        denoise = _run_stage("--edit" if request.get("mode") == "edit" else "--denoise", request)
        decode = _run_stage("--decode", request)
        _emit(
            {
                "ok": True,
                "wall_time_seconds": time.perf_counter() - started,
                "max_rss_bytes": max(int(denoise["max_rss_bytes"]), int(decode["max_rss_bytes"])),
                "mlx_peak_bytes": max(int(denoise["mlx_peak_bytes"]), int(decode["mlx_peak_bytes"])),
            }
        )
        return 0
    except Exception as exc:
        print(
            f"native image generation failed: {type(exc).__name__}: {str(exc)[:500]}",
            file=sys.stderr,
        )
        _emit({"ok": False, "error": "Native image generation failed."})
        return 1
    finally:
        if latents_path is not None:
            latents_path.unlink(missing_ok=True)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in ("--denoise", "--edit", "--decode"):
        return _stage_main(sys.argv[1])
    return _orchestrate()


if __name__ == "__main__":
    raise SystemExit(main())
