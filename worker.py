#!/usr/bin/env python3
"""One-shot internal worker: one Qwen Image 2.1 generation through mflux's native API.

Low-RAM recipe (measured at 1024x1024, footprint ~5.8 GiB versus ~23.5 GiB for stock
mflux, same images: mean abs diff ~1/255, no tile seams):

* the prompt embeddings are evaluated BEFORE mflux frees the text encoder; left lazy
  they keep the 4 GiB encoder alive and it overlaps the 4 GiB transformer (7.7 GiB);
* the VAE decodes in 256 px tiles instead of one untiled pass (19 GiB at 1024x1024);
* the VAE decode runs in its OWN process. Freeing the transformer inside the process
  that used it is not reliable: under memory pressure (cold page cache beside a ~35 GB LLM)
  MLX kept ~2.4 GiB of its weights alive after every Python reference was gone, which
  put the decode at 7.3 GiB. A process exit returns that memory for certain.

Run without arguments this file is a light orchestrator (it imports no MLX): it reads
the JSON request on stdin, runs ``--denoise`` (or ``--edit`` when the request has
``"mode": "edit"``) and then ``--decode`` as child processes one after the other, and
forwards their progress. A request with a ``source`` picture (an edit, a reference, or a
quick picture that is continued in high quality) runs ``--encode`` first.

Editing (``--edit``) measured at 768x768 with CFG: 6.8 GiB for the whole process tree (stock
mflux 14.7 GiB) from three changes: the source picture goes through the VAE in one piece but in
its own process, the K/V cache of the reference tokens is off (+8 GiB at 1024x1024, +4.4 GiB at
768), and the same eval/own-process rules as generation apply. Progress goes out as JSON lines on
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
from typing import Mapping, cast

from step_preview import StepPreview

DECODE_TILE_PX = 256
MLX_CACHE_LIMIT_BYTES = 1000**3
# The tiled decode allocates and frees buffers per tile; without a cap MLX keeps them all
# cached (measured: 6.4 GiB footprint for a 4.0 GiB decode).
DECODE_CACHE_LIMIT_BYTES = 256 * 2**20
# After the text encoder is freed nothing but small tensors may remain before the
# transformer loads (the weights are lazy, so only the encoder is resident at that point).
RELEASED_ACTIVE_BYTES = 1.0 * 2**30
# The edit stage holds the source picture's latents and the vision part too.
EDIT_RELEASED_ACTIVE_BYTES = 2.0 * 2**30
RELEASE_WAIT_SECONDS = 30.0


def _emit(payload: Mapping[str, object]) -> None:
    sys.stdout.write(json.dumps(dict(payload), ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _progress(stage: str, step: int = 0, total: int = 0, *, preview: bool = False) -> None:
    _emit({"event": "progress", "stage": stage, "step": step, "total": total, **({"preview": True} if preview else {})})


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


# ------------------------------------------------- quick mode: distilled LoRA + its own schedule


def _fast_schedule(request: Mapping[str, object]) -> str:
    """Name of the mflux scheduler for this request.

    A distilled LoRA only works on the sigma nodes it was trained with: the raw nodes get the model's resolution shift
    but NOT its terminal rescale (that would wreck the last step). mflux ships such a class for one LoRA; here the nodes
    come from the request."""

    nodes = request.get("sigma_nodes")
    if not nodes:
        return "linear"
    import mlx.core as mx
    from mflux.models.qwen21.model import qwen21_scheduler

    trained_nodes = tuple(float(node) for node in nodes)  # type: ignore[union-attr]

    class FixedNodesScheduler(qwen21_scheduler.ViggleTurboScheduler):
        SIGMA_NODES = trained_nodes

        def step(self, noise, timestep, latents, **_kwargs):
            # Few, large steps: add in float32, then cast back (as mflux does for its Turbo checkpoint).
            dt = self._sigmas[timestep + 1] - self._sigmas[timestep]
            return (latents.astype(mx.float32) + noise.astype(mx.float32) * dt).astype(latents.dtype)

    # The edit pipeline accepts only the names "linear" and "viggle_turbo", so the class takes that name.
    qwen21_scheduler.register_contrib(FixedNodesScheduler, "viggle_turbo")
    return "viggle_turbo"


def _lora_arguments(request: Mapping[str, object]) -> dict[str, object]:
    """LoRA arguments of the model constructor. Never baked: 4-bit weights would round most of a small update away."""

    if not request.get("lora"):
        return {}
    from mflux.models.qwen21.weights.qwen21_lora_mapping import Qwen21LoRAMapping

    # mflux reads "lora_A"/"lora_B" names only; the original Lightning file says "lora.down"/"lora.up".
    mapping = Qwen21LoRAMapping.get_mapping()
    for target in mapping:
        for patterns, theirs, ours in (
            (target.possible_down_patterns, ".lora_A.weight", ".lora.down.weight"),
            (target.possible_up_patterns, ".lora_B.weight", ".lora.up.weight"),
        ):
            patterns += [name.replace(theirs, ours) for name in patterns if name.endswith(theirs)]
    Qwen21LoRAMapping.get_mapping = staticmethod(lambda: mapping)
    return {"lora_paths": [str(request["lora"])], "lora_scales": [1.0], "bake_lora": False}


def _source_latents_path(request: Mapping[str, object]) -> Path:
    return Path(str(request["output"])).with_suffix(".source.safetensors")


def _run_encode(request: Mapping[str, object]) -> dict[str, object]:
    """The given picture through the VAE, in one piece and in its own process.

    In 256 px tiles (an earlier version) the latents were 70 % off the real ones (512 px tiles: 42 %): the encoder looks at
    the whole picture. Continued from such latents, eyes came out milky and skin rough."""

    import mlx.core as mx
    import numpy as np
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
    from PIL import Image

    mx.set_cache_limit(DECODE_CACHE_LIMIT_BYTES)
    _progress("encoding")
    model = QwenImage21(model_path=request.get("decode_snapshot") or request["snapshot"])  # only the VAE is ever evaluated
    with Image.open(str(request["source"])) as picture:
        pixels = mx.array(np.asarray(picture.convert("RGB")).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
    latents = model.vae.encode(pixels)
    mx.save_safetensors(str(_source_latents_path(request)), {"latents": latents, "size": mx.array(pixels.shape[-2:])})
    return {"mlx_peak_bytes": int(mx.get_peak_memory())}


def _use_source_latents(vae, request: Mapping[str, object]) -> None:
    """Hand the latents of the encode stage to mflux when it asks for them."""

    import mlx.core as mx

    stored = mx.load(str(_source_latents_path(request)))
    size = tuple(stored["size"].tolist())

    def encode(pixels):
        if tuple(pixels.shape[-2:]) != size:
            raise RuntimeError(f"the picture was encoded at {size}, mflux asks for {tuple(pixels.shape[-2:])}")
        return stored["latents"]

    vae.encode = encode


# ---------------------------------------------------------------- stage: denoise


class _StopBeforeDecode(Exception):
    """Raised by the patched VAE decode once the final latents are saved."""


def _run_denoise(request: Mapping[str, object]) -> dict[str, object]:
    import mlx.core as mx
    from mflux.callbacks.instances.memory_saver import MemorySaver
    from mflux.models.common.vae.tiling_config import TilingConfig
    from mflux.models.qwen21.variants.txt2img import qwen_image_21
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21

    steps = int(request["steps"])
    latents_path = _latents_path(request)
    preview = StepPreview(cast(str | None, request.get("preview")))
    # Continuing an earlier picture: it is enlarged, noised as far as step `start_step` and drawn on from there.
    source = request.get("source")
    start = int(request.get("start_step") or 0) if source else 0  # type: ignore[call-overload]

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
            _progress("denoising", 0, steps - start)

        def call_in_loop(self, t, seed, prompt, latents, config, time_steps, **_kwargs) -> None:
            _progress("denoising", t + 1 - start, steps - start, preview=preview.ready)

    def save_latents_and_stop(vae, latent, tiling_config=None):
        mx.save_safetensors(str(latents_path), {"latents": latent})
        raise _StopBeforeDecode

    qwen_image_21.VAEUtil.decode = staticmethod(save_latents_and_stop)  # decode runs in its own process

    _progress("loading")
    model = LowMemoryQwenImage(model_path=request["snapshot"], **_lora_arguments(request))
    if source:
        _use_source_latents(model.vae, request)
    model.callbacks.register(
        MemorySaver(
            model=model,
            keep_transformer=False,
            cache_limit_bytes=MLX_CACHE_LIMIT_BYTES,
            num_seeds=1,
        )
    )
    model.callbacks.register(preview)  # before Progress, which reports it
    model.callbacks.register(Progress())
    if source:  # MemorySaver makes mflux cut the picture into tiles again; the encode stage has done it in one piece
        model.tiling_config = TilingConfig(vae_decode_tile_size=DECODE_TILE_PX, vae_encode_tiled=False)
    try:
        model.generate_image(
            seed=int(request["seed"]),
            prompt=request["prompt"],
            negative_prompt=request.get("negative_prompt") or None,  # quick mode runs without CFG and without it
            width=int(request["width"]),
            height=int(request["height"]),
            guidance=float(request["guidance"]),
            image_path=str(source) if source else None,
            image_strength=(start + 0.5) / steps if source else None,  # mflux: first step = int(steps * strength)
            num_inference_steps=steps,
            scheduler=_fast_schedule(request),
            step_cache_ratio=float(request.get("step_cache_ratio") or 0) or None,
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
    from mflux.models.qwen21.variants.edit import qwen_image_21_edit

    steps = int(request["steps"])
    latents_path = _latents_path(request)
    preview = StepPreview(cast(str | None, request.get("preview")))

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
            _progress("denoising", t + 1, steps, preview=preview.ready)

    def save_latents_and_stop(vae, latent, tiling_config=None):
        mx.save_safetensors(str(latents_path), {"latents": latent})
        raise _StopBeforeDecode

    qwen_image_21_edit.VAEUtil.decode = staticmethod(save_latents_and_stop)  # decode runs in its own process

    _progress("loading")
    model = LowMemoryQwenEdit(model_path=request["snapshot"], **_lora_arguments(request))
    model.tiling_config = TilingConfig(vae_decode_tile_size=DECODE_TILE_PX)

    _use_source_latents(model.vae, request)
    model.callbacks.register(
        MemorySaver(
            model=model,
            keep_transformer=False,
            cache_limit_bytes=MLX_CACHE_LIMIT_BYTES,
            num_seeds=1,
        )
    )
    model.callbacks.register(preview)  # before Progress, which reports it
    model.callbacks.register(Progress())
    try:
        model.generate_image(
            seed=int(request["seed"]),
            prompt=request["prompt"],
            negative_prompt=request.get("negative_prompt") or None,  # quick mode runs without CFG and without it
            guidance=float(request["guidance"]),
            num_inference_steps=steps,
            scheduler=_fast_schedule(request),
            image_paths=[request["source"]],  # exactly ONE reference picture, always (each more would add RAM)
            output_resolution=int(request["output_resolution"]),
            width=int(request["width"]) if request.get("width") else None,    # a reference-picture generation names its own
            height=int(request["height"]) if request.get("height") else None,  # size; an edit leaves both to mflux
            use_kv_cache=bool(request.get("kv_cache", False)),  # off: the reference K/V cache costs +4.4 GiB at 768 px (+8 at 1024 px); a reference-picture run may turn it on when measured under the ceiling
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
        runners = {"--encode": _run_encode, "--denoise": _run_denoise, "--edit": _run_edit, "--decode": _run_decode}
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
        encode = _run_stage("--encode", request) if request.get("source") else {}
        denoise = _run_stage("--edit" if request.get("mode") == "edit" else "--denoise", request)
        decode = _run_stage("--decode", request)
        _emit(
            {
                "ok": True,
                "wall_time_seconds": time.perf_counter() - started,
                "max_rss_bytes": max(int(stage.get("max_rss_bytes", 0)) for stage in (encode, denoise, decode)),
                "mlx_peak_bytes": max(int(stage.get("mlx_peak_bytes", 0)) for stage in (encode, denoise, decode)),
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
            _source_latents_path(request).unlink(missing_ok=True)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in ("--encode", "--denoise", "--edit", "--decode"):
        return _stage_main(sys.argv[1])
    return _orchestrate()


if __name__ == "__main__":
    raise SystemExit(main())
