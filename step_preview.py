"""The picture as the model sees it now, written as a small JPEG after every step of Qwen Image 2.1 in mflux.

    model.callbacks.register(StepPreview("/path/preview.jpg"))

A step moves the latents along a straight line, so its end follows from two neighbouring states:
x0 = x[t+1] - sigma[t+1] * (x[t+1] - x[t]) / (sigma[t+1] - sigma[t]). One small matrix (latent_preview.npy, made by
fit_preview.py of MCP-ImageGen) turns every latent and its 8 neighbours into 8 x 8 pixels: half the picture's size, on the CPU, a
few hundredths of a second. The VAE is not used: its decode would not fit in memory beside the transformer.
The final picture does not change, and a failure here only ends the previews.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PIXELS_PER_LATENT = 8
MATRIX_PATH = Path(__file__).resolve().parent / "latent_preview.npy"


def features(latents):
    """(rows, columns, 64) latents -> one row per latent: itself, its 8 neighbours and a constant."""

    import numpy as np

    rows, columns, _ = latents.shape
    padded = np.pad(latents, ((1, 1), (1, 1), (0, 0)), mode="edge")
    shifted = [padded[y : y + rows, x : x + columns] for y in range(3) for x in range(3)]
    return np.concatenate([*shifted, np.ones((rows, columns, 1), latents.dtype)], axis=2).reshape(rows * columns, -1)


class StepPreview:
    """An mflux callback. `ready` says whether the step just done left a new preview."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.ready = False
        self._latents = None
        self._matrix = None

    def call_before_loop(self, seed, prompt, latents, config, **_kwargs) -> None:
        if self.path is not None:
            self._latents = latents

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps, **_kwargs) -> None:
        self.ready = False
        if self.path is None:
            return
        try:
            self._write(t, latents, config)
            self.ready = True
        except Exception as exc:
            print(f"preview stopped: {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr)
            self.path = self._latents = None

    def _write(self, t: int, latents, config) -> None:
        import mlx.core as mx
        import numpy as np
        from PIL import Image

        assert self.path is not None
        before, now = (np.array(state.astype(mx.float32)) for state in (self._latents, latents))
        self._latents = latents
        sigma, sigma_next = (float(config.scheduler.sigmas[index].item()) for index in (t, t + 1))
        final = now - sigma_next * (now - before) / (sigma_next - sigma)
        rows, columns, block = config.height // 16, config.width // 16, PIXELS_PER_LATENT
        if self._matrix is None:
            self._matrix = np.load(MATRIX_PATH).astype(np.float32)
        pixels = features(final.reshape(rows, columns, -1)) @ self._matrix
        pixels = pixels.reshape(rows, columns, block, block, 3).transpose(0, 2, 1, 3, 4)
        pixels = ((pixels.reshape(rows * block, columns * block, 3).clip(-1, 1) + 1) * 127.5).astype(np.uint8)
        unfinished = self.path.with_suffix(".part")
        Image.fromarray(pixels).save(unfinished, format="JPEG", quality=80)
        os.replace(unfinished, self.path)  # a reader never sees half a file
