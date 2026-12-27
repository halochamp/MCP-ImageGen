#!/usr/bin/env python3
"""Make `latent_preview.npy`, the matrix that turns latents into the preview shown after each step.

    .venv/bin/python fit_preview.py PICTURE_FOLDER

Only needed for a model with another VAE. The VAE encodes every picture; a least-squares fit then maps each latent and
its 8 neighbours (577 numbers) to 8 x 8 RGB pixels. The shipped file comes from 30 pictures made with Qwen Image 2.1;
fitted without a quarter of them, those came out at 20-23 dB: half size, soft, every object recognisable."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import image_runtime
import step_preview
import worker

LONG_SIDE = 1024


def variants(picture):
    """The picture, plus grey, pale and tinted copies: without them, fog and snow came out purple."""

    from PIL import Image, ImageEnhance

    yield picture
    yield picture.convert("L").convert("RGB")
    yield Image.blend(ImageEnhance.Color(picture).enhance(0.4), Image.new("RGB", picture.size, (235, 235, 235)), 0.45)
    red, green, blue = picture.split()
    yield Image.merge("RGB", (blue, red, green))


def main(folder: str) -> None:
    import mlx.core as mx
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
    from PIL import Image

    mx.set_cache_limit(worker.DECODE_CACHE_LIMIT_BYTES)
    vae = QwenImage21(model_path=str(image_runtime.MODEL_DIR)).vae
    block = step_preview.PIXELS_PER_LATENT
    left, right = 0.0, 0.0
    pictures = [path for path in sorted(Path(folder).iterdir()) if path.suffix.lower() in image_runtime.INPUT_EXTENSIONS]
    for path in pictures:
        with Image.open(path) as opened:
            picture = opened.convert("RGB")
        scale = min(1.0, LONG_SIDE / max(picture.size))
        columns, rows = (int(side * scale) // 16 for side in picture.size)
        for variant in variants(picture.resize((columns * 16, rows * 16), Image.Resampling.LANCZOS)):
            pixels = np.asarray(variant, np.float32) / 127.5 - 1
            latents = vae.encode(mx.array(pixels).transpose(2, 0, 1)[None]).astype(mx.float32)
            features = step_preview.features(np.array(latents).reshape(-1, rows, columns).transpose(1, 2, 0)).astype(np.float64)
            small = pixels.reshape(rows * block, 16 // block, columns * block, 16 // block, 3).mean((1, 3))
            target = small.reshape(rows, block, columns, block, 3).transpose(0, 2, 1, 3, 4).reshape(rows * columns, -1)
            left, right = left + features.T @ features, right + features.T @ target
        print(path.name, flush=True)
    if not pictures:
        raise SystemExit("no pictures in that folder")
    ridge = 0.01 * np.trace(left) / len(left) * np.eye(len(left))
    np.save(step_preview.MATRIX_PATH, np.linalg.solve(left + ridge, right).astype(np.float16))
    print(f"wrote {step_preview.MATRIX_PATH}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
