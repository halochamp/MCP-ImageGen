"""Convert the mlx-community Qwen-Image-2.1 4-bit checkpoint into the layout mflux loads.

Download the source first (about 10.5 GB):

    HF_HUB_DISABLE_XET=1 hf download mlx-community/Qwen-Image-2.1-MLX-4bit \
        --local-dir ~/Models/ImageStudio/Qwen-Image-2.1-MLX-4bit

Then convert, once for text-to-image and once for editing:

    python tools/convert_weights.py            # -> <models>/Qwen-Image-2.1-MLX-4bit-mflux
    python tools/convert_weights.py --edit     # -> <models>/Qwen-Image-2.1-MLX-4bit-mflux-edit

Generation: only the safetensors *header* changes (tensor bytes are copied unchanged):
  * mflux treats a file as already MLX-converted only if the header metadata has `mflux_version`;
    mlx-community writes just {"format": "mlx"}, so mflux would transpose the conv weights twice;
  * a few parameter names differ (transformer modulation / timestep embedder, text-encoder prefix).
Editing keeps the vision tower, renames its tensors, dequantizes four transformer layers that
mflux's edit pipeline leaves unquantized and transposes the conv3d patch embedding. The edit step
loads the 4 GB transformer and the 5 GB text encoder through MLX, so run it with free memory.

The result is checked by `image_runtime.py` against pinned byte sizes (`model_not_ready` on a mismatch).
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

DEFAULT_ROOT = Path("~/Models/ImageStudio").expanduser()
LEVEL = {"transformer": "4", "text_encoder": "4", "vae": "None"}
# The edit pipeline leaves these layers unquantized (the text-to-image one quantizes them).
EDIT_FLOAT_LAYERS = (
    "modulation.layers.1",
    "norm_out.linear",
    "time_text_embed.timestep_embedder.linear_1",
    "time_text_embed.timestep_embedder.linear_2",
)


def rename(component: str, key: str, keep_vision: bool) -> str | None:
    """New tensor name, or None to drop the tensor."""
    if component == "transformer":
        if key.startswith("modulation.0."):
            return "modulation.layers.1." + key[len("modulation.0.") :]
        if key.startswith("time_text_embed.linear_"):
            return "time_text_embed.timestep_embedder." + key[len("time_text_embed.") :]
        return key
    if component == "text_encoder" and not keep_vision:
        if key.startswith(("vision_tower.", "language_model.lm_head.")):
            return None
        return key.removeprefix("language_model.model.")
    if component == "text_encoder":  # edit model: language_model + visual + lm_head
        if key.startswith("vision_tower."):
            return "visual." + key[len("vision_tower.") :]
        if key.startswith("language_model.lm_head."):
            return key[len("language_model.") :]
        return key.replace("language_model.model.", "language_model.", 1)
    return key


def rewrite_dequantized(src: Path, dst: Path, meta: dict, keep_vision: bool) -> None:
    import mlx.core as mx

    renamed = {rename("transformer", key, keep_vision): value for key, value in mx.load(str(src)).items()}
    for layer in EDIT_FLOAT_LAYERS:
        w, s, b = (renamed.pop(f"{layer}.{n}") for n in ("weight", "scales", "biases"))
        renamed[f"{layer}.weight"] = mx.dequantize(w, s, b, group_size=64, bits=4).astype(s.dtype)
    mx.save_safetensors(str(dst), renamed, metadata={"format": "mlx", **meta})
    print(f"rewrote transformer (dequantized {len(EDIT_FLOAT_LAYERS)} layers): {len(renamed)} tensors", flush=True)


def rewrite_text_encoder_edit(src: Path, dst: Path, meta: dict) -> None:
    import mlx.core as mx

    renamed = {rename("text_encoder", k, True): v for k, v in mx.load(str(src)).items()}
    patch = "visual.patch_embed.proj.weight"  # conv3d kept as (O, I, T, H, W); MLX wants (O, T, H, W, I)
    renamed[patch] = renamed[patch].transpose(0, 2, 3, 4, 1)
    mx.save_safetensors(str(dst), renamed, metadata={"format": "mlx", **meta})
    print(f"rewrote text_encoder (patch_embed transposed): {len(renamed)} tensors", flush=True)


def rewrite(src: Path, dst: Path, component: str, mflux_version: str, keep_vision: bool) -> None:
    meta = {"mflux_version": mflux_version, "quantization_level": LEVEL[component]}
    if keep_vision and component == "transformer":
        return rewrite_dequantized(src, dst, meta, keep_vision)
    if keep_vision and component == "text_encoder":
        return rewrite_text_encoder_edit(src, dst, meta)
    with src.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        base = 8 + size
        meta = {**header.pop("__metadata__", {}), **meta}
        kept, offset, seen = [], 0, set()
        for key, info in header.items():
            new = rename(component, key, keep_vision)
            if new is None:
                continue
            if new in seen:
                raise ValueError(f"duplicate tensor after rename: {new}")
            seen.add(new)
            length = info["data_offsets"][1] - info["data_offsets"][0]
            kept.append((new, info, length, offset))
            offset += length
        out_header = {"__metadata__": meta}
        for new, info, length, start in kept:
            out_header[new] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [start, start + length]}
        raw = json.dumps(out_header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        with dst.open("wb") as out:
            out.write(struct.pack("<Q", len(raw)) + raw)
            for _, info, length, _ in kept:
                f.seek(base + info["data_offsets"][0])
                remaining = length
                while remaining:
                    chunk = f.read(min(remaining, 64 * 1024 * 1024))
                    out.write(chunk)
                    remaining -= len(chunk)
    print(f"rewrote {component}: kept {len(kept)} of {len(header)} tensors", flush=True)


def convert(src_dir: Path, dst_dir: Path, mflux_version: str, keep_vision: bool) -> None:
    work = dst_dir.with_name(dst_dir.name + ".making")  # gets its real name only when it is complete
    shutil.rmtree(work, ignore_errors=True)
    for path in sorted(src_dir.rglob("*")):
        rel = path.relative_to(src_dir)
        if ".cache" in rel.parts or not path.is_file():
            continue
        target = work / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".safetensors":
            rewrite(path, target, rel.parts[0], mflux_version, keep_vision)
        elif rel.name == "model.safetensors.index.json":
            continue  # the index names the original tensors; mflux then reads the directory instead
        else:
            shutil.copy2(path, target)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    work.rename(dst_dir)
    print("done ->", dst_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--edit", action="store_true", help="build the edit checkpoint (keeps the vision tower)")
    parser.add_argument("--src", type=Path, default=DEFAULT_ROOT / "Qwen-Image-2.1-MLX-4bit")
    parser.add_argument("--dst-root", type=Path, default=DEFAULT_ROOT, help="folder that receives the converted checkpoint")
    parser.add_argument("--mflux-version", default="0.24.0", help="value written to the header (the pinned mflux)")
    args = parser.parse_args()
    suffix = "-mflux-edit" if args.edit else "-mflux"
    convert(args.src.expanduser(), args.dst_root.expanduser() / f"Qwen-Image-2.1-MLX-4bit{suffix}", args.mflux_version, args.edit)


if __name__ == "__main__":
    main()
