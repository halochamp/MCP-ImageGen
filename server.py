#!/usr/bin/env python3
"""MCP stdio entry point for the local Qwen Image 2.1 generator and editor."""

from __future__ import annotations

from mcp.server.fastmcp import Context, FastMCP

import image_runtime


PROMPT_GUIDE = (
    "Prompt guide: write the prompt in English (for Thai requests, keep the intent "
    "but translate every visual detail) as 1-3 plain sentences in this order: "
    "subject with its details, setting, camera/lens, light/mood, style. Example: "
    "'A fair-skinned East Asian woman with long dark hair, white linen shirt, "
    "sitting at a wooden table in a bright cafe. Medium shot at eye level, 85mm "
    "portrait lens, shallow depth of field. Soft natural window light, warm tones. "
    "Photorealistic photograph.' Use \"photorealistic photograph\" unless the "
    "user asks for another style (illustration, watercolor, 3D). Do not write "
    "tag lists such as 'masterpiece, best quality, 8k': they add nothing and make "
    "people look over-retouched. Stay under about 300 tokens (hard limit 512). "
    "Prefer ONE clear subject. When a person appears keep every descriptor from the "
    "request (ethnicity, age, hair, outfit); the model draws Western faces unless "
    "told, so write 'East Asian' (or 'Thai') when the request gives no ethnicity. "
    "Text that must appear in the picture works when you quote it exactly and say "
    "where it is written (e.g. a chalkboard sign that reads \"HAPPY BEAN COFFEE\"); "
    "a bare 'sign that says X' often adds extra gibberish lines. Thai text is not "
    "verified. Choose aspect_ratio from 1:1 (default), 4:3, 16:9 or 9:16 only when "
    "the request asks or implies it (wallpaper/banner -> 16:9, phone/portrait "
    "poster -> 9:16); leave it out for 1:1. Keep steps at the default 25 (fewer "
    "steps give under-converged images). The same prompt, aspect_ratio, steps and "
    "seed reproduce the same image. One call renders ONE image and takes about 3 "
    "minutes (the server reports progress while it works); ask for another seed "
    "only if the user wants another candidate. Call generate_image one at a time."
)

EDIT_GUIDE = (
    "Edit guide: edit_image changes an EXISTING picture by instruction; use it for "
    "'change the shirt to red', 'put her in a red jacket', 'remove the vase/person' "
    "and similar, and generate_image for a new picture. image_path is the absolute "
    "path of the picture: the file the user attached, or the output_path of an "
    "earlier generate_image/edit_image result (edits can be chained). Write the "
    "prompt in English as a direct instruction that describes ONLY the change and "
    "ends with what must stay: 'Change the shirt to red. Keep everything else "
    "unchanged.' / 'Change the clothes to a red raincoat. Keep the face, "
    "hair, pose and background unchanged.' / 'Remove the vase from the table and "
    "fill the area naturally with the table and background. Keep everything else "
    "unchanged.' For people keep their face, ethnicity and pose unless the user "
    "asks to change them. Name the object clearly (position or colour helps: 'the "
    "man on the left', 'the blue vase'); one change per call works best. The "
    "result is a NEW file of about 768 px (the original is untouched) and takes "
    "about 3-4 minutes; the server reports progress while it works. Call "
    "edit_image one at a time, and never together with generate_image."
)

mcp = FastMCP(
    "MCP-imageGen",
    instructions=(
        "Local-only text-to-image generation and editing with Qwen Image 2.1 "
        "(4-bit, low-RAM, about 7 GB). Use generate_image for a new picture and "
        "edit_image to change an existing one; the server owns model and output "
        "paths. After a successful call, call the send_file tool with the returned "
        "output_path so the user receives the image in the chat. "
        + PROMPT_GUIDE
        + " "
        + EDIT_GUIDE
    ),
)


@mcp.tool(
    description=(
        "Generate one PNG from a prompt (about 3 minutes; progress is reported). "
        "The server fixes the model, output directory, guidance and negative "
        "prompt; the result carries output_path and a next_action to follow. "
        + PROMPT_GUIDE
    )
)
async def generate_image(
    prompt: str,
    aspect_ratio: str = image_runtime.DEFAULT_ASPECT_RATIO,
    steps: int = image_runtime.DEFAULT_STEPS,
    seed: int | None = None,
    ctx: Context = None,  # type: ignore[assignment]
) -> dict[str, object]:
    """Generate one local PNG from an English or multilingual prompt.

    aspect_ratio is one of 1:1 (default, 1024x1024), 4:3 (1152x864), 16:9
    (1280x720) or 9:16 (720x1280). The model snapshot, runtime policy, output
    directory, offline behavior and guidance are fixed by the server. The seed is
    returned when the server chooses one.
    """

    async def report(progress: float, message: str) -> None:
        if ctx is not None:
            try:
                await ctx.report_progress(progress, 100, message)
            except Exception:
                # Progress is advisory; a disconnected client must not turn a
                # completed local generation into an unhandled server error.
                pass

    return await image_runtime.generate_image(
        prompt,
        aspect_ratio=aspect_ratio,
        steps=steps,
        seed=seed,
        progress=report,
    )


@mcp.tool(
    description=(
        "Edit an existing picture by instruction and return a new PNG (about 3-4 "
        "minutes; progress is reported). The server fixes the model, output "
        "directory, guidance and negative prompt; the result carries output_path "
        "and a next_action to follow. " + EDIT_GUIDE
    )
)
async def edit_image(
    prompt: str,
    image_path: str,
    steps: int = image_runtime.DEFAULT_STEPS,
    seed: int | None = None,
    ctx: Context = None,  # type: ignore[assignment]
) -> dict[str, object]:
    """Edit the picture at `image_path` as the English instruction `prompt`.

    The picture is read-only: the edit is written to a new file under the server's
    output directory at about 768 px (aspect ratio kept). The model snapshot,
    runtime policy, offline behavior and guidance are fixed by the server. The seed
    is returned when the server chooses one.
    """

    async def report(progress: float, message: str) -> None:
        if ctx is not None:
            try:
                await ctx.report_progress(progress, 100, message)
            except Exception:
                pass

    return await image_runtime.edit_image(
        prompt,
        image_path,
        steps=steps,
        seed=seed,
        progress=report,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
