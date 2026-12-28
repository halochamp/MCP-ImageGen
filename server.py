#!/usr/bin/env python3
"""MCP stdio entry point for the local Qwen Image 2.1 generator and editor."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from mcp.server.fastmcp import Context, FastMCP
from pydantic import WithJsonSchema

import image_runtime
import free_design
import text_overlay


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
    "verified: for a title, caption, price, quote, greeting or any Thai words ON the picture, do not ask for them in the "
    "prompt, make the picture with calm empty space where the words go, then call add_text with its output_path. Choose aspect_ratio from 1:1 (default), 4:3, 16:9 or 9:16 only when "
    "the request asks or implies it (wallpaper/banner -> 16:9, phone/portrait "
    "poster -> 9:16); leave it out for 1:1. Leave steps out "
    "(quick has its own; the other qualities use 25). The same prompt, aspect_ratio, steps and "
    "seed reproduce the same image. By default one call renders ONE quick image in "
    "about half a minute (the server reports progress while it works). When the user "
    "asks for several pictures, send them in ONE call and the server queues them and "
    "renders them one after another (about half a minute each), then "
    "returns them all in images[] with one send_file instruction for every path: "
    "DIFFERENT pictures (\"a cat, a dog, a bird\") -> prompts=[\"<prompt 1>\", "
    "\"<prompt 2>\", ...] (1-5 prompts, each written by this guide, all the same "
    "aspect_ratio; leave out prompt and count); several VARIATIONS of one idea "
    "(\"4 options\") -> prompt + count=N (1-5, consecutive seeds). Never more than 5, "
    "never send count for a single picture, and do not loop generate_image yourself "
    "to make several. Call generate_image one at a time."
)

QUALITY_GUIDE = (
    "quality: leave it out for a quick picture (the default, about half a minute, full size). \"high\" (about 5-6 minutes, a "
    "larger picture with more detail) when the user asks for the best quality, a large picture or a print (Thai: คุณภาพสูง, "
    "สวยที่สุด, ละเอียด, งานจริง). \"standard\" (about 2-3 minutes) only when the user asks for the standard one. It holds for "
    "every picture of the call. continue_from = the path of an earlier picture (its output_path) finishes THAT picture in "
    "high quality: the same scene and people, larger and finer, about 2 minutes. Use it, with no other field, when the user "
    "likes a picture and wants it properly (Thai: เอาภาพนี้ต่อแบบคุณภาพสูง, ภาพที่ 2 ดี ทำแบบดีๆ ให้หน่อย). Several chosen pictures: ONE "
    "call with a list of 1-5 paths; they render one after another. Only for a picture not made here send prompt too, "
    "describing it."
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
    "about half a minute; the server reports progress while it works. Call "
    "edit_image one at a time, and never together with generate_image. "
    "quality: leave it out (quick), or \"high\" (about 7 minutes, about 1024 px) when they ask for the best quality, or "
    "\"standard\" (about 4 minutes) when they ask for the standard one."
)

REFERENCE_GUIDE = (
    "Reference mode: generate_image with reference_image=<absolute path of ONE picture> makes a NEW picture that keeps the "
    "person (or subject) of that picture: use it for 'the same woman on a beach', 'make this character a knight', 'another "
    "photo of him in a suit'. reference_image is exactly ONE absolute file path (the file the user attached, or the "
    "output_path of an earlier call), never a list: a second picture is refused because every extra picture adds memory. "
    "Write the prompt in English as a description of the NEW picture that begins by linking the identity and ends with what "
    "must stay: 'The same woman as in the reference image, now standing on a beach at sunset in a white sundress. Keep her "
    "face, hair, skin tone and age identical. Photorealistic photograph.' aspect_ratio sets the shape (about 768 px of "
    "area: 1:1 768x768, 4:3 896x672, 16:9 1024x576, 9:16 576x1024). Reference mode renders ONE picture per call and does not "
    "accept count or prompts (call again for another picture, one at a time); it takes about half a minute. The likeness is "
    "close but not guaranteed (there is no face-recognition model): if the face drifts, call again with another seed. To "
    "change the reference picture itself (the clothes, remove an object) use edit_image instead."
)

def _thai_words_error(*prompts: object) -> dict[str, object] | None:
    """The model misspells Thai, so an agent's prompt with Thai letters is sent back before half a minute is spent on it."""

    if not any(isinstance(prompt, str) and re.search(r"[\u0e00-\u0e7f]", prompt) for prompt in prompts):
        return None
    return image_runtime._error(
        "validation_error",
        "The prompt has Thai letters. This model misspells Thai: write the prompt in English and without the Thai words "
        "(leave calm empty space where they go), then call add_text to write them on the picture, spelled exactly.",
    )


TEXT_GUIDE = (
    "Text guide: add_text writes words over ANY existing picture with a ready design: a picture made here (its output_path), "
    "the file the user attached, or a file on this computer. Use it for a cover, poster, thumbnail, caption, quote, price, "
    "greeting (Thai: ใส่ข้อความ, เขียนข้อความทับภาพ, ทำปก, ทำโปสเตอร์, ทำการ์ด). When the user wants a NEW picture with words: "
    "generate_image first (no words in the prompt, calm empty space where they go), then add_text. LOOK at the picture before you call add_text: find the faces, the main subject and the calm empty space. Choose the template by what the user wants "
    "and by where that space is, and position = the side with the space. Pick ONE template and give "
    "only the fields it lists. When the user gives the exact words, use them, spelled exactly. When the user leaves the words, the "
    "template or the colour open, decide yourself and do not ask back: write a short, catching text in the user's language from the "
    "request and from what the picture shows; never invent dates, places, prices, names or contacts (leave that field out). "
    "A long text is not pasted in and not cut into pieces: say its point in a few new words, as on a sign. Good lengths: title about 30 characters, subtitle and "
    "detail about 60, label 15, a point 25. \\n starts a new line; *words* between asterisks get the accent colour. A place the user names goes "
    "before your own choice; without position the server takes the side that hides the least. If the result has a note about "
    "covered people, try the other position or template. color is the accent: "
    + ", ".join(text_overlay.COLORS)
    + ", or #RRGGBB; leave it out when the user names none. The original picture is never changed: to correct the "
    "words call add_text again with the ORIGINAL picture, not with the result. Takes about a second.\nTemplates:\n"
    + text_overlay.template_guide()
)

mcp = FastMCP(
    "MCP-imageGen",
    instructions=(
        "Local-only text-to-image generation and editing with Qwen Image 2.1 "
        "(4-bit, low-RAM, about 7 GB). Use generate_image for a new picture, "
        "edit_image to change an existing one, add_text to write words over one and design_image to draw your own layout; the server owns model and output "
        "paths. After a successful call, call the send_file tool with the returned "
        "output_path so the user receives the image in the chat. "
        + PROMPT_GUIDE
        + " "
        + QUALITY_GUIDE
        + " "
        + EDIT_GUIDE
        + " "
        + REFERENCE_GUIDE
        + " "
        + TEXT_GUIDE
        + " "
        + free_design.GUIDE
    ),
)


@mcp.tool(
    description=(
        "Generate a PNG from a prompt (about half a minute per image; progress is "
        "reported). One prompt renders one image; prompt + count=2..5 queues that "
        "many variations; prompts=[...] (1-5 different prompts, same size) queues one "
        "picture per prompt. Queued images render one after another and all come back "
        "in one result. The server fixes the model, "
        "output directory, guidance and negative prompt; the result carries "
        "output_path (every path in images[] when count > 1) and a next_action to "
        "follow. With reference_image (ONE picture path) it makes ONE new picture of "
        "the same person/subject (no count/prompts). "
        + PROMPT_GUIDE
        + " "
        + QUALITY_GUIDE
        + " "
        + REFERENCE_GUIDE
    )
)
async def generate_image(
    prompt: str | None = None,
    aspect_ratio: str | None = None,
    steps: int = image_runtime.DEFAULT_STEPS,
    seed: int | None = None,
    count: int = image_runtime.DEFAULT_COUNT,
    prompts: list[str] | None = None,
    reference_image: str | None = None,
    continue_from: str | list[str] | None = None,
    quality: Literal["quick", "standard", "high"] = "quick",
    ctx: Context = None,  # type: ignore[assignment]
) -> dict[str, object]:
    """Generate one local PNG, `count` (1-5) variations of `prompt`, or one PNG per entry of `prompts`.

    `reference_image` (the absolute path of ONE picture) switches to reference mode: one new picture of the same
    person/subject in the scene `prompt` describes, at about 768 px of area in `aspect_ratio` (standard 512, high 1024); count and prompts are
    refused with it.

    `continue_from` (the absolute path of an earlier picture, or a list of 1-5) finishes each picture in high quality:
    same scene, high size, one after another. Everything else can be left out for pictures this server made; count,
    prompts and reference_image are refused, and with several pictures prompt and seed too.

    quality is "quick" (default, 4 fixed steps), "standard" (25 steps, same size) or "high"
    (1328x1328, 1472x1104, 1664x928 or 928x1664, no step cache).
    aspect_ratio is one of 1:1 (default, 1024x1024), 4:3 (1152x864), 16:9
    (1280x720) or 9:16 (720x1280). The model snapshot, runtime policy, output
    directory, offline behavior and guidance are fixed by the server. The seed is
    returned when the server chooses one. With count > 1 image i uses seed + i, the
    images render one after another, and the result lists them all in `images`
    (a failure part-way returns the finished ones with status "partial"). `prompts`
    (1-5 strings, used instead of `prompt`/`count`) makes one picture per prompt; all
    pictures share aspect_ratio and steps, and every prompt is checked before any
    image starts.
    """

    async def report(progress: float, message: str) -> None:
        if ctx is not None:
            try:
                await ctx.report_progress(progress, 100, message)
            except Exception:
                # Progress is advisory; a disconnected client must not turn a
                # completed local generation into an unhandled server error.
                pass

    # Every finished image is announced on its own `file-ready:` line so a host can hand the
    # picture to the user at once (one at a time, like the web UI), whether it came from a
    # queue or from one of several calls an agent made in parallel (those calls only return
    # together, so without the line the user would get all pictures at the very end).
    queue = continue_from if isinstance(continue_from, list) else prompts
    total = len(dict.fromkeys(queue)) if queue is continue_from and queue else len(queue) if isinstance(queue, list) else count
    if not isinstance(total, int) or isinstance(total, bool) or total < 1:
        total = 1
    finished = 0

    async def announce(result: dict[str, object]) -> None:
        nonlocal finished
        finished += 1
        label = f"ภาพที่ {finished}/{total} เสร็จแล้ว" if total > 1 else "ภาพเสร็จแล้ว"
        await report(
            finished / total * 100,
            f"{label}\n{image_runtime.FILE_READY_PREFIX}{result['output_path']}",
        )

    if (refused := _thai_words_error(prompt, *(prompts or []))) is not None:
        return refused
    return await image_runtime.generate_image(
        prompt,
        aspect_ratio=aspect_ratio or image_runtime.shape_in_prompt(prompt, *(prompts or [])),
        steps=steps,
        seed=seed,
        count=count,
        prompts=prompts,
        reference_image=reference_image,
        continue_from=continue_from,
        quality=quality,
        progress=report,
        on_image=announce,
    )


@mcp.tool(
    description=(
        "Edit an existing picture by instruction and return a new PNG (about half a "
        "minute; progress is reported). The server fixes the model, output "
        "directory, guidance and negative prompt; the result carries output_path "
        "and a next_action to follow. " + EDIT_GUIDE
    )
)
async def edit_image(
    prompt: str,
    image_path: str,
    steps: int = image_runtime.DEFAULT_STEPS,
    seed: int | None = None,
    quality: Literal["quick", "standard", "high"] = "quick",
    ctx: Context = None,  # type: ignore[assignment]
) -> dict[str, object]:
    """Edit the picture at `image_path` as the English instruction `prompt`.

    The picture is read-only: the edit is written to a new file under the server's
    output directory at about 768 px (aspect ratio kept). The model snapshot,
    runtime policy, offline behavior and guidance are fixed by the server. The seed
    is returned when the server chooses one.

    A `quick` edit may slide the whole picture a little sideways. When everything else
    must stay exactly in place, use quality="standard" (2-4 minutes).
    """

    async def report(progress: float, message: str) -> None:
        if ctx is not None:
            try:
                await ctx.report_progress(progress, 100, message)
            except Exception:
                pass

    if (refused := _thai_words_error(prompt)) is not None:
        return refused
    return await image_runtime.edit_image(
        prompt,
        image_path,
        steps=steps,
        seed=seed,
        quality=quality,
        progress=report,
    )


@mcp.tool(
    description=(
        "Write text over an existing picture with a ready template and return a new PNG (about a second, no model). The "
        "result carries output_path and a next_action to follow. " + TEXT_GUIDE
    )
)
async def add_text(
    image_path: str,
    template: Literal[tuple(text_overlay.TEMPLATES)],  # type: ignore[valid-type]
    title: str,
    subtitle: str | None = None,
    label: str | None = None,
    detail: str | None = None,
    points: list[str] | None = None,
    position: str | None = None,
    color: str | None = None,
    ctx: Context = None,  # type: ignore[assignment]
) -> dict[str, object]:
    """Write `title` and the other fields of `template` over the picture at `image_path`.

    The picture is read-only: the result is a new file under the server's output directory. A field the template does not
    list is refused. The letters shrink until the text fits; text that is far too long is refused.
    """

    async def report(progress: float, message: str) -> None:
        if ctx is not None:
            try:
                await ctx.report_progress(progress, 100, message)
            except Exception:
                pass

    return await text_overlay.add_text(
        image_path, template, title, subtitle, label, detail, points, position, color, progress=report,
    )


# Checked in free_design, not by pydantic: its answer to a sentence in `changes` told the model nothing it could use (live 2026-12-27).
FindAndReplace = Annotated[Any, WithJsonSchema({"anyOf": [{"type": "object", "additionalProperties": {"type": "string"}}, {"type": "null"}]})]


@mcp.tool(
    description=(
        "Draw a picture that you design freely in HTML and CSS and return a new PNG (about a second, no model). The result carries "
        "output_path and a next_action to follow. " + free_design.GUIDE
    )
)
async def design_image(
    html: str | None = None,
    width: int | None = None,
    height: int | None = None,
    images: list[str] | None = None,
    change_of: str | None = None,
    changes: FindAndReplace = None,
    ctx: Context = None,  # type: ignore[assignment]
) -> dict[str, object]:
    """Draw `html` on a canvas of width x height, or repeat the earlier design `change_of` with `changes`.

    The pictures in `images` are read-only; the page has no network and runs no scripts.
    """

    async def report(progress: float, message: str) -> None:
        if ctx is not None:
            try:
                await ctx.report_progress(progress, 100, message)
            except Exception:
                pass

    return await free_design.design_image(html, width, height, images, change_of, changes, progress=report)


if __name__ == "__main__":
    mcp.run(transport="stdio")
