"""One offline page in Playwright's Chromium, shared by add_text and design_image.

The page gets only what this program serves from memory (its own HTML, the bundled fonts, the caller's pictures): every
other request is refused, and scripts in the page do not run. Playwright is imported late, so that the server starts
without it."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
from collections.abc import AsyncIterator, Mapping
from pathlib import Path

from image_runtime import _error

FONT_DIR = Path(__file__).resolve().parent / "text_templates" / "fonts"
FONTS = {  # family: ((weight, file), ...)
    "Kanit": ((400, "Kanit-Regular"), (600, "Kanit-SemiBold"), (800, "Kanit-ExtraBold")),
    "Sarabun": ((400, "Sarabun-Regular"), (600, "Sarabun-SemiBold")),
    "Trirong": ((400, "Trirong-Regular"), (600, "Trirong-SemiBold")),
    "Itim": ((400, "Itim-Regular"),),
    "Prompt": ((400, "Prompt-Regular"), (600, "Prompt-SemiBold"), (800, "Prompt-ExtraBold")),
    "Mitr": ((400, "Mitr-Regular"), (600, "Mitr-SemiBold")),
    "IBM Plex Sans Thai": ((400, "IBMPlexSansThai-Regular"), (600, "IBMPlexSansThai-SemiBold"), (700, "IBMPlexSansThai-Bold")),
    "Chakra Petch": ((400, "ChakraPetch-Regular"), (700, "ChakraPetch-Bold")),
    "Chonburi": ((400, "Chonburi-Regular"),),
    "Charm": ((400, "Charm-Regular"), (700, "Charm-Bold")),
}
ORIGIN = "http://text.local"
# The browser finds Thai words with a dictionary; in a word it does not know (ครีม่า) it can start a line with a vowel that belongs to
# the letter before. A word joiner there keeps the word together. Only at a real break: a joiner elsewhere spoils the search for words.
KEEP_WORDS = """() => {
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT), nodes = []
  for (let node; (node = walker.nextNode());) if (/[\\u0e30\\u0e32\\u0e33\\u0e45\\u0e46]/.test(node.data) && !node.parentElement.closest('style,script')) nodes.push(node)
  const range = document.createRange()
  const top = (node, i) => { range.setStart(node, i); range.setEnd(node, i + 1); const r = range.getClientRects(); return r.length ? r[0].top : null }
  let kept = 0
  for (const node of nodes) for (let turn = 0, i = 1; i < node.data.length && turn < 20; i++) {
    if (!/[\\u0e30\\u0e32\\u0e33\\u0e45\\u0e46]/.test(node.data[i]) || !/[\\u0e01-\\u0e4e]/.test(node.data[i - 1])) continue
    let before = i - 1
    while (before > 0 && /[\\u0e31\\u0e34-\\u0e3a\\u0e47-\\u0e4e]/.test(node.data[before])) before--
    const a = top(node, before), b = top(node, i)
    if (a === null || b === null || b - a < 5) continue
    node.data = node.data.slice(0, i) + '\\u2060' + node.data.slice(i)
    i++; turn++; kept++
  }
  return kept
}"""

INSTALL_HINT = "In the MCP-imageGen folder run: .venv/bin/pip install playwright==1.60.0 && .venv/bin/python -m playwright install chromium"
FONT_FACES = "".join(
    f"@font-face{{font-family:'{family}';font-weight:{weight};src:url({ORIGIN}/fonts/{name}.ttf)}}"
    for family, files in FONTS.items() for weight, name in files
)


async def _browser_program() -> str | None:
    """None = Playwright's own Chromium. MCP_IMAGEGEN_BROWSER_COMMAND (a JSON list) prints the program to use instead, for a
    program that brings its own way to a browser (it may download one, hence no short limit: the caller has one)."""
    command = os.environ.get("MCP_IMAGEGEN_BROWSER_COMMAND")
    if not command:
        return None
    process = await asyncio.create_subprocess_exec(*json.loads(command), stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await process.communicate()
    except BaseException:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        raise
    program = (out.decode(errors="replace").strip().splitlines() or [""])[-1]
    if process.returncode or not Path(program).is_file():
        raise RuntimeError((err.decode(errors="replace").strip().splitlines() or ["no browser was found"])[-1][:200])
    return program


@contextlib.asynccontextmanager
async def open_page(
    html: str, pictures: Mapping[str, tuple[bytes, str]], width: int, height: int, scale: float = 1.0
) -> AsyncIterator[tuple[object, list[str]]]:
    """(loaded page, addresses it asked for in vain). `pictures`: {name in the page: (bytes, content type)}."""

    from playwright.async_api import async_playwright

    refused: list[str] = []
    fonts = {name for files in FONTS.values() for _, name in files}

    async def serve(route) -> None:
        url = route.request.url
        name = url.removeprefix(f"{ORIGIN}/")
        if url == f"{ORIGIN}/":
            await route.fulfill(body=html, content_type="text/html; charset=utf-8")
        elif url.startswith(f"{ORIGIN}/") and name in pictures:
            body, kind = pictures[name]
            await route.fulfill(body=body, content_type=kind)
        elif name.removeprefix("fonts/").removesuffix(".ttf") in fonts:
            await route.fulfill(body=(FONT_DIR / f"{name.removeprefix('fonts/')}").read_bytes(), content_type="font/ttf")
        elif re.match(r"https?://fonts\.(googleapis|gstatic)\.com/", url):
            await route.abort()  # a font link out of habit (live 2026-12-27): the bundled family of that name, or the nearest one, is used
        else:
            refused.append(name if url.startswith(ORIGIN) else url)
            await route.abort()

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True, executable_path=await _browser_program(), args=["--disable-gpu", "--force-color-profile=srgb"])
        try:
            context = await browser.new_context(
                viewport={"width": width, "height": height}, device_scale_factor=scale, java_script_enabled=False
            )
            page = await context.new_page()
            await page.route("**/*", serve)
            await page.goto(f"{ORIGIN}/", wait_until="load")
            yield page, refused
        finally:
            await browser.close()


def drawing_error(exc: BaseException, timeout_seconds: float) -> dict[str, object]:
    if isinstance(exc, ImportError):
        return _error("dependency_error", f"Playwright is not installed. {INSTALL_HINT}")
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return _error("timeout", f"Drawing took longer than {timeout_seconds:.0f} seconds.")
    if "Executable doesn't exist" in str(exc):
        return _error("dependency_error", f"The browser of Playwright is not installed. {INSTALL_HINT}")
    return _error("worker_error", f"The picture could not be drawn: {type(exc).__name__}: {(str(exc).splitlines() or [''])[0][:200]}")
