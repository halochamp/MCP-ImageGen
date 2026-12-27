"""Text over a picture, laid out by a ready template in a headless browser (Playwright). No model, no GPU, no network.

One template = one HTML file in text_templates/: its `about` block says what it is for and which fields it takes, the rest is
its layout; its `th` part has the names the web page shows. A field is an element with data-field; an element with data-if goes when that field is empty; every zone with
data-fit is made smaller until its text fits (lengths there are `calc(var(--s) * Nvmin)`); data-solid marks a panel that hides
the picture. A new file is a new template. When the caller names no position, the words go where they hide the least of the
people, animals and main objects that Apple Vision finds in the picture."""

from __future__ import annotations

import asyncio
import io
import json
import re
import time
import unicodedata
from pathlib import Path

from PIL import Image

import image_runtime
from image_runtime import ProgressReporter, _error, _report, _safe_unlink

TEMPLATE_DIR = Path(__file__).resolve().parent / "text_templates"
FONTS = {  # family: ((weight, file), ...)
    "Kanit": ((400, "Kanit-Regular"), (600, "Kanit-SemiBold"), (800, "Kanit-ExtraBold")),
    "Sarabun": ((400, "Sarabun-Regular"), (600, "Sarabun-SemiBold")),
    "Trirong": ((400, "Trirong-Regular"), (600, "Trirong-SemiBold")),
    "Itim": ((400, "Itim-Regular"),),
}
# Letters that read well on a picture, without Thai marks above and below. A template's `about` block may give its own `chars`.
MAX_CHARS = {"title": 40, "subtitle": 70, "label": 18, "detail": 90, "points": 45}
THAI_POINT_CHARS = 30  # Thai says the same in fewer letters: with 45 whole sentences came through as points
MAX_POINTS = 6
USER_MAX_CHARS = 600  # a person who sees the result decides alone; this only keeps a pasted book out
COLORS = {
    "yellow": "#ffd21f", "gold": "#e8c36a", "orange": "#ff8a1f", "red": "#e5322d", "pink": "#ff6fa3", "purple": "#8b5cf6",
    "blue": "#2f7df6", "green": "#22b26b", "white": "#ffffff", "black": "#111111",
}
SHORT_SIDE = 1080  # a smaller picture is enlarged to this, so that the letters are sharp
LONG_SIDE = 3000
SMALL_SCALE = 0.6  # below this the letters are too small for the template: the caller is asked to shorten the text
TIMEOUT_SECONDS = 60.0
ORIGIN = "http://text.local"
INSTALL_HINT = "In the MCP-imageGen folder run: .venv/bin/pip install playwright==1.60.0 && .venv/bin/python -m playwright install chromium"
_ABOUT = re.compile(r'<script type="application/json" id="about">(.*?)</script>', re.S)

_LAYOUT = """({fields, points, positions, subjects}) => {
  const value = name => name === 'points' ? (points.length ? points : '') : (fields[name] || '')
  document.querySelectorAll('[data-if]').forEach(el => { if (!value(el.dataset.if)) el.remove() })
  // *words* are the ones in the accent colour; everything is set as text, never as HTML
  const write = (el, text) => text.split(/(\\*[^*\\n]+\\*)/).forEach(part => {
    if (!/^\\*[^*\\n]+\\*$/.test(part)) return el.append(part)
    const mark = document.createElement('em'); mark.textContent = part.slice(1, -1); el.append(mark)
  })
  document.querySelectorAll('[data-field]').forEach(el => {
    const text = value(el.dataset.field)
    if (!text) return el.remove()
    if (el.dataset.field !== 'points') return write(el, text)
    points.forEach(point => { const li = document.createElement('li'); write(li, point); el.append(li) })
  })
  let tight = ''  // the fields of the zone with the smallest letters
  const fit = () => {
    let smallest = 9
    tight = ''
    for (const zone of document.querySelectorAll('[data-fit]')) {
      const inner = zone.firstElementChild
      if (!inner) continue
      let scale = Number(zone.dataset.fit) || 1, fits = false
      for (; scale >= 0.4; scale -= 0.02) {
        zone.style.setProperty('--s', scale)
        if (inner.scrollHeight <= zone.clientHeight + 1 && inner.scrollWidth <= zone.clientWidth + 1) { fits = true; break }
      }
      if (!fits) scale = 0
      if (scale < smallest) { smallest = scale; tight = [...zone.querySelectorAll('[data-field]')].map(el => el.dataset.field).join(' + ') }
    }
    return Math.min(smallest, 1)
  }
  // how much of the picture's subjects the words hide, 0 = nothing; `person` = the most hidden face or person
  const hidden = () => {
    const picture = document.querySelector('.picture').getBoundingClientRect()
    const rects = [...document.querySelectorAll('[data-solid]')].map(el => el.getBoundingClientRect())
    document.querySelectorAll('[data-field]').forEach(el => {
      const range = document.createRange(); range.selectNodeContents(el); rects.push(...range.getClientRects())
    })
    let cost = 0, person = 0
    for (const {box: [x, y, w, h], weight, human} of subjects) {
      const n = 12; let covered = 0
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const px = picture.width * (x + w * (i + .5) / n), py = picture.height * (y + h * (j + .5) / n)
        if (rects.some(r => px >= r.left && px <= r.right && py >= r.top && py <= r.bottom)) covered++
      }
      cost += weight * covered / (n * n)
      if (human) person = Math.max(person, covered / (n * n))
    }
    return {cost, person}
  }
  return document.fonts.ready.then(() => {
    let best = null
    const inner = [...document.querySelectorAll('[data-fit]')].filter(z => !z.closest('[data-solid]')).map(z => z.firstElementChild)
    const lay = (position, width) => {
      document.body.dataset.position = position
      for (const el of inner) {
        const side = getComputedStyle(el).textAlign
        el.style.maxWidth = width * 100 + '%'
        el.style.margin = side === 'center' ? '0 auto' : side === 'right' ? '0 0 0 auto' : '0'
      }
      return fit()
    }
    // a narrower column (more lines, or smaller letters) is tried only where the words hide something
    for (const width of [1, 0.8, 0.64]) {
      for (const position of positions) {
        const scale = lay(position, width), now = {position, width, scale, ...hidden()}
        // the first layout is the template's own: another one must hide clearly less, and stay readable
        if (!best || (scale > 0 && (best.scale <= 0 || (now.cost < best.cost - 0.1 && scale >= 0.6 * best.scale)))) best = now
      }
      if (best.scale > 0 && best.cost <= 0.1) break
    }
    lay(best.position, best.width)
    best.tight = tight
    return {...best, height: Math.ceil(document.querySelector('main').getBoundingClientRect().height)}
  })
}"""


def load_templates() -> dict[str, dict[str, object]]:
    """{name: about block + html}, in the order the agent should read them."""

    templates: dict[str, dict[str, object]] = {}
    for path in sorted(TEMPLATE_DIR.glob("*.html")):
        html = path.read_text(encoding="utf-8")
        found = _ABOUT.search(html)
        if found is None:
            raise ValueError(f"{path.name} has no about block")
        templates[path.stem] = {**json.loads(found.group(1)), "html": html.replace(found.group(0), "")}
    return dict(sorted(templates.items(), key=lambda item: item[1].get("order", 99)))


TEMPLATES = load_templates()


def template_guide() -> str:
    """One line per template for the agent."""

    lines = []
    for name, about in TEMPLATES.items():
        fields = "; ".join(f"{field} = {meaning}" for field, meaning in about["fields"].items())
        positions = f" position: {', '.join(about['positions'])}." if len(about["positions"]) > 1 else ""
        lines.append(f"- {name}: {about['use']} Fields: {fields}.{positions}")
    return "\n".join(lines)


SHORTEN = (
    "Do not cut the same sentences into pieces: say the point of each in a few new words of your own, as on a sign, and call add_text again "
    "(tell the user that you shortened the text)."
)


def _letters(text: str) -> int:
    """Length as the eye sees it: Thai vowels and tone marks above and below a letter take no room on the line."""

    return sum(1 for letter in text if letter != "*" and not unicodedata.combining(letter) and unicodedata.category(letter) != "Mn")


def _pair_stars(text: str) -> str:
    """A * without its partner colours the rest of its line, instead of being printed (live 2026-12-27: "ใน*ถ้ำ?")."""

    return "\n".join(line + "*" if line.count("*") % 2 else line for line in text.split("\n")).replace("**", "")


def field_limits(template: str) -> dict[str, int]:
    return {**MAX_CHARS, **TEMPLATES[template].get("chars", {})}  # type: ignore[dict-item]


def validate_text(
    template: object, fields: dict[str, object], points: object, position: object, color: object, *, by_user: bool = False
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    """(clean request, None) or (None, error). A field the template does not show is an error, never dropped in silence.

    `by_user`: a person chose the words and sees the picture, so the lengths that read well are not enforced."""

    def bad(message: str):
        return None, _error("validation_error", message)

    about = TEMPLATES.get(template) if isinstance(template, str) else None
    if about is None:
        return bad(f"template must be one of: {', '.join(TEMPLATES)}.")
    allowed = about["fields"]
    clean: dict[str, str] = {}
    for name, value in fields.items():
        if value is None or value == "":
            continue
        if not isinstance(value, str):
            return bad(f"{name} must be text.")
        text = _pair_stars(re.sub(r"[^\S\n]+", " ", value.replace("\r", "").replace("\\n", "\n")).strip())
        if not text:
            continue
        if name not in allowed:
            return bad(f"template {template} has no {name}; it takes: {', '.join(allowed)}.")
        clean[name] = text
    if "title" not in clean:
        return bad("title is required: the main words to write on the picture.")
    if points is None or points == []:
        rows: list[str] = []
    elif not isinstance(points, list) or not all(isinstance(point, str) and point.strip() for point in points):
        return bad("points must be a list of texts.")
    elif "points" not in allowed:
        return bad(f"template {template} has no points; it takes: {', '.join(allowed)}.")
    elif len(points) > MAX_POINTS:
        return bad(f"points has {len(points)} texts, at most {MAX_POINTS}: keep the ones that matter most, or join two.")
    else:
        rows = [_pair_stars(" ".join(point.split())) for point in points]
    limits = field_limits(template)
    if by_user:
        limits = dict.fromkeys(limits, USER_MAX_CHARS)
    long = [f"{name} {_letters(text)} letters (at most {limits[name]})" for name, text in clean.items() if _letters(text) > limits[name]]
    if not by_user and any("\u0e00" <= letter <= "\u0e7f" for row in rows for letter in row):
        limits["points"] = min(limits["points"], THAI_POINT_CHARS)
    long += [f"point {number} {_letters(row)} letters (at most {limits['points']})" for number, row in enumerate(rows, 1) if _letters(row) > limits["points"]]
    if long:
        return bad(f"Too long for template {template}: {'; '.join(long)}. {SHORTEN}")
    positions = about["positions"]
    if position not in (None, "", *positions):
        return bad(f"position for template {template} must be one of: {', '.join(positions)}.")
    if color in (None, ""):
        color = about["color"]
    accent = COLORS.get(color.lower(), color) if isinstance(color, str) else ""
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", accent):
        return bad(f"color must be one of {', '.join(COLORS)}, or #RRGGBB.")
    return {"template": template, "fields": clean, "points": rows, "positions": [position] if position else positions, "accent": accent}, None


def _on_accent(accent: str) -> str:
    """Black or white letters, whichever reads better on the accent colour."""

    red, green, blue = (int(accent[index:index + 2], 16) for index in (1, 3, 5))
    return "#111111" if 0.299 * red + 0.587 * green + 0.114 * blue > 150 else "#ffffff"


def output_size(width: int, height: int) -> tuple[int, int]:
    scale = max(1.0, SHORT_SIDE / min(width, height))
    scale = min(scale, LONG_SIDE / max(width, height))
    return round(width * scale), round(height * scale)


def find_subjects(picture: Image.Image) -> list[dict[str, object]]:
    """Faces, people, animals and the main objects as {box: x y w h in 0-1 from the top left, weight, human}; [] when Apple
    Vision is not there, and the template's own position is used."""

    try:
        import Vision
        from Foundation import NSData

        small = picture.copy()
        small.thumbnail((1024, 1024))
        buffer = io.BytesIO()
        small.save(buffer, format="PNG", compress_level=1)
        data = buffer.getvalue()
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(data, len(data)), None)
        requests = [
            (Vision.VNDetectFaceRectanglesRequest.alloc().init(), 6, True),
            (Vision.VNDetectHumanRectanglesRequest.alloc().init(), 2, True),
            (Vision.VNRecognizeAnimalsRequest.alloc().init(), 2, False),
            (Vision.VNGenerateObjectnessBasedSaliencyImageRequest.alloc().init(), 1, False),
        ]
        requests[1][0].setUpperBodyOnly_(False)
        handler.performRequests_error_([request for request, _, _ in requests], None)
        subjects = []
        for request, weight, human in requests:
            for found in request.results() or []:
                for item in (found.salientObjects() or [] if hasattr(found, "salientObjects") else [found]):
                    box = item.boundingBox()
                    x, y, w, h = box.origin.x, 1 - box.origin.y - box.size.height, box.size.width, box.size.height
                    subjects.append({"box": [x, y, w, h], "weight": weight, "human": human})
        return subjects
    except Exception:
        return []


def _too_long(request: dict[str, object], scale: float, tight: str) -> dict[str, object]:
    """The caller is a language model: it can shorten a text without losing the point, a program cannot."""

    fields: dict[str, str] = {**request["fields"], "points": " ".join(request["points"])}  # type: ignore[arg-type,dict-item]
    now = sum(_letters(fields.get(name, "")) for name in tight.split(" + "))
    room = max(8, round(now * (scale / (SMALL_SCALE + 0.1)) ** 2 / 5) * 5)
    return _error(
        "validation_error",
        f"Too long for template {request['template']} on this picture: {tight} together have {now} letters, there is room for about "
        f"{room}. {SHORTEN}",
    )


def _page(request: dict[str, object], width: int, height: int) -> str:
    faces = "".join(
        f"@font-face{{font-family:{family};font-weight:{weight};src:url({ORIGIN}/fonts/{name}.ttf)}}"
        for family, files in FONTS.items() for weight, name in files
    )
    return f"""<!DOCTYPE html><html lang="th"><head><meta charset="utf-8"><style>{faces}
*{{box-sizing:border-box;margin:0;padding:0}}
:root{{--accent:{request['accent']};--on-accent:{_on_accent(str(request['accent']))};--w:{width}px;--h:{height}px}}
html,body{{width:var(--w);background:#000;overflow:hidden}}
main{{position:relative;width:var(--w);min-height:var(--h);overflow:hidden;color:#fff;font-family:Kanit,sans-serif;line-height:1.3}}
.picture{{display:block;width:var(--w);height:var(--h)}}
.over{{position:absolute;inset:0;height:var(--h)}}
em{{font-style:normal;color:var(--accent)}}
[data-field]{{white-space:pre-line;text-wrap:balance}}
li{{white-space:normal}}
</style></head><body>{TEMPLATES[str(request['template'])]['html'].replace('{{picture}}', ORIGIN + '/picture.png')}</body></html>"""


async def _draw(request: dict[str, object], picture: Image.Image) -> tuple[bytes, dict[str, object]]:
    from playwright.async_api import async_playwright

    width, height = picture.size
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG", compress_level=1)
    html = _page(request, width, height)
    subjects = await asyncio.to_thread(find_subjects, picture)

    async def serve(route) -> None:  # the page gets the picture and the fonts; nothing else leaves this program
        url = route.request.url
        name = url.removeprefix(f"{ORIGIN}/fonts/").removesuffix(".ttf")
        if url == f"{ORIGIN}/":
            await route.fulfill(body=html, content_type="text/html; charset=utf-8")
        elif url == f"{ORIGIN}/picture.png":
            await route.fulfill(body=buffer.getvalue(), content_type="image/png")
        elif any(name == file for files in FONTS.values() for _, file in files):
            await route.fulfill(body=(TEMPLATE_DIR / "fonts" / f"{name}.ttf").read_bytes(), content_type="font/ttf")
        else:
            await route.abort()

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True, args=["--disable-gpu", "--force-color-profile=srgb"])
        try:
            page = await browser.new_page(viewport={"width": width, "height": height})
            await page.route("**/*", serve)
            await page.goto(f"{ORIGIN}/", wait_until="load")
            laid_out = await page.evaluate(_LAYOUT, {**{key: request[key] for key in ("fields", "points", "positions")}, "subjects": subjects})
            total = max(height, laid_out["height"])
            if total != height:  # a template with a band below the picture; vmin must not change, so the clip grows, not the window
                shot = await page.locator("main").screenshot(type="png")
            else:
                shot = await page.screenshot(type="png")
            return shot, laid_out
        finally:
            await browser.close()


async def compose(
    image_path: object,
    template: object,
    fields: dict[str, object],
    points: object,
    position: object,
    color: object,
    *,
    by_user: bool = False,
    timeout_seconds: float = TIMEOUT_SECONDS,
    progress: ProgressReporter | None = None,
) -> tuple[bytes, dict[str, object], dict[str, object] | None]:
    """(PNG with the text, its layout, None) or (b"", {}, error). Nothing is stored."""

    request, error = validate_text(template, fields, points, position, color, by_user=by_user)
    if request is None:
        return b"", {}, error or _error("validation_error", "invalid text request.")
    if not isinstance(image_path, str) or not image_path.strip():
        return b"", {}, _error("validation_error", "image_path must be the absolute path of a picture.")
    picture, error = await asyncio.to_thread(image_runtime.open_picture, image_path.strip())
    if picture is None:
        return b"", {}, error or _error("validation_error", "the picture could not be read as an image.")
    size = output_size(*picture.size)
    if size != picture.size:
        picture = await asyncio.to_thread(picture.resize, size, Image.Resampling.LANCZOS)
    await _report(progress, 30, "กำลังวางข้อความบนภาพ")
    try:
        data, laid_out = await asyncio.wait_for(_draw(request, picture), timeout_seconds)
    except ImportError:
        return b"", {}, _error("dependency_error", f"Playwright is not installed. {INSTALL_HINT}")
    except (asyncio.TimeoutError, TimeoutError):
        return b"", {}, _error("timeout", f"Writing the text took longer than {timeout_seconds:.0f} seconds.")
    except Exception as exc:
        if "Executable doesn't exist" in str(exc):
            return b"", {}, _error("dependency_error", f"The browser of Playwright is not installed. {INSTALL_HINT}")
        return b"", {}, _error("worker_error", f"The text could not be drawn: {type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
    scale = float(laid_out["scale"])  # type: ignore[arg-type]
    laid_out["small"] = scale < SMALL_SCALE
    laid_out["covers_person"] = float(laid_out["person"]) > 0.3  # type: ignore[arg-type]
    if scale <= 0 or (laid_out["small"] and not by_user):
        return b"", {}, {**_too_long(request, scale if scale > 0 else 0.35, str(laid_out["tight"])), "too_long": True}
    return data, laid_out, None


async def add_text(
    image_path: str,
    template: str,
    title: str,
    subtitle: str | None = None,
    label: str | None = None,
    detail: str | None = None,
    points: list[str] | None = None,
    position: str | None = None,
    color: str | None = None,
    *,
    by_user: bool = False,
    timeout_seconds: float = TIMEOUT_SECONDS,
    progress: ProgressReporter | None = None,
) -> dict[str, object]:
    """Write text over the picture at `image_path` with a template; the result is a new PNG."""

    started = time.monotonic()
    fields: dict[str, object] = {"title": title, "subtitle": subtitle, "label": label, "detail": detail}
    data, laid_out, error = await compose(
        image_path, template, fields, points, position, color, by_user=by_user, timeout_seconds=timeout_seconds, progress=progress
    )
    if error is not None:
        return error
    output_path: Path | None = None
    try:
        image_runtime.cleanup_generated_files()
        output_path = image_runtime.allocate_output_path()
        output_path.write_bytes(data)
        with Image.open(output_path) as drawn:
            width, height = drawn.size
    except (OSError, RuntimeError):
        if output_path is not None:
            _safe_unlink(output_path)
        return _error("worker_error", "Could not save the picture with the text.")
    chosen = {**fields, "template": template, "points": points, "position": position, "color": color}
    image_runtime.store_record(output_path, {
        "text": {name: value for name, value in chosen.items() if value}, "original_path": str(Path(image_path.strip()).expanduser().resolve()),
    })
    await _report(progress, 100, "ภาพพร้อมแล้ว")
    result: dict[str, object] = {
        "ok": True,
        "status": "completed",
        "output_path": str(output_path),
        "next_action": image_runtime.SEND_FILE_HINT.format(path=output_path) + (
            f" To change the words, their place or their colour later: add_text again with image_path={image_path.strip()}, never "
            "edit_image; in the text only words between *asterisks* take the accent colour."
        ),
        "mime_type": "image/png",
        "width": width,
        "height": height,
        "template": template,
        "position": laid_out["position"],
        "original_path": image_path.strip(),
        "wall_time_seconds": round(time.monotonic() - started, 2),
    }
    if laid_out["covers_person"]:
        others = [name for name in TEMPLATES[template]["positions"] if name != laid_out["position"]]  # type: ignore[attr-defined]
        result["note"] = (
            "The words cover a person in the picture. "
            + (f"Another position ({', '.join(others)}) or template" if position and others else "Another template")
            + " may be better; caption puts them below the picture."
        )
    return result
