"""design_image: a whole picture designed by the caller in HTML and CSS, drawn by Playwright. No template, no model, no network.

The caller writes a long text without seeing it, so faults are expected and most are put right here: slips in the HTML and
CSS (html_repair.py), fonts that are not here, letters too small or too pale to read, spaced Thai, a layout a little too
large. Text that is still cut off or lies on other text is refused with its place. `data-ok` on an element says that it
is meant that way. The HTML is kept (beside the picture in work/records/, a refused one as a draft), so that a correction
sends only the pieces that change."""

from __future__ import annotations

import asyncio
import io
import json
import math
import re
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

import image_runtime
from drawing_page import drawing_error, FONT_FACES, FONTS, KEEP_WORDS, open_page
from html_repair import repair
from image_runtime import ProgressReporter, _error, _report, _safe_unlink

MIN_SIDE, MAX_SIDE = 200, 3000
DEFAULT_SIDE = 1080
SHORT_SIDE = 1080  # a smaller canvas is drawn at a higher density, so that the letters are sharp
MAX_HTML = 60_000
MAX_IMAGES = 4
LEAST_LETTERS = 0.022  # of the short side: 24 px on 1080 (live 2026-12-27: Qwen4 set whole paragraphs in 13 px)
LEAST_CONTRAST = 3.0  # WCAG's limit for large text
SHRINK = (0.95, 0.9, 0.85)
SHRINK_CORRECTED = (*SHRINK, 0.8, 0.75, 0.7)  # a second try gets more help, so that the caller is not sent round in circles
KEPT_DRAFTS = 10
EMPTY_BAND = 0.22  # of the height; only on a page of at least FULL_PAGE texts or one narrow column of letters: a poster of few words may be empty on purpose
FULL_PAGE = 8
NARROW = 0.5  # of the width (live 2026-12-27: an invitation with its words in the middle third)
ENLARGE = (1.5, 1.4, 1.3, 1.2, 1.1)
TIMEOUT_SECONDS = 60.0

# A font that is not here would fall back to the plain one of the system: the nearest bundled one takes its place, and the caller is told.
_FONTS = """({known, body}) => {
  const swapped = {}
  const names = value => value.split(',').map(name => name.trim().replace(/^["']|["']$/g, ''))
  const plans = [...document.querySelectorAll('body, body *')].filter(el => !el.closest('style,script')).map(el => {
    const wanted = names(getComputedStyle(el).fontFamily), has = wanted.find(name => known.some(k => k.toLowerCase() === name.toLowerCase()))
    if (wanted[0] === has) return null
    const all = wanted.join(' ').toLowerCase()
    const near = has || (/mono|code|courier/.test(all) ? 'Chakra Petch' : /cursive|script|hand|comic/.test(all) ? 'Itim'
      : /(^|[^-])\\bserif|georgia|times|playfair|garamond/.test(all.replace(/sans[- ]serif/g, '')) ? 'Trirong' : body)
    if (!/^(sans-serif|serif|cursive|monospace|system-ui|ui-.*|-apple-system|inherit)$/.test(wanted[0])) swapped[wanted[0]] = near
    return [el, near]
  })
  plans.forEach(plan => { if (plan) plan[0].style.fontFamily = `'${plan[1]}'` })
  return swapped
}"""

# Thai marks come apart in spaced letters; letters under the smallest size cannot be read on a phone.
_READABLE = """({least}) => {
  let spaced = 0, raised = 0
  for (const el of document.querySelectorAll('body *')) {
    if (el.closest('style,script,svg,[data-ok]')) continue
    const own = [...el.childNodes].filter(n => n.nodeType === 3 && n.data.trim()).map(n => n.data).join('')
    if (!own) continue
    const style = getComputedStyle(el)
    if (/[\\u0e00-\\u0e7f]/.test(own) && parseFloat(style.letterSpacing)) { el.style.letterSpacing = '0'; spaced++ }
    if (parseFloat(style.fontSize) < least - .5) {
      const line = parseFloat(style.lineHeight) / parseFloat(style.fontSize)
      el.style.fontSize = least + 'px'
      if (line) el.style.lineHeight = Math.max(line, 1.3)
      raised++
    }
  }
  return {spaced, raised}
}"""

# The same layout on a canvas 1/z as large, shown at z: everything keeps its proportions and has more room (z > 1: is larger and fills it).
_SHRINK = """({width, height, z}) => {
  document.querySelectorAll('body, body *').forEach(el => {
    if (el === document.body || el.dataset.full || (el.offsetWidth >= width - 1 && el.offsetHeight >= height - 1)) {
      el.dataset.full = 1; el.style.width = width / z + 'px'; el.style.height = height / z + 'px'
    }
  })
  document.body.style.transformOrigin = '0 0'
  document.body.style.transform = z !== 1 ? `scale(${z})` : ''
}"""

_STRONGER = """colours => colours.forEach(([n, colour]) => {
  const el = window.textOwners[n]
  el.style.color = colour; el.style.opacity = 1
  if (el.closest('svg')) el.style.fill = colour
})"""

_MEASURE = """({width, height}) => document.fonts.ready.then(() => {
  (KEEP_WORDS)()
  const texts = [], owners = window.textOwners = []  // one element can own several texts (a <br> between them)
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
  for (let node; (node = walker.nextNode()) && texts.length < 400;) {
    const el = node.parentElement, words = node.data.trim()
    if (!words || !el || el.closest('style,script,title,noscript')) continue
    const style = getComputedStyle(el)
    if (style.visibility === 'hidden' || !el.getClientRects().length) continue
    const range = document.createRange(); range.selectNodeContents(node)
    const rects = [...range.getClientRects()].filter(r => r.width > 1 && r.height > 1)
    if (!rects.length) continue
    // what the canvas and every clipping parent leave of it
    let [left, top, right, bottom] = [0, 0, width, height]
    for (let up = el; up && up !== document.body && up !== document.documentElement; up = up.parentElement) {
      const s = getComputedStyle(up)
      if (s.overflowX === 'visible' && s.overflowY === 'visible') continue
      const r = up.getBoundingClientRect()
      left = Math.max(left, r.left); top = Math.max(top, r.top); right = Math.min(right, r.right); bottom = Math.min(bottom, r.bottom)
    }
    let all = 0, seen = 0
    const middles = []
    for (const r of rects) {
      // the middle of a line is where the letters are; the rest is room for marks above and below
      const m = {left: r.left, right: r.right, top: r.top + r.height * .27, bottom: r.bottom - r.height * .27}
      middles.push(m)
      all += (m.right - m.left) * (m.bottom - m.top)
      seen += Math.max(0, Math.min(m.right, right) - Math.max(m.left, left)) * Math.max(0, Math.min(m.bottom, bottom) - Math.max(m.top, top))
    }
    const ok = !!el.closest('[data-ok]')
    owners.push(el)
    texts.push({n: texts.length, line: [rects[0].left, rects[0].top, rects[0].right, rects[0].bottom], words: words.replace(/\\u2060/g, '').replace(/\\s+/g, ' ').slice(0, 40), middles, ok, seen: seen / all, end: Math.max(...rects.map(r => r.bottom)), side: Math.max(...rects.map(r => r.right))})
  }
  const cut = texts.filter(t => !t.ok && t.seen < .97).map(t => ({words: t.words, end: Math.round(t.end), side: Math.round(t.side)}))
  const over = []
  for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length && over.length < 6; j++) {
    const a = texts[i], b = texts[j]
    if (a.ok || b.ok) continue
    let common = 0
    for (const p of a.middles) for (const q of b.middles) {
      common += Math.max(0, Math.min(p.right, q.right) - Math.max(p.left, q.left)) * Math.max(0, Math.min(p.bottom, q.bottom) - Math.max(p.top, q.top))
    }
    const area = t => t.middles.reduce((sum, m) => sum + (m.right - m.left) * (m.bottom - m.top), 0)
    if (common > .12 * Math.min(area(a), area(b))) over.push([a.words, b.words])
  }
  const broken = [...document.images].filter(i => !i.naturalWidth).map(i => (i.getAttribute('src') || '(no src)').slice(0, 120))
  // the largest band without a letter, a picture or a drawn shape
  const parts = [...document.body.querySelectorAll('*')].filter(el => !el.closest('style,script') && (/^(img|svg|canvas)$/i.test(el.tagName)
    || (!el.children.length && !el.textContent.trim() && el.offsetHeight < height * .5 && getComputedStyle(el).backgroundColor !== 'rgba(0, 0, 0, 0)')
    || /url\\(/.test(getComputedStyle(el).backgroundImage))).map(el => el.getBoundingClientRect())
  const bands = [...texts.flatMap(t => t.middles), ...parts].map(r => [r.top, r.bottom]).sort((a, b) => a[0] - b[0])
  let gap = 0, last = 0
  for (const [top, bottom] of [...bands, [height, height]]) { gap = Math.max(gap, top - last); last = Math.max(last, bottom) }
  const all = [...texts.flatMap(t => t.middles), ...parts], span = all.length ? (Math.max(...all.map(r => r.right)) - Math.min(...all.map(r => r.left))) / width : 1
  return {span, gap: gap / height, broken, cut: cut.slice(0, 6), over, lines: texts.filter(t => !t.ok).map(t => [t.n, t.line]), first: texts.length ? texts[0].words : ''}
})""".replace("(KEEP_WORDS)", f"({KEEP_WORDS})")


def _own_canvas(html: str) -> tuple[int, int] | None:
    """The size in px that the outermost element (or body) gives itself, for a call that names no width and height."""

    css = " ".join(re.findall(r"<style\b[^>]*>(.*?)</style", html, re.S | re.I))
    body = re.sub(r"<style\b.*?</style\s*>|<head\b.*?</head\s*>|<!--.*?-->|<!doctype[^>]*>", "", html, flags=re.S | re.I)
    for tag in re.findall(r"<(?!/|html|head|meta|link|title)[a-zA-Z][^>]*>", body)[:2]:
        names = [r"\b" + re.match(r"<(\w+)", tag).group(1)]  # type: ignore[union-attr]
        for found in re.findall(r"\b(class|id)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s>]+))", tag):
            names += [("#" if found[0] == "id" else r"\.") + re.escape(name) for name in "".join(found[1:]).split()]
        rules = [rule for name in names for rule in re.findall(rf"(?:^|[}},\s]){name}\s*(?:,[^{{}}]*)?\{{([^{{}}]*)\}}", css)]
        style = ";".join([*rules, *re.findall(r"\bstyle\s*=\s*[\"']([^\"']*)", tag)])
        sides = [re.findall(rf"(?:^|[;\s]){side}\s*:\s*(\d+)px", style) for side in ("width", "height")]
        if all(sides):
            width, height = (int(side[-1]) for side in sides)
            return (width, height) if all(MIN_SIDE <= side <= MAX_SIDE for side in (width, height)) else None
        if not tag.lower().startswith("<body"):
            break
    return None


def _document(html: str, width: int, height: int) -> str:
    html = re.sub(r"<(?:meta|base)\b[^>]*>", "", html, flags=re.IGNORECASE)  # a refresh or another base would lead the page away
    # The parser drops a second <html>, <head> or <body> tag, so a fragment and a whole document both work
    return f"""<!DOCTYPE html><html lang="th"><head><meta charset="utf-8"><style>{FONT_FACES}
*{{box-sizing:border-box}}
html,body{{margin:0;padding:0;width:{width}px;height:{height}px;overflow:hidden}}
body{{position:relative;text-wrap:pretty;background:#fff;color:#111;font-family:Kanit,sans-serif;line-height:1.4}}
</style></head><body>{html}</body></html>"""


def _piece(old: str) -> str:
    """Where a piece to be changed stands: a colour or a number only as a whole (#fff is not the start of #fff5e1, 65 not a part of 165)."""

    if re.fullmatch(r"#[0-9a-fA-F]+", old):
        return re.escape(old) + "(?![0-9a-fA-F])"
    if re.fullmatch(r"[0-9]+", old):
        return "(?<![0-9])" + "".join(f"(?<!#[0-9a-fA-F]{{{n}}})" for n in range(6)) + old + "(?![0-9])"
    return re.escape(old)


_VALUE = re.compile(r"#[0-9a-fA-F]{3,8}|(?:rgb|hsl)a?\([^)]*\)|-?[\d.]+(?:px|em|rem|%|deg|vh|vw)?")  # a colour or a size


def _pairs(changes: object) -> object:
    """[{"find": a, "replace": b}, ...] means {a: b, ...} (Qwen4, live 2026-12-27)."""

    if isinstance(changes, str):
        try:
            changes = json.loads(changes)
        except ValueError:
            return None
    if not isinstance(changes, list):
        return changes
    pairs: dict[str, str] = {}
    for item in changes:
        if not isinstance(item, dict):
            return None
        for old, new in (("find", "replace"), ("old", "new"), ("from", "to")):
            if set(item) == {old, new}:
                item = {item[old]: item[new]}
                break
        pairs.update(item)
    return pairs


def _with_values_of_variables(html: str, changes: dict[str, str]) -> dict[str, str]:
    """{"--main": "#2e8b57"} means the VALUE of the variable (live 2026-12-27: the name was replaced, var(#2e8b57) drew no colour at all)."""

    wanted: dict[str, str] = {}
    for old, new in changes.items():
        # {"--bg:#fdf6ec": "#eef5ec"}: only the new value was given, the name before it stays (live: every colour of the picture was lost)
        named = re.fullmatch(r"\s*(--[\w-]+|[a-z][a-z-]*)(\s*:\s*)([^:]+)", old)
        if named and ":" not in new and (named[1].startswith("--") or _VALUE.fullmatch(new.strip()) and _VALUE.fullmatch(named[3].strip().rstrip(";"))):
            end = ";" if old.rstrip().endswith(";") else ""
            wanted[old] = f"{named[1]}{named[2]}{new.strip().rstrip(';')}{end}"
            continue
        name = old.strip().rstrip(":").strip()
        value = re.sub(rf"^{re.escape(name)}\s*:", "", new.strip()).strip().rstrip(";").strip()
        declared = re.findall(rf"(?<![\w-]){re.escape(name)}\s*:[^;}}]*", html) if re.fullmatch(r"--[\w-]+", name) else []
        if declared and value and not value.startswith("--"):
            wanted.update({piece: f"{name}:{value}" for piece in declared})
        else:
            wanted[old] = new
    return wanted


def _change(change_of: str, changes: object) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    record = _read_design(change_of.strip())
    html = record.get("design")
    if not isinstance(html, str):
        return None, _error("validation_error", "change_of must be the output_path or draft of an earlier design_image call; for a new design give html.")
    changes = _pairs(changes)
    if not isinstance(changes, dict) or not changes or not all(isinstance(new, str) for new in changes.values()):
        return None, _error(
            "validation_error",
            'changes is not a description: give find and replace pairs, for example {"#d4a574": "#2e8b57", "Old title": "New title"}, '
            f"with pieces copied exactly from the design's html:\n{html[:12000]}",
        )
    changes = _with_values_of_variables(html, changes)
    for old, new in changes.items():
        if not old or not re.search(_piece(old), html):
            return None, _error(
                "validation_error", f"this piece is not in the design: {old[:120]!r}. Copy it exactly from the design's html:\n{html[:12000]}"
            )
    # all in one pass, the longest first: two colours can change places, and a piece may be the beginning of another one
    pairs = sorted(changes.items(), key=lambda pair: -len(pair[0]))
    html = re.sub("|".join(f"({_piece(old)})" for old, _ in pairs), lambda found: pairs[(found.lastindex or 1) - 1][1], html)
    return {**record, "design": html}, None


def _problems(found: dict[str, object], width: int, height: int) -> str:
    lines = []
    for item in found["cut"]:  # type: ignore[attr-defined]
        where = f"it ends at y={item['end']}, x={item['side']}" if item["end"] > height or item["side"] > width else "a parent with overflow hides part of it"
        lines.append(f"- cut off: \"{item['words']}\" ({where}; the canvas is {width}x{height})")
    lines += [f"- on top of each other: \"{one}\" and \"{other}\"" for one, other in found["over"]]  # type: ignore[attr-defined]
    return "\n".join(lines)


def _pale(shot: bytes, lines: list, scale: float) -> list[tuple[int, str]]:
    """Text that hardly differs from what is behind it, with the colour that does: (its number, colour)."""

    with Image.open(io.BytesIO(shot)) as picture:
        grey = np.asarray(picture.convert("RGB"), dtype=np.float32) / 255
    found = []
    for number, (left, top, right, bottom) in lines:
        piece = grey[max(0, int(top * scale)):int(bottom * scale), max(0, int(left * scale)):int(right * scale)]
        if piece.size == 0:
            continue
        light = np.where(piece <= 0.04045, piece / 12.92, ((piece + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722])
        low, high = np.percentile(light, (1, 99))
        if (high + 0.05) / (low + 0.05) < LEAST_CONTRAST:
            found.append((number, "#111111" if np.median(light) > 0.35 else "#ffffff"))
    return found


async def _draw(
    html: str, pictures: dict[str, tuple[bytes, str]], width: int, height: int, scale: float, shrink: tuple[float, ...]
) -> tuple[bytes, dict[str, object], list[str], list[str]]:
    """(picture, what was measured, addresses asked for in vain, what was put right on the page)."""

    done: list[str] = []
    canvas = {"width": width, "height": height}
    async with open_page(_document(html, width, height), pictures, width, height, scale) as (page, refused):
        swapped = await page.evaluate(_FONTS, {"known": list(FONTS), "body": "IBM Plex Sans Thai"})
        if swapped:
            done.append("fonts that are not here: " + ", ".join(f"{one} -> {other}" for one, other in swapped.items()))
        least = math.ceil(LEAST_LETTERS * min(width, height))
        changed = await page.evaluate(_READABLE, {"least": least})
        if changed["spaced"]:
            done.append("letter-spacing taken off Thai text")
        if changed["raised"]:
            done.append(f"letters under {least}px raised to {least}px")
        found = await page.evaluate(_MEASURE, canvas)
        too_large = bool(found["cut"] or found["over"])
        for z in shrink if too_large else ():
            await page.evaluate(_SHRINK, {**canvas, "z": z})
            smaller = await page.evaluate(_MEASURE, canvas)
            if not smaller["cut"] and not smaller["over"]:
                found = smaller
                done.append(f"everything made {round(100 - 100 * z)}% smaller so that it fits")
                break
        else:
            if too_large:
                return b"", found, refused, done
        if not too_large and found["gap"] > EMPTY_BAND and (len(found["lines"]) >= FULL_PAGE or found["span"] < NARROW):
            for z in ENLARGE:
                await page.evaluate(_SHRINK, {**canvas, "z": z})
                larger = await page.evaluate(_MEASURE, canvas)
                if not larger["cut"] and not larger["over"] and larger["gap"] < found["gap"]:
                    found = larger
                    done.append(f"everything made {round(100 * z - 100)}% larger, a large part was empty")
                    break
            else:
                await page.evaluate(_SHRINK, {**canvas, "z": 1})
                found = await page.evaluate(_MEASURE, canvas)
        shot = await page.screenshot(type="png")
        pale = _pale(shot, found["lines"], scale)
        if pale:
            await page.evaluate(_STRONGER, pale)
            shot = await page.screenshot(type="png")
            done.append(f"{len(pale)} pale text(s) made stronger")
        return shot, found, refused, done


def _keep_draft(record: dict[str, object]) -> str:
    """A refused design stays for a correction by its pieces; only the newest few are kept."""

    folder = image_runtime._records_dir() / "drafts"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"draft-{uuid.uuid4().hex[:12]}"
    (folder / f"{name}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    for old in sorted(folder.glob("draft-*.json"), key=lambda path: path.stat().st_mtime)[:-KEPT_DRAFTS]:
        _safe_unlink(old)
    return name


def _read_design(name: str) -> dict[str, object]:
    if re.fullmatch(r"draft-[0-9a-f]{12}", name):
        try:
            return json.loads((image_runtime._records_dir() / "drafts" / f"{name}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return image_runtime.read_record(name)


async def design_image(
    html: str | None = None,
    width: int | None = None,
    height: int | None = None,
    images: list[str] | None = None,
    change_of: str | None = None,
    changes: object = None,
    *,
    timeout_seconds: float = TIMEOUT_SECONDS,
    progress: ProgressReporter | None = None,
) -> dict[str, object]:
    """Draw the caller's own HTML and CSS as a PNG of width x height."""

    started = time.monotonic()
    if html and change_of:
        change_of = changes = None  # both given: the html is the whole new design (live 2026-12-27: a second long call for nothing)
    if change_of:
        record, error = _change(change_of, changes)
        if record is None:
            return error or _error("validation_error", "invalid change.")
        html, images = str(record["design"]), list(images or record.get("images") or [])  # type: ignore[call-overload]
        width, height = record["size"]  # type: ignore[misc]
    if not isinstance(html, str) or not html.strip():
        return _error("validation_error", (
            "html is required, the whole design written by you as one string; there are no fields such as title or items. "
            'For example {"html": "<style>.page{width:1080px;height:1350px;background:#fdf6ec;padding:80px}</style>'
            '<div class=\'page\'><h1>Title</h1><p>Item 65</p></div>", "width": 1080, "height": 1350}.'
        ))
    if html.strip().startswith("/") and html.strip().endswith((".html", ".htm")):
        try:
            html = Path(html.strip()).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return _error("validation_error", "the html file could not be read.")
    if len(html) > MAX_HTML:
        return _error("validation_error", f"html has {len(html)} characters, at most {MAX_HTML}. Pictures go into images, not into the html.")
    if width is None and height is None:
        width, height = _own_canvas(html) or (DEFAULT_SIDE, DEFAULT_SIDE)
    width, height = width or DEFAULT_SIDE, height or DEFAULT_SIDE
    if not all(isinstance(side, int) and not isinstance(side, bool) and MIN_SIDE <= side <= MAX_SIDE for side in (width, height)):
        return _error("validation_error", f"width and height must be whole numbers from {MIN_SIDE} to {MAX_SIDE}.")
    paths = images or []
    if not isinstance(paths, list) or len(paths) > MAX_IMAGES or not all(isinstance(path, str) and path.strip() for path in paths):
        return _error("validation_error", f"images must be a list of at most {MAX_IMAGES} absolute picture paths.")
    paths = [path.strip() for path in paths]
    html, repaired = repair(html)
    shown = html
    pictures: dict[str, tuple[bytes, str]] = {}
    for number, path in enumerate(paths, 1):
        picture, error = await asyncio.to_thread(image_runtime.open_picture, path)
        if picture is None:
            return {**(error or {}), "error": f"images[{number}]: {(error or {}).get('error', 'not readable')}"}
        picture.thumbnail((MAX_SIDE, MAX_SIDE))
        buffer = io.BytesIO()
        picture.save(buffer, format="PNG", compress_level=1)
        for name in (f"image{number}", f"image{number}.png", f"image{number}.jpg"):
            pictures[name] = (buffer.getvalue(), "image/png")
        shown = shown.replace(f"file://{path}", f"image{number}").replace(path, f"image{number}")
    scale = min(max(1.0, SHORT_SIDE / min(width, height)), max(1.0, MAX_SIDE / max(width, height)))
    await _report(progress, 30, "กำลังวาดงานออกแบบ")
    try:
        data, found, refused, done = await asyncio.wait_for(_draw(shown, pictures, width, height, scale, SHRINK_CORRECTED if (change_of or "").strip().startswith("draft-") else SHRINK), timeout_seconds)
    except Exception as exc:
        return drawing_error(exc, timeout_seconds)
    refused = [*refused, *found["broken"]]
    kept: dict[str, object] = {"design": html, "images": paths, "size": [width, height], "title": found["first"]}
    if refused:
        return _error(
            "validation_error",
            f"not available on this page: {', '.join(dict.fromkeys(item[:120] for item in refused))}. There is no internet. Pictures: put their "
            f'absolute paths into images and write src="image1" (or url(image1)). Fonts: {", ".join(FONTS)}. '
            f'Send only what changes: change_of="{_keep_draft(kept)}" with changes and images.',
        )
    problems = _problems(found, width, height)
    if problems:
        return _error(
            "layout_error",
            f"Too much for the canvas, even made smaller:\n{problems}\nSay it in fewer words, take a part away or give the part more room"
            + (f" (letters may not be under {math.ceil(LEAST_LETTERS * min(width, height))}px)" if any("raised" in item for item in done) else "")
            + f'. Send only what changes: design_image with change_of="{_keep_draft(kept)}" and changes = find and replace pairs of the html. '
            "data-ok on an element says that it is meant to be like this.",
        )
    output_path: Path | None = None
    try:
        image_runtime.cleanup_generated_files()
        output_path = image_runtime.allocate_output_path()
        output_path.write_bytes(data)
        with Image.open(output_path) as drawn:
            size = drawn.size
    except (OSError, RuntimeError):
        if output_path is not None:
            _safe_unlink(output_path)
        return _error("worker_error", "Could not save the design.")
    image_runtime.store_record(output_path, kept)
    await _report(progress, 100, "ภาพพร้อมแล้ว")
    result: dict[str, object] = {
        "ok": True,
        "status": "completed",
        "output_path": str(output_path),
        "next_action": image_runtime.SEND_FILE_HINT.format(path=output_path) + (
            f' To correct or change it: design_image with change_of={output_path} and changes, only find and replace pairs of the html such as '
            '{"#d4a574": "#2e8b57", "Old title": "New title"}; the whole html again only for a new design.'
        ),
        "mime_type": "image/png",
        "width": size[0],
        "height": size[1],
        "wall_time_seconds": round(time.monotonic() - started, 2),
    }
    used = [*paths, *([change_of.strip()] if change_of and not change_of.strip().startswith("draft-") else [])]
    if used:
        result["original_paths"] = used
    if repaired or done:
        result["put_right"] = [*repaired, *done]
    if len(found["lines"]) >= FULL_PAGE and found["gap"] > EMPTY_BAND:  # type: ignore[arg-type,operator]
        result["note"] = (
            f"{round(100 * found['gap'])}% of the height is one empty band. Unless that is meant, correct it once with change_of + changes: "  # type: ignore[operator]
            "larger letters and parts, or a flex column with justify-content:space-between."
        )
    return result


FONT_GUIDE = (
    "Fonts (all bundled, all Thai and Latin; other fonts are not available). Choose by the mood, one family for headings and one for the rest: "
    "bold and modern (sale, sport, news, video) = Kanit 800 or Prompt 800 + Sarabun; clean (infographic, table, business, health, data) = "
    "IBM Plex Sans Thai 700 + the same at 400; friendly (food, cafe, family, children) = Mitr 600 + Sarabun, Itim for a handwritten line; elegant "
    "(book, hotel, travel, quote, premium) = Chonburi 400 only for large titles, or Trirong 600, + Sarabun; ceremonial (wedding, invitation, "
    "certificate) = Charm 700, large and few words + Trirong; technology, game = Chakra Petch 700 + the same at 400. "
    "At most two families in one design, only these weights. Make the order clear by size and weight: title at least 2.5 times the body, headings 600-800, "
    "body 400. No letter-spacing and no italics on Thai; line-height 1.2-1.3 for titles, 1.5 for body. "
)

GUIDE = (
    "Design guide: design_image draws a whole picture that YOU design in HTML and CSS: every place, colour, shape and letter is yours. Use it "
    "when no add_text template fits or the user describes the layout: infographic, comparison, table, timeline, menu, invitation, certificate, "
    "card, a page with several pictures, big typography, a chart in SVG (Thai: ออกแบบเอง, อินโฟกราฟิก, ตารางเปรียบเทียบ, เมนู, การ์ดเชิญ, ใบประกาศ). "
    "For a few words on one picture add_text is quicker. "
    "html: one <style> block and elements with short classes, attributes in single quotes so that the JSON stays simple (or the absolute path of an .html "
    "file). Name the colours once, :root{--bg:#1b1208;--main:#d4a574;--text:#fff}, and use var(--main): a new colour is then one small change. No style "
    "attributes repeated on every row. "
    "The canvas is width x height px (social post 1080x1080, portrait 1080x1350, story 1080x1920, wide 1920x1080, A4 1240x1754) and everything must "
    "fit inside it: nothing scrolls. "
    "Pictures: absolute paths in images (at most 4; make new ones with generate_image first), used in the html as src='image1' or "
    "background:url(image1), with object-fit:cover. Look at a picture before you design around it. "
    + FONT_GUIDE +
    "Emoji work too. No internet, no scripts; inline SVG and CSS gradients work. "
    "Good design: one clear focus, 2-3 colours, the largest text at least 7% of the width, body text at least 3%, margins at least 6%, strong contrast (a dark shade between a picture and light words), flex or grid with gap instead of absolute places. "
    "Use the user's words exactly; when they leave them open, write few and short ones and invent no dates, prices, names, contacts or numbers. "
    "Write few words and little code: at most about 60 words on the picture and 3000 characters of html, short class names, no comments; "
    "many small boxes of small text look poor, three to five large parts look good. "
    "Small slips, letters that are too small or pale and a layout slightly too large are put right by the server (put_right in the result). Text that is "
    "still cut off or lies on other text is refused with its place. "
    "To correct or change a design: change_of = its output_path (or the draft named in the refusal) and changes = only find and replace pairs of the "
    "html, such as {'#d4a574': '#2e8b57', 'Old title': 'New title'}, never the whole html again. Drawing takes about a second."
)
