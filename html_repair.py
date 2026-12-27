"""Small slips in a long HTML and CSS text that a language model wrote, put right before it is drawn.

A browser forgives most of HTML but drops broken CSS in silence: one missing brace loses every rule after it, one missing
unit loses that size. Only slips with ONE sensible correction are repaired here, and each is named in the result."""

from __future__ import annotations

import difflib
import html as html_module
import re

_LENGTHS = (
    "font-size|width|height|min-width|max-width|min-height|max-height|top|right|bottom|left|inset|gap|row-gap|column-gap|"
    "(?:padding|margin)(?:-(?:top|right|bottom|left|inline|block))?|border-radius|letter-spacing|flex-basis"
)
_PROPERTY = r"-{0,2}[a-z][a-z-]*"
_STYLE = re.compile(r"(<style\b[^>]*>)(.*?)(</style\s*>)", re.S | re.I)
_ELEMENTS = "div|h[1-6]|p|section|main|header|footer|article|span|ul|ol|table|img|svg|body|aside|figure|nav"


def _units(css: str) -> str:
    def value(found: re.Match[str]) -> str:
        return found.group(1) + re.sub(r"(?<![\w.#%)-])(-?\d+(?:\.\d+)?)(?![\w.%(])", lambda n: n.group(1) if float(n.group(1)) == 0 else n.group(1) + "px", found.group(2))

    return re.sub(rf"((?<![\w-])(?:{_LENGTHS})\s*:)([^;{{}}()\"']+)(?=[;}}\"']|$)", value, css)


def _semicolons(css: str) -> str:
    """`color: red` at the end of a line, with another declaration on the next one."""

    return re.sub(rf"([^\s;{{}},:(/*])([ \t]*\n\s*)(?={_PROPERTY}\s*:\s*[^;{{}}]+[;}}\n])", r"\1;\2", css)


def _braces(css: str) -> str:
    """Close a rule that the next selector starts in, drop a brace that closes nothing, close what is open at the end."""

    out: list[str] = []
    stack: list[str] = []
    since = 0  # where the text after the last ; { or } begins, in `out`
    for part in re.split(r"(/\*.*?\*/|\"[^\"\n]*\"|'[^'\n]*'|[;{}])", css, flags=re.S):
        if part == "{":
            head = "".join(out[since:]).strip()
            at_rule = head.startswith("@")
            if stack and stack[-1] == "rule" and head and not head.startswith("&"):
                # the new selector stands after the last declaration, which may have lost its semicolon as well
                text = "".join(out[since:])
                cut = max(text.rfind("\n", 0, len(text.rstrip())), 0)
                while cut and text[:cut].rstrip().endswith(","):  # a selector over several lines
                    cut = max(text.rfind("\n", 0, len(text[:cut].rstrip())), 0)
                if not text[:cut].strip():
                    cut = 0
                out[since:] = [text[:cut], "}", text[cut:]]
                stack.pop()
            stack.append("rule" if not at_rule or head.startswith(("@font-face", "@page")) else "at")
            out.append(part)
            since = len(out)
        elif part == "}":
            if stack:
                stack.pop()
                out.append(part)
            since = len(out)
        else:
            out.append(part)
            if part == ";":
                since = len(out)
    return "".join(out) + "}" * len(stack)


def _attributes(text: str) -> str:
    """<div class='card> : a quote that was never closed swallows what follows."""

    def tag(found: re.Match[str]) -> str:
        whole = found.group(0)
        for quote in "'\"":
            other = "'" if quote == '"' else '"'
            if whole.count(quote) % 2 and whole.count(other) % 2 == 0:
                return whole[:-1].rstrip("/ ") + quote + (" />" if whole.endswith("/>") else ">")
        return whole

    return re.sub(rf"<(?:{_ELEMENTS}|b|em|i|li|td|th|tr|strong|small)\b[^<>]*>", tag, text, flags=re.I)


def _names(text: str) -> tuple[str, list[str]]:
    """A class that has no rule, beside a rule that has no element, one letter apart: a typing slip."""

    css = " ".join(found[1] for found in _STYLE.findall(text))
    body = _STYLE.sub("", text)
    ruled = set(re.findall(r"\.([a-zA-Z][\w-]*)(?=[^{};]*\{)", css))
    used = {name for found in re.findall(r"class\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)", body) for name in found.strip("\"'").split()}
    renamed = []
    for name in sorted(used - ruled):
        near = [rule for rule in difflib.get_close_matches(name, sorted(ruled - used), 1, 0.85) if re.sub(r"\D", "", rule) == re.sub(r"\D", "", name)]
        if near:
            text = re.sub(rf"\.{re.escape(near[0])}(?![\w-])", f".{name}", text)
            renamed.append(f"rule .{near[0]} taken for class {name}")
            ruled.discard(near[0])
    return text, renamed


def repair(text: str) -> tuple[str, list[str]]:
    """(the text as it was meant, what was put right)."""

    done: list[str] = []

    def step(new: str, what: str) -> None:
        nonlocal text
        if new != text:
            text = new
            done.append(what)

    fence = re.search(r"```(?:html|HTML)?[ \t]*\n(.*?)(?:\n```|$)", text, re.S)
    if fence and "<" in fence.group(1):
        step(fence.group(1), "text around the html removed")
    if "\\n" in text and "\n" not in text.strip() or re.search(r"=\\[\"']", text):
        step(re.sub(r"\\([\"'/])", r"\1", text.replace("\\n", "\n").replace("\\t", " ")), "double escapes removed")
    if not re.search(r"<[a-zA-Z]", text) and "&lt;" in text:
        step(html_module.unescape(text), "escaped tags restored")
    step(re.sub(r"<[a-zA-Z][^<>]*>", lambda tag: re.sub("=\\s*[“”]([^“”\"<>]*)[“”\"]", r'="\1"', re.sub("=\\s*[‘’]([^‘’'<>]*)[‘’']", r"='\1'", tag.group(0))), text), "curly quotes in tags")
    if not re.search(r"<style\b", text, re.I):
        bare = re.match(rf"\s*((?:[^<>{{}}]+\{{[^{{}}<]*\}}\s*)+)(?=<)", text)
        if bare:
            step(f"<style>{bare.group(1)}</style>{text[bare.end():]}", "style tags added around the css")
    opened = list(re.finditer(r"<style\b[^>]*>", text, re.I))
    if opened and len(opened) > len(re.findall(r"</style\s*>", text, re.I)):
        start = opened[-1].end()
        element = re.search(rf"</head>|<(?:{_ELEMENTS})\b", text[start:], re.I)
        at = start + element.start() if element else len(text)
        step(f"{text[:at]}</style>{text[at:]}", "style tag closed")
    step(_attributes(_STYLE.sub(lambda found: found.group(0).replace("<", "\0"), text)).replace("\0", "<"), "quote closed in a tag")
    for change, what in ((_semicolons, "missing ; in the css"), (_braces, "braces of the css"), (_units, "px added to plain numbers")):
        step(_STYLE.sub(lambda found: found.group(1) + change(found.group(2)) + found.group(3), text), what)
    step(
        re.sub(r"(\bstyle\s*=\s*)(\"[^\"<>]*\"|'[^'<>]*')", lambda found: found.group(1) + found.group(2)[0] + _units(found.group(2)[1:-1]) + found.group(2)[-1], text),
        "px added to plain numbers",
    )
    text, renamed = _names(text)
    return text, list(dict.fromkeys([*done, *renamed]))
