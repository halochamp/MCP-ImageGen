from __future__ import annotations

import unittest

from html_repair import repair

GOOD = """<!DOCTYPE html><html><head><style>
@import url('https://fonts.googleapis.com/css2?family=Prompt:wght@300;400&display=swap');
:root { --main: #123; --gap: 24px }
@media (min-width: 10px) { .a, .b:hover { color: red; padding: 0 12px } .c::before { content: "}"; } }
@keyframes x { from { top: 0 } to { top: 10px } }
/* a { broken comment */
.a > b { background: url(image1) center/cover, linear-gradient(160deg,
    rgba(0,0,0,.5) 0%,
    #000 100%); font: 700 40px/1.2 Kanit; line-height: 1.3; font-weight: 800; flex: 1; opacity: .5; z-index: 3;
  grid-template-columns: repeat(2, 1fr); width: calc(100% - 40px); margin: 0 auto; transform: rotate(-3deg) }
.card { color: var(--main); & b { color: blue } }
</style></head><body style="margin:0"><div class="a b" title='It is "so"'><b>x: 5; {y}</b></div><div class=c>1 < 2</div><div class="card">ก</div></body></html>"""


class Repair(unittest.TestCase):
    def test_what_is_right_is_left_alone(self) -> None:
        self.assertEqual(repair(GOOD), (GOOD, []))

    def test_small_slips(self) -> None:
        cases = {
            "missing brace": ("<style>.a{color:red;\n.b{color:blue}</style><p class=a><p class=b>", "<style>.a{color:red;}\n.b{color:blue}</style><p class=a><p class=b>"),
            "missing brace and semicolon": (
                "<style>.a{\n  color:red\n.b{color:blue}</style><p class=a><p class=b>", "<style>.a{\n  color:red}\n.b{color:blue}</style><p class=a><p class=b>"),
            "missing brace in media": (
                "<style>@media all{.a{color:red;\n.b{color:blue}}</style><p class=a><p class=b>",
                "<style>@media all{.a{color:red;}\n.b{color:blue}}</style><p class=a><p class=b>"),
            "missing last brace": ("<style>.a{color:red</style><p class=a>", "<style>.a{color:red}</style><p class=a>"),
            "extra brace": ("<style>.a{color:red}}\n.b{top:0}</style><p class=a><p class=b>", "<style>.a{color:red}\n.b{top:0}</style><p class=a><p class=b>"),
            "missing semicolon": (
                "<style>.a{\n color: red\n font-size: 20px;\n}</style><p class=a>", "<style>.a{\n color: red;\n font-size: 20px;\n}</style><p class=a>"),
            "no unit": (
                "<style>.a{font-size:48;padding:0 20 40px;line-height:1.3}</style><p class=a style='gap: 12'>",
                "<style>.a{font-size:48px;padding:0 20px 40px;line-height:1.3}</style><p class=a style='gap: 12px'>"),
            "open style tag": ("<style>.a{top:0}\n<div class=a>ก</div>", "<style>.a{top:0}\n</style><div class=a>ก</div>"),
            "no style tag": (".a{top:0}\n<div class=a>ก</div>", "<style>.a{top:0}\n</style><div class=a>ก</div>"),
            "open quote": ("<div class='a>ก</div><p style='top:0'>", "<div class='a'>ก</div><p style='top:0'>"),
            "curly quotes": ("<div class=“a”>“ก”</div>", '<div class="a">“ก”</div>'),
            "code fence": ("Here it is:\n```html\n<p>ก</p>\n```\nDone", "<p>ก</p>"),
            "double escapes": (r'<div class=\"a\">\n<p>ก</p></div>', '<div class="a">\n<p>ก</p></div>'),
            "escaped tags": ("&lt;p&gt;ก&lt;/p&gt;", "<p>ก</p>"),
            "class name": ("<style>.header{top:0}</style><div class='heder'>", "<style>.heder{top:0}</style><div class='heder'>"),
        }
        for name, (broken, right) in cases.items():
            with self.subTest(name):
                fixed, done = repair(broken)
                self.assertEqual(fixed, right)
                self.assertTrue(done)
                self.assertEqual(repair(fixed), (fixed, []))

    def test_names_that_only_look_alike_stay(self) -> None:
        text = "<style>.card1{top:0}.item-a{left:0}</style><div class=card2></div>"
        self.assertEqual(repair(text), (text, []))


if __name__ == "__main__":
    unittest.main()
