from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import free_design
import image_runtime
from test_text_overlay import BROWSER

BIG = "<h1 style='font-size:120px;margin:80px'>{}</h1>"


class FreeDesign(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        (self.root / "generated").mkdir()
        patch = mock.patch.object(image_runtime, "GENERATED_DIR", self.root / "generated")
        patch.start()
        self.addCleanup(patch.stop)
        self.picture = str(self.root / "red.png")
        Image.new("RGB", (400, 300), "#ff0000").save(self.picture)

    def pictures(self) -> list[Path]:
        return list((self.root / "generated").glob("*.png"))

    async def test_wrong_requests_are_refused_before_drawing(self) -> None:
        cases = [
            ({}, "html is required"),
            ({"html": "x", "width": 100}, "from 200 to 3000"),
            ({"html": "x", "height": True}, "whole numbers"),
            ({"html": "x" * 60_001}, "at most 60000"),
            ({"html": "x", "images": ["/a.png"] * 5}, "at most 4"),
            ({"html": "x", "images": ["relative.png"]}, "images[1]"),
            ({"change_of": self.picture, "changes": {"a": "b"}}, "earlier design_image call"),
            ({"html": "/nowhere/page.html"}, "could not be read"),
        ]
        for arguments, message in cases:
            with self.subTest(message):
                result = await free_design.design_image(**arguments)
                self.assertFalse(result["ok"])
                self.assertIn(message, result["error"])
        self.assertEqual(self.pictures(), [])

    def test_changes_are_made_in_one_pass_and_only_on_whole_colours_and_numbers(self) -> None:
        design = ":root{--main:#111;--mai : blue}i{color:var(--main)}a{color:#fff;background:#fff5e1}b{color:#2e8b57} แมว แมวหลับ 65 #656565 165"
        cases = (
            ({"#fff": "#000"}, design.replace("#fff;", "#000;")),
            ({"#fff": "#000", "#fff5e1": "#e8f5e9"}, design.replace("#fff;", "#000;").replace("#fff5e1", "#e8f5e9")),
            ({"#fff5e1": "#2e8b57", "#2e8b57": "#fff5e1"}, design.replace("#fff5e1", "X").replace("#2e8b57", "#fff5e1").replace("X", "#2e8b57")),
            ({"แมว": "หมา", "แมวหลับ": "หมาตื่น"}, design.replace("แมวหลับ", "หมาตื่น").replace("แมว ", "หมา ")),
            ({"65": "70"}, design.replace(" 65 ", " 70 ")),
            ({"--main": "#fff", "--mai": "red"}, design.replace("--main:#111", "--main:#fff").replace("--mai : blue", "--mai:red")),
            ({"--main": "--main: #fff;"}, design.replace("--main:#111", "--main:#fff")),
            ({"--main": "--ink"}, design.replace("--main", "--ink")),
            ({"--main:#111": "#fff", "--mai : blue": "red"}, design.replace("--main:#111", "--main:#fff").replace("--mai : blue", "--mai : red")),
            ({"color:#2e8b57": "#123456"}, design.replace("color:#2e8b57", "color:#123456")),
            ({"color:#2e8b57": "color:#123456"}, design.replace("color:#2e8b57", "color:#123456")),
            ([{"find": "#2e8b57", "replace": "#123456"}, {"old": "165", "new": "170"}], design.replace("#2e8b57", "#123456").replace(" 165", " 170")),
        )
        with mock.patch.object(free_design, "_read_design", return_value={"design": design}):
            for changes, wanted in cases:
                with self.subTest(changes):
                    record, error = free_design._change("x", changes)
                    self.assertIsNone(error)
                    self.assertEqual(record["design"], wanted)
            for missing in ({"#ff": "#000"}, {"6": "7"}, {"": "x"}):
                self.assertIsNone(free_design._change("x", missing)[0])

    @unittest.skipUnless(BROWSER, "the browser of Playwright is not installed")
    async def test_the_design_is_drawn_and_later_changed_by_its_pieces(self) -> None:
        html = BIG.format("สวัสดี") + f"<img src='{self.picture}' style='position:absolute;left:0;bottom:0;width:100px;height:100px'>"
        made = await free_design.design_image(html, 600, 600, [self.picture])
        self.assertTrue(made["ok"], made)
        self.assertEqual((made["width"], made["height"], made["original_paths"]), (1080, 1080, [self.picture]))
        with Image.open(made["output_path"]) as drawn:
            self.assertEqual(drawn.convert("RGB").getpixel((40, 1040)), (255, 0, 0))
        changed = await free_design.design_image(change_of=made["output_path"], changes={"สวัสดี": "ขอบคุณ"})
        self.assertTrue(changed["ok"], changed)
        self.assertIn(made["output_path"], changed["original_paths"])
        self.assertEqual(image_runtime.read_record(changed["output_path"])["title"], "ขอบคุณ")
        missed = await free_design.design_image(change_of=changed["output_path"], changes={"สวัสดี": "x"})
        self.assertIn("not in the design", missed["error"])
        self.assertIn("ขอบคุณ", missed["error"])

    @unittest.skipUnless(BROWSER, "the browser of Playwright is not installed")
    async def test_text_that_does_not_fit_is_refused_with_its_place(self) -> None:
        cases = {
            "cut off": "<p style='font-size:200px;white-space:nowrap'>ข้อความที่ยาวเกินไปมาก</p>",
            "a parent with overflow": "<div style='height:60px;overflow:hidden;font-size:90px'><br>หายไป</div>",
            "on top of each other": BIG.format("หนึ่ง") + "<h1 style='position:absolute;top:0;left:0;font-size:120px;margin:80px'>สอง</h1>",
        }
        for message, html in cases.items():
            with self.subTest(message):
                result = await free_design.design_image(html)
                self.assertEqual(result.get("error_type"), "layout_error", result)
                self.assertIn(message, result["error"])
                self.assertTrue((await free_design.design_image(f"<div data-ok>{html}</div>"))["ok"])
        named = await free_design.design_image("<h1 style=\"font-family:Inter,Arial,sans-serif;font-size:90px\">ก</h1><p style=\"font-size:60px;font-family:Georgia,serif\">ข</p>")
        self.assertIn("Inter by IBM Plex Sans Thai, Georgia by Trirong", " ".join(named["put_right"]).replace("->", "by"))
        linked = "<style>@import url('https://fonts.googleapis.com/css2?family=Prompt');</style>" + BIG.format("ก")
        self.assertTrue((await free_design.design_image(linked))["ok"])
        away = "<meta http-equiv='refresh' content='0;url=http://a.b/'><base href='http://a.b/'>" + BIG.format("ก")
        self.assertTrue((await free_design.design_image(away))["ok"])
        both = await free_design.design_image(BIG.format("ก"), change_of="/nowhere.png", changes={"a": "b"})
        self.assertTrue(both["ok"], "the whole html beside change_of is a new design")
        both = await free_design.design_image(BIG.format("ก"), change_of="/nowhere.png", changes="ทำให้เป็นสีเขียว")
        self.assertTrue(both["ok"], "... also when changes is a sentence")
        told = await free_design.design_image(change_of=both["output_path"], changes="ทำให้เป็นสีเขียว")
        self.assertIn("not a description", told["error"])
        self.assertIn(BIG.format("ก"), told["error"], "the answer holds the html to copy from")
        for changes in ('{"ก": "ข"}', [{"find": "ก", "replace": "ข"}], {"ก": "ข"}):
            self.assertTrue((await free_design.design_image(change_of=both["output_path"], changes=changes))["ok"], changes)
        # lines set close together are not "on top of each other", whatever their Thai marks
        close = "<div style='font-size:110px;line-height:1.05;padding:60px'>ปีที่ผู้ใหญ่<br>นั่งฟังกตัญญู<div>ที่ชั้นล่าง</div></div>"
        self.assertTrue((await free_design.design_image(close))["ok"])

    @unittest.skipUnless(BROWSER, "the browser of Playwright is not installed")
    async def test_small_faults_are_put_right_and_named(self) -> None:
        cases = {
            "px added to plain numbers": "<p style='font-size:90'>ก</p>",
            "letter-spacing taken off Thai text": "<p style='font-size:90px;letter-spacing:4px'>ที่นี่</p>",
            "letters under 24px raised to 24px": BIG.format("ก") + "<p style='font-size:12px'>ตัวเล็ก</p>",
            "1 pale text(s) made stronger": "<body style='background:#222'><p style='font-size:90px;color:#333'>จาง</p></body>",
            # several texts of one element, live 2026-12-27: the design was refused with "Cannot read properties of null"
            "3 pale text(s) made stronger": "<body style='background:#222'><p style='font-size:90px;color:#333'>จาง<br>จาง<br>จาง</p></body>",
            "made 5% smaller": "<div style='width:1080px;height:1080px;overflow:hidden'><div style='height:880px'></div><p style='font-size:90px;margin:0'>ท้าย<br>ภาพ</p></div>",
        }
        for what, html in cases.items():
            with self.subTest(what):
                result = await free_design.design_image(html)
                self.assertTrue(result["ok"], result)
                self.assertIn(what, "; ".join(result.get("put_right", [])))
        self.assertNotIn("put_right", await free_design.design_image(BIG.format("ดีอยู่แล้ว ไม่ต้องแก้อะไร")))

    @unittest.skipUnless(BROWSER, "the browser of Playwright is not installed")
    async def test_a_thai_word_is_not_cut_before_its_vowel(self) -> None:
        async with free_design.open_page("<p style='width:9.2em;font:40px Sarabun'>เข้มข้น body หนา หอมครีม่า</p>", {}, 600, 400, 1) as (page, _):
            lines = "() => { const n = document.querySelector('p').firstChild, r = document.createRange(), out = []; let last = null; for (let i = 0; i < n.length; i++) { r.setStart(n, i); r.setEnd(n, i + 1); const b = r.getClientRects()[0]; if (b && (last === null || b.top - last > 5)) out.push(''); if (b) { last = b.top } out[out.length - 1] += n.data[i] } return out }"
            for width in range(60, 120, 2):
                await page.evaluate(f"document.querySelector('p').style.width = '{width / 10}em'")
                await page.evaluate(free_design.KEEP_WORDS)
                for line in await page.evaluate(lines):
                    self.assertNotRegex(line, "^[ะาำๅๆ]")

    def test_the_canvas_that_the_html_names(self) -> None:
        own = free_design._own_canvas
        self.assertEqual(own("<div style='width:1080px;height:1920px;color:red'><b style='width:300px;height:300px'>"), (1080, 1920))
        self.assertEqual(own("<style>.poster { margin:0; width: 900px; height:1200px }</style><div class='a poster'>"), (900, 1200))
        self.assertEqual(own("<style>body{width:800px;height:600px}</style><body><div>"), (800, 600))
        self.assertEqual(own("<html><body><main id=m style=\"width:800px;height:640px\">"), (800, 640))
        for html in ("<p>ก</p>", "<div style='width:100%;height:1920px'>", "<div style='max-width:800px;min-height:640px'>", "<p>a</p><div style='width:800px;height:600px'>", "<div style='width:9000px;height:10px'>"):
            self.assertIsNone(own(html), html)

    @unittest.skipUnless(BROWSER, "the browser of Playwright is not installed")
    async def test_an_empty_part_is_named(self) -> None:
        rows = "".join(f"<p style='font-size:36px;margin:14px 60px'>บรรทัด {n}</p>" for n in range(9))
        page = "<div style='width:1080px;height:1920px;background:linear-gradient(160deg,#fff,#eee)'>"
        filled = await free_design.design_image(f"{page}{rows}</div>")
        self.assertEqual((filled["width"], filled["height"]), (1080, 1920))
        self.assertIn("everything made 50% larger", "; ".join(filled["put_right"]))
        self.assertIn("one empty band", filled["note"])
        narrow = await free_design.design_image(page + "<p style='font-size:60px;margin:800px 0 0;text-align:center'>มะลิ</p></div>")
        self.assertIn("everything made", "; ".join(narrow["put_right"]))
        poster = await free_design.design_image(page + BIG.format("หัวข้อที่ยาวเกินครึ่งภาพ") + "</div>")
        self.assertNotIn("note", poster)
        self.assertNotIn("put_right", poster)

    @unittest.skipUnless(BROWSER, "the browser of Playwright is not installed")
    async def test_a_refused_design_is_corrected_by_its_pieces(self) -> None:
        refused = await free_design.design_image("<div style='height:1700px'></div>" + BIG.format("ท้าย"))
        draft = refused["error"].split('change_of="')[1].split('"')[0]
        made = await free_design.design_image(change_of=draft, changes={"1700px": "300px"})
        self.assertTrue(made["ok"], made)
        self.assertNotIn("original_paths", made)
        lost = await free_design.design_image(change_of="draft-000000000000", changes={"a": "b"})
        self.assertIn("earlier design_image call", lost["error"])

    @unittest.skipUnless(BROWSER, "the browser of Playwright is not installed")
    async def test_the_page_reaches_nothing_outside_and_runs_no_script(self) -> None:
        for source in ("https://example.com/a.png", "image1", "file:///etc/hosts", "/etc/hosts"):
            with self.subTest(source):
                result = await free_design.design_image(BIG.format("x") + f"<img src='{source}'>")
                self.assertIn("There is no internet", result.get("error", ""), result)
        result = await free_design.design_image(BIG.format("ยังอยู่") + "<script>document.body.textContent=''</script>")
        self.assertEqual(image_runtime.read_record(result["output_path"])["title"], "ยังอยู่")


if __name__ == "__main__":
    unittest.main()
