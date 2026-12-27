from __future__ import annotations

import asyncio
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import drawing_page
import image_runtime
import text_overlay

try:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as _playwright:
        BROWSER = Path(_playwright.chromium.executable_path).exists()
except ImportError:
    BROWSER = False


class Templates(unittest.TestCase):
    def test_every_template_says_what_it_takes_and_shows_just_that(self) -> None:
        self.assertGreaterEqual(len(text_overlay.TEMPLATES), 9)
        for name, about in text_overlay.TEMPLATES.items():
            with self.subTest(template=name):
                self.assertIn("title", about["fields"])
                for field in ("title", "subtitle", "label", "detail", "points"):
                    self.assertEqual(f'data-field="{field}"' in about["html"], field in about["fields"], field)
                self.assertIn('src="{{picture}}"', about["html"])
                self.assertNotIn("http", about["html"])
                self.assertIn(name, text_overlay.template_guide())
                _, error = text_overlay.validate_text(name, {"title": "x"}, None, None, None)
                self.assertIsNone(error)
        for files in drawing_page.FONTS.values():
            for _, font in files:
                self.assertTrue((drawing_page.FONT_DIR / f"{font}.ttf").is_file())

    def test_wrong_requests_say_what_is_right(self) -> None:
        cases = [
            (("nope", {"title": "x"}, None, None, None), "cover"),
            (("cover", {}, None, None, None), "title is required"),
            (("cover", {"title": " \n "}, None, None, None), "title is required"),
            (("quote", {"title": "x", "label": "y"}, None, None, None), "has no label"),
            (("cover", {"title": "x"}, ["a"], None, None), "has no points"),
            (("list", {"title": "x"}, ["a"] * 7, None, None), "at most 6"),
            (("list", {"title": "x"}, "a", None, None), "list of texts"),
            (("list", {"title": "ก" * 41}, ["ข" * 31, "ok"], None, None), "title 41 letters (at most 40); point 1 31 letters (at most 30)"),
            (("list", {"title": "x"}, ["y" * 46], None, None), "point 1 46 letters (at most 45)"),
            (("cover", {"title": "x" * 161}, None, None, None), "161 letters"),
            (("cover", {"title": "x"}, None, "left", None), "bottom, top"),
            (("cover", {"title": "x"}, None, None, "red;}"), "#RRGGBB"),
        ]
        for arguments, part in cases:
            with self.subTest(part=part):
                request, error = text_overlay.validate_text(*arguments)
                self.assertIsNone(request)
                self.assertIn(part, str(error))

    def test_a_star_without_a_partner_is_not_printed(self) -> None:
        for given, expected in (("ใคร*ถ้ำ?", "ใคร*ถ้ำ?*"), ("*a* b", "*a* b"), ("**bold** x", "bold x"), ("a*b\nc", "a*b*\nc"), ("5 *", "5 ")):
            request, _ = text_overlay.validate_text("cover", {"title": given}, None, None, None)
            self.assertEqual(request["fields"]["title"], expected)

    def test_a_small_picture_is_enlarged_and_a_huge_one_reduced(self) -> None:
        self.assertEqual(text_overlay.output_size(1024, 1024), (1080, 1080))
        self.assertEqual(text_overlay.output_size(1280, 720), (1920, 1080))
        self.assertEqual(text_overlay.output_size(1500, 1200), (1500, 1200))
        self.assertEqual(max(text_overlay.output_size(6000, 4000)), 3000)


class Errors(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.picture = self.folder / "in.png"
        Image.new("RGB", (640, 480), (40, 90, 160)).save(self.picture)
        patcher = mock.patch.object(image_runtime, "GENERATED_DIR", self.folder / "generated")
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_missing_browser_and_missing_picture_are_plain_errors(self) -> None:
        with mock.patch.object(text_overlay, "_draw", side_effect=RuntimeError("Executable doesn't exist at /x")):
            result = await text_overlay.add_text(str(self.picture), "cover", "x")
        self.assertEqual((result["ok"], result["error_type"]), (False, "dependency_error"))
        self.assertIn("playwright install chromium", str(result))
        for path in ("in.png", str(self.folder / "none.png"), ""):
            self.assertFalse((await text_overlay.add_text(path, "cover", "x"))["ok"])

        async def slow(*_arguments):
            await asyncio.sleep(5)

        with mock.patch.object(text_overlay, "_draw", slow):
            self.assertEqual((await text_overlay.add_text(str(self.picture), "cover", "x", timeout_seconds=0.05))["error_type"], "timeout")
        self.assertEqual(list((self.folder / "generated").glob("*")) if (self.folder / "generated").exists() else [], [])

    @unittest.skipUnless(BROWSER, "the browser of Playwright is not installed")
    async def test_every_template_changes_a_copy_in_every_shape(self) -> None:
        before = self.picture.read_bytes()
        for size in ((640, 480), (480, 640)):
            Image.new("RGB", size, (40, 90, 160)).save(self.picture)
            before = self.picture.read_bytes()
            for name, about in text_overlay.TEMPLATES.items():
                fields = {field: f"ข้อความทดสอบ {field}" for field in about["fields"] if field != "points"}
                points = ["หนึ่ง", "สอง"] if "points" in about["fields"] else None
                with self.subTest(template=name, size=size):
                    result = await text_overlay.add_text(str(self.picture), name, points=points, **fields)
                    self.assertTrue(result["ok"], result)
                    output = Path(str(result["output_path"]))
                    self.assertEqual(output.parent, (self.folder / "generated").resolve())
                    with Image.open(output) as drawn:
                        width, height = text_overlay.output_size(*size)
                        self.assertEqual(drawn.width, width)
                        self.assertTrue(drawn.height > height if name == "caption" else drawn.height == height)
                        self.assertGreater(len(set(drawn.convert("RGB").resize((90, 90)).getdata())), 20)
            self.assertEqual(self.picture.read_bytes(), before)

    @unittest.skipUnless(BROWSER, "the browser of Playwright is not installed")
    async def test_the_words_go_where_they_hide_no_person(self) -> None:
        wide = Image.new("RGB", (1280, 720), (40, 90, 160))
        wide.save(self.picture)
        person = lambda x, y: [{"box": [x, y, 0.2, 0.5], "weight": 2, "human": True}]
        for template, subjects, position, expected in (
            ("thumbnail", [], None, "left"),
            ("thumbnail", person(0.1, 0.25), None, "right"),
            ("thumbnail", person(0.75, 0.25), None, "left"),
            ("cover", person(0.1, 0.5), None, "top"),
            ("cover", person(0.1, 0.5), "bottom", "bottom"),
        ):
            with self.subTest(template=template, position=position), mock.patch.object(text_overlay, "find_subjects", return_value=subjects):
                result = await text_overlay.add_text(str(self.picture), template, "อะไรอยู่ในถ้ำ", subtitle="ตอนแรก", position=position)
                self.assertEqual(result["position"], expected)
                self.assertEqual("cover a person" in str(result.get("note")), position is not None)

    @unittest.skipUnless(BROWSER, "the browser of Playwright is not installed")
    async def test_text_is_text_and_too_much_of_it_is_refused(self) -> None:
        request, _ = text_overlay.validate_text("cover", {"title": "<img src=//a.b onerror=alert(1)>"}, None, None, None)
        shot, laid_out = await text_overlay._draw(request, Image.new("RGB", (1080, 1080), (0, 0, 0)))
        self.assertGreater(laid_out["scale"], 0)
        self.assertGreater(max(Image.open(io.BytesIO(shot)).convert("L").getdata()), 200)
        result = await text_overlay.add_text(str(self.picture), "thumbnail", "W" * 40)
        self.assertFalse(result["ok"])
        self.assertIn("there is room for about", str(result))
        long_text = "การเดินป่าในฤดูหนาวต้องเตรียมตัวให้พร้อมทั้งร่างกายและอุปกรณ์ เพราะอากาศบนยอดเขาหนาวกว่าที่คิดและเปลี่ยนแปลงได้ตลอดเวลาทั้งวันและคืน"
        self.assertFalse((await text_overlay.add_text(str(self.picture), "thumbnail", long_text))["ok"])
        self.assertTrue((await text_overlay.add_text(str(self.picture), "caption", "เดินป่าหน้าหนาว", long_text))["ok"])
        self.assertEqual(text_overlay._letters("น้ำ*ที่นี่*"), 4)


if __name__ == "__main__":
    unittest.main()
