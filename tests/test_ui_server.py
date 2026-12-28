from __future__ import annotations

import asyncio
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import ui_server  # noqa: E402

BROWSER = (Path.home() / "Library/Caches/ms-playwright").is_dir() and importlib.util.find_spec("playwright") is not None


class UIServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.work_dir = Path(self.temp_dir.name) / "work"
        self.generated_dir = self.work_dir / "generated"
        self.meta_path = self.work_dir / "gallery_meta.json"
        self.ui_dir = Path(self.temp_dir.name) / "ui"
        self.index_html = self.ui_dir / "index.html"

        self.generated_dir.mkdir(parents=True, exist_ok=True)
        self.ui_dir.mkdir(parents=True, exist_ok=True)
        self.index_html.write_text("<html><body>MCP-imageGen Studio Test</body></html>", encoding="utf-8")

        self.patchers = [
            patch.object(ui_server, "GENERATED_DIR", self.generated_dir),
            patch.object(ui_server, "GALLERY_META_PATH", self.meta_path),
            patch.object(ui_server, "REFERENCE_DIR", self.work_dir / "references"),
            patch.object(ui_server, "UI_DIR", self.ui_dir),
            patch.object(ui_server, "INDEX_HTML_PATH", self.index_html),
        ]
        for p in self.patchers:
            p.start()
            self.addCleanup(p.stop)

        self.app = ui_server.create_app()
        self.client = TestClient(self.app, base_url="http://127.0.0.1:7860")

    def _create_sample_png(self, name: str, width: int = 768, height: int = 768) -> Path:
        img_path = self.generated_dir / name
        image = Image.new("RGB", (width, height), color=(100, 150, 200))
        image.save(img_path, format="PNG")
        return img_path

    def test_serve_index_html(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("MCP-imageGen Studio Test", response.text)

    def test_status_endpoint(self) -> None:
        self._create_sample_png("img1.png", 512, 512)
        with patch.object(ui_server.image_runtime, "check_snapshot_ready", return_value=(True, "ready")):
            response = self.client.get("/api/status")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertTrue(data["ok"])
            self.assertTrue(data["ready"])
            self.assertEqual(data["total_images"], 1)

    def test_gallery_auto_indexes_disk_pngs(self) -> None:
        self._create_sample_png("sample1.png", 768, 768)
        self._create_sample_png("sample2.png", 1024, 768)

        response = self.client.get("/api/images")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["count"], 2)

        filenames = [img["filename"] for img in data["images"]]
        self.assertIn("sample1.png", filenames)
        self.assertIn("sample2.png", filenames)

        meta = ui_server._load_raw_gallery_meta()
        self.assertIn("sample1.png", meta)
        self.assertEqual(meta["sample1.png"]["width"], 768)
        self.assertEqual(meta["sample2.png"]["width"], 1024)

    def test_serve_image_and_security_traversal(self) -> None:
        img_path = self._create_sample_png("valid.png", 768, 768)

        resp = self.client.get("/api/images/valid.png")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "image/png")

        resp_404 = self.client.get("/api/images/missing.png")
        self.assertEqual(resp_404.status_code, 404)

        resp_bad = self.client.get("/api/images/../escape.png")
        self.assertIn(resp_bad.status_code, (400, 404))

    def test_delete_image(self) -> None:
        img_path = self._create_sample_png("to_delete.png", 768, 768)
        ui_server.record_generated_image(
            filename="to_delete.png",
            prompt="Test prompt",
            width=1024,
            height=1024,
            steps=25,
            seed=42,
            wall_time_seconds=1.2,
            max_rss_bytes=1000,
        )
        self.assertTrue(img_path.is_file())

        resp = self.client.delete("/api/images/to_delete.png")
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(img_path.is_file())

        meta = ui_server._load_raw_gallery_meta()
        self.assertNotIn("to_delete.png", meta)

    def test_generate_endpoint_success(self) -> None:
        sample_png = self._create_sample_png("gen_12345.png", 1280, 720)
        fake_result = {
            "ok": True,
            "status": "completed",
            "output_path": str(sample_png),
            "width": 1280,
            "height": 720,
            "steps": 25,
            "seed": 1234,
            "wall_time_seconds": 180.0,
            "max_rss_bytes": 5000000,
        }

        with patch.object(ui_server.image_runtime, "generate_image", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = fake_result
            resp = self.client.post(
                "/api/generate",
                json={
                    "prompt": "A scenic landscape",
                    "aspect_ratio": "16:9",
                    "steps": 25,
                    "seed": 1234,
                },
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(mock_gen.await_args.kwargs["aspect_ratio"], "16:9")
            self.assertEqual(mock_gen.await_args.kwargs["count"], 1)
            data = resp.json()
            self.assertTrue(data["ok"])
            self.assertEqual(data["image"]["filename"], "gen_12345.png")
            self.assertEqual(data["image"]["seed"], 1234)
            self.assertEqual(len(data["images"]), 1)

            # Check gallery persistence
            meta = ui_server._load_raw_gallery_meta()
            self.assertIn("gen_12345.png", meta)
            self.assertEqual(meta["gen_12345.png"]["prompt"], "A scenic landscape")
            self.assertEqual(meta["gen_12345.png"]["width"], 1280)

    def test_generate_endpoint_defaults_to_square_and_25_steps(self) -> None:
        sample_png = self._create_sample_png("sq.png", 1024, 1024)
        fake_result = {
            "ok": True, "status": "completed", "output_path": str(sample_png),
            "width": 1024, "height": 1024, "steps": 25, "seed": 5,
            "wall_time_seconds": 1.0, "max_rss_bytes": 1,
        }
        with patch.object(ui_server.image_runtime, "generate_image", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = fake_result
            resp = self.client.post("/api/generate", json={"prompt": "A teapot"})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(mock_gen.await_args.kwargs["aspect_ratio"], "1:1")
            self.assertEqual(mock_gen.await_args.kwargs["steps"], 25)

    def test_generate_endpoint_passes_the_quality_and_rejects_others(self) -> None:
        mock_gen = AsyncMock(return_value={"ok": False, "error_type": "worker_error", "error": "x"})
        with patch.object(ui_server.image_runtime, "generate_image", new=mock_gen):
            for body, expected in (({}, "quick"), ({"quality": "standard"}, "standard"), ({"quality": "high"}, "high")):
                self.client.post("/api/generate", json={"prompt": "x", **body})
                self.assertEqual(mock_gen.await_args.kwargs["quality"], expected)
            mock_gen.reset_mock()
            self.assertEqual(self.client.post("/api/generate", json={"prompt": "x", "quality": "best"}).status_code, 422)
            mock_gen.assert_not_awaited()

    def test_continue_takes_a_gallery_picture_only(self) -> None:
        name = "c" * 32 + ".png"
        Image.new("RGB", (64, 64)).save(ui_server.GENERATED_DIR / name)
        mock_gen = AsyncMock(return_value={"ok": False, "error_type": "worker_error", "error": "x"})
        with patch.object(ui_server.image_runtime, "generate_image", new=mock_gen):
            self.client.post("/api/generate", json={"continue_filenames": [name, name]})
            self.assertEqual(mock_gen.await_args.kwargs["continue_from"], [str((ui_server.GENERATED_DIR / name).resolve())] * 2)
            self.assertIsNone(mock_gen.await_args.kwargs["prompt"])
            mock_gen.reset_mock()
            for bad in ("../x.png", "/etc/hosts", "missing.png", "a/b.png"):
                for url in ("/api/generate", "/api/generate/stream"):
                    self.assertEqual(self.client.post(url, json={"continue_filenames": [name, bad]}).status_code, 400, bad)
            self.assertEqual(self.client.post("/api/generate", json={"continue_filenames": [name] * 6}).status_code, 422)
            mock_gen.assert_not_awaited()

    def test_generate_endpoint_rejects_out_of_range_steps(self) -> None:
        for bad in (2, 24, 41):
            resp = self.client.post("/api/generate", json={"prompt": "x", "steps": bad})
            self.assertEqual(resp.status_code, 422)

    def test_no_other_web_site_may_use_the_page(self) -> None:
        for headers in ({"origin": "https://example.com"}, {"origin": "null"}, {"host": "pictures.example.com"}, {"origin": "http://127.0.0.1:9999"}):
            self.assertEqual(self.client.get("/api/status", headers=headers).status_code, 403, headers)
            self.assertEqual(self.client.delete("/api/images/x.png", headers=headers).status_code, 403, headers)
        self.assertEqual(self.client.get("/api/status", headers={"origin": "http://127.0.0.1:7860"}).status_code, 200)

    def test_unknown_aspect_ratio_is_rejected_by_the_runtime_with_a_400(self) -> None:
        error = {"ok": False, "status": "error", "error_type": "validation_error", "error": "bad ratio"}
        with patch.object(ui_server.image_runtime, "generate_image", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = error
            resp = self.client.post("/api/generate", json={"prompt": "x", "aspect_ratio": "21:9"})
        self.assertEqual(resp.status_code, 400)

    def test_status_endpoint_lists_the_aspect_ratios(self) -> None:
        with patch.object(ui_server.image_runtime, "check_snapshot_ready", return_value=(True, "ready")):
            data = self.client.get("/api/status").json()
        self.assertEqual(data["aspect_ratios"]["16:9"], [1280, 720])
        self.assertEqual(data["default_steps"], 25)

    def test_generate_endpoint_busy_maps_to_503(self) -> None:
        fake_busy = {
            "ok": False,
            "status": "error",
            "error_type": "busy",
            "error": "Timed out waiting for lock.",
        }
        with patch.object(ui_server.image_runtime, "generate_image", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = fake_busy
            resp = self.client.post(
                "/api/generate",
                json={"prompt": "A scenic landscape"},
            )
            self.assertEqual(resp.status_code, 503)
            self.assertFalse(resp.json()["ok"])

    def _batch_side_effect(self, seeds: list[int], *, stop_with: dict | None = None):
        """A fake runtime that renders len(seeds) images, handing each to on_image like the real queue."""
        pngs = [self._create_sample_png(f"batch_{seed}.png", 1024, 1024) for seed in seeds]

        async def fake(*_: object, on_image: object = None, **kwargs: object) -> dict[str, object]:
            images = []
            for seed, png in zip(seeds, pngs):
                item = {
                    "ok": True, "status": "completed", "output_path": str(png), "width": 1024,
                    "height": 1024, "steps": 25, "seed": seed, "wall_time_seconds": 2.0, "max_rss_bytes": 7,
                }
                images.append(item)
                await on_image(item)  # type: ignore[misc]
            result: dict[str, object] = {
                "ok": True, "status": "partial" if stop_with else "completed",
                "count_requested": kwargs["count"], "count_completed": len(images),
                "output_path": images[0]["output_path"], "images": images, "steps": 25, "seed": seeds[0],
            }
            if stop_with:
                result["stopped_because"] = stop_with
            return result

        return fake

    def _sse_events(self, resp) -> list[dict]:
        return [json.loads(line[6:]) for line in resp.text.split("\n\n") if line.startswith("data: ")]

    def test_count_must_be_one_to_five(self) -> None:
        for bad in (0, 6, -1):
            resp = self.client.post("/api/generate", json={"prompt": "x", "count": bad})
            self.assertEqual(resp.status_code, 422, bad)
        with patch.object(ui_server.image_runtime, "generate_image", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = {"ok": False, "error_type": "validation_error", "error": "x"}
            self.client.post("/api/generate", json={"prompt": "x", "count": 5})
        self.assertEqual(mock_gen.await_args.kwargs["count"], 5)

    def test_stream_announces_each_image_as_it_finishes_then_completes(self) -> None:
        fake = self._batch_side_effect([11, 12, 13])
        with patch.object(ui_server.image_runtime, "generate_image", new=fake):
            resp = self.client.post("/api/generate/stream", json={"prompt": "A teapot", "count": 3})
        self.assertEqual(resp.status_code, 200)
        events = [e for e in self._sse_events(resp) if e["type"] in ("image", "completed", "error")]
        self.assertEqual([e["type"] for e in events], ["image", "image", "image", "completed"])
        self.assertEqual([(e["index"], e["count"]) for e in events[:3]], [(1, 3), (2, 3), (3, 3)])
        self.assertEqual([e["image"]["seed"] for e in events[:3]], [11, 12, 13])
        done = events[3]
        self.assertEqual(done["status"], "completed")
        self.assertEqual((done["count_requested"], done["count_completed"]), (3, 3))
        self.assertEqual([i["seed"] for i in done["images"]], [11, 12, 13])
        self.assertEqual(done["image"]["seed"], 11)
        meta = ui_server._load_raw_gallery_meta()
        self.assertEqual({"batch_11.png", "batch_12.png", "batch_13.png"} - set(meta), set())
        self.assertTrue(all(meta[f"batch_{n}.png"]["prompt"] == "A teapot" for n in (11, 12, 13)))

    def test_stream_sends_the_preview_of_a_step_inside_the_event(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            preview = Path(folder) / "a.jpg"
            preview.write_bytes(b"jpeg")

            async def fake(*_: object, progress=None, **__: object) -> dict[str, object]:
                await progress(43, f"กำลังสร้างภาพ 1/4\npreview-ready: {preview}")
                await progress(59, "กำลังสร้างภาพ 2/4\npreview-ready: /gone.jpg")
                return {"ok": False, "error_type": "worker_error", "error": "x"}

            with patch.object(ui_server.image_runtime, "generate_image", new=fake):
                resp = self.client.post("/api/generate/stream", json={"prompt": "x"})
        events = [e for e in self._sse_events(resp) if e["type"] in ("progress", "preview")]
        self.assertEqual([e["type"] for e in events], ["progress", "preview", "progress"])
        self.assertEqual([e["message"] for e in events], ["กำลังสร้างภาพ 1/4", "กำลังสร้างภาพ 1/4", "กำลังสร้างภาพ 2/4"])
        self.assertEqual(events[1]["image"], "data:image/jpeg;base64,anBlZw==")

    def test_partial_batch_keeps_the_finished_images_and_says_so(self) -> None:
        fake = self._batch_side_effect([21, 22], stop_with={"error_type": "worker_error", "error": "boom"})
        with patch.object(ui_server.image_runtime, "generate_image", new=fake):
            resp = self.client.post("/api/generate", json={"prompt": "x", "count": 4})
        data = resp.json()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(data["status"], "partial")
        self.assertEqual(len(data["images"]), 2)
        self.assertEqual(data["result"]["stopped_because"]["error"], "boom")

    def test_images_the_callback_missed_are_still_recorded(self) -> None:
        pngs = [self._create_sample_png(f"late_{n}.png", 1024, 1024) for n in (1, 2)]
        images = [
            {"output_path": str(p), "seed": n, "width": 1024, "height": 1024, "wall_time_seconds": 1.0, "max_rss_bytes": 1}
            for n, p in enumerate(pngs, start=1)
        ]
        result = {"ok": True, "status": "completed", "output_path": images[0]["output_path"], "images": images, "steps": 25}
        with patch.object(ui_server.image_runtime, "generate_image", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = result  # never calls on_image
            data = self.client.post("/api/generate", json={"prompt": "x", "count": 2}).json()
        self.assertEqual([i["filename"] for i in data["images"]], ["late_1.png", "late_2.png"])
        self.assertEqual({"late_1.png", "late_2.png"} - set(ui_server._load_raw_gallery_meta()), set())

    def test_prompts_mode_records_each_image_with_its_own_prompt(self) -> None:
        texts = ["a red apple", "a blue boat", "a green door"]
        pngs = [self._create_sample_png(f"p_{n}.png", 1024, 1024) for n in range(3)]

        async def fake(*_: object, on_image: object = None, **kwargs: object) -> dict[str, object]:
            assert kwargs["prompts"] == texts and kwargs.get("prompt") is None and kwargs["count"] == 1
            images = []
            for n, (text, png) in enumerate(zip(texts, pngs)):
                item = {"ok": True, "status": "completed", "output_path": str(png), "prompt": text, "width": 1024,
                        "height": 1024, "steps": 25, "seed": 10 + n, "wall_time_seconds": 2.0, "max_rss_bytes": 7}
                images.append(item)
                await on_image(item)  # type: ignore[misc]
            return {"ok": True, "status": "completed", "count_requested": 3, "count_completed": 3,
                    "output_path": images[0]["output_path"], "images": images, "steps": 25, "seed": 10}

        with patch.object(ui_server.image_runtime, "generate_image", new=fake):
            resp = self.client.post("/api/generate/stream", json={"prompts": texts})
        events = [e for e in self._sse_events(resp) if e["type"] in ("image", "completed", "error")]
        self.assertEqual([e["type"] for e in events], ["image", "image", "image", "completed"])
        self.assertEqual([e["count"] for e in events[:3]], [3, 3, 3])  # the total is the number of prompts
        self.assertEqual([e["image"]["prompt"] for e in events[:3]], texts)
        self.assertEqual(events[3]["count_requested"], 3)
        meta = ui_server._load_raw_gallery_meta()
        self.assertEqual([meta[f"p_{n}.png"]["prompt"] for n in range(3)], texts)

    def test_prompts_are_forwarded_and_a_prompt_is_not_required(self) -> None:
        with patch.object(ui_server.image_runtime, "generate_image", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = {"ok": False, "error_type": "validation_error", "error": "x"}
            resp = self.client.post("/api/generate", json={"prompts": ["one", "two"], "aspect_ratio": "16:9"})
        self.assertEqual(resp.status_code, 400)  # not a 422: the request model accepts prompts alone
        self.assertEqual(mock_gen.await_args.kwargs["prompts"], ["one", "two"])
        self.assertIsNone(mock_gen.await_args.kwargs["prompt"])
        self.assertEqual(mock_gen.await_args.kwargs["aspect_ratio"], "16:9")


    # ── reference mode: ONE reference picture ──────────────────────────────────────────────────────────────

    def _png_bytes(self, size=(640, 480)) -> bytes:
        import io

        buffer = io.BytesIO()
        Image.new("RGB", size, color=(40, 50, 60)).save(buffer, format="PNG")
        return buffer.getvalue()

    def _upload(self, name: str = "me.png", body: bytes | None = None):
        return self.client.post("/api/reference", content=self._png_bytes() if body is None else body, headers={"x-file-name": name})

    def test_a_reference_upload_is_stored_validated_and_served_back(self) -> None:
        resp = self._upload()
        self.assertEqual(resp.status_code, 200, resp.text)
        reference_id = resp.json()["reference_id"]
        self.assertRegex(reference_id, r"^[0-9a-f]{32}\.png$")
        self.assertTrue((self.work_dir / "references" / reference_id).is_file())
        served = self.client.get(f"/api/reference/{reference_id}")
        self.assertEqual((served.status_code, served.headers["content-type"]), (200, "image/png"))
        self.assertEqual(self.client.get("/api/reference/not-a-valid-id.png").status_code, 400)
        self.assertEqual(self.client.get("/api/reference/" + "0" * 32 + ".png").status_code, 404)

    def test_a_bad_reference_upload_is_refused_and_leaves_nothing_behind(self) -> None:
        cases = [("me.gif", self._png_bytes()), ("me.png", b""), ("me.png", b"this is not a picture"), ("noext", self._png_bytes())]
        for name, body in cases:
            resp = self._upload(name, body)
            self.assertEqual(resp.status_code, 400, (name, resp.text))
            self.assertFalse(resp.json()["ok"])
        directory = self.work_dir / "references"
        self.assertEqual(list(directory.iterdir()) if directory.exists() else [], [])

    def test_an_oversized_reference_upload_is_cut_off_at_the_input_cap(self) -> None:
        with patch.object(ui_server.image_runtime, "MAX_INPUT_BYTES", 1000):
            resp = self._upload(body=self._png_bytes((800, 800)))
        self.assertEqual(resp.status_code, 413)
        directory = self.work_dir / "references"
        self.assertEqual(list(directory.iterdir()) if directory.exists() else [], [])   # nothing was left behind

    def test_only_the_newest_few_reference_uploads_are_kept(self) -> None:
        with patch.object(ui_server, "REFERENCE_KEEP", 3):
            for index in range(5):
                self.assertEqual(self._upload(f"p{index}.png").status_code, 200)
        self.assertEqual(len(list((self.work_dir / "references").iterdir())), 3)

    def _generate_with(self, **body):
        sample = self._create_sample_png("ref_result.png", 1024, 576)
        fake = {"ok": True, "status": "completed", "output_path": str(sample), "width": 1024, "height": 576,
                "steps": 25, "seed": 1, "wall_time_seconds": 200.0, "max_rss_bytes": 9, "mode": "reference"}
        with patch.object(ui_server.image_runtime, "generate_image", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = fake
            resp = self.client.post("/api/generate", json={"prompt": "The same woman on a beach.", "aspect_ratio": "16:9", **body})
        return resp, mock_gen

    def test_an_uploaded_reference_reaches_the_runtime_as_one_absolute_path_and_is_tagged_in_the_gallery(self) -> None:
        reference_id = self._upload().json()["reference_id"]
        resp, mock_gen = self._generate_with(reference_id=reference_id)
        self.assertEqual(resp.status_code, 200, resp.text)
        path = mock_gen.await_args.kwargs["reference_image"]
        self.assertEqual(path, str((self.work_dir / "references" / reference_id).resolve()))
        self.assertEqual(mock_gen.await_args.kwargs["count"], 1)
        self.assertEqual(ui_server._load_raw_gallery_meta()["ref_result.png"]["reference"], "upload")

    def test_a_gallery_picture_can_be_the_reference(self) -> None:
        self._create_sample_png("source_pic.png")
        resp, mock_gen = self._generate_with(reference_filename="source_pic.png")
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(mock_gen.await_args.kwargs["reference_image"], str((self.generated_dir / "source_pic.png").resolve()))
        self.assertEqual(ui_server._load_raw_gallery_meta()["ref_result.png"]["reference"], "source_pic.png")

    def test_unusable_references_are_refused_before_the_runtime_runs(self) -> None:
        reference_id = self._upload().json()["reference_id"]
        self._create_sample_png("source_pic.png")
        bad = [
            {"reference_id": reference_id, "reference_filename": "source_pic.png"},          # two pictures
            {"reference_id": reference_id, "count": 2},                                       # a queue
            {"reference_id": reference_id, "prompts": ["a", "b"]},                            # a multi-prompt queue
            {"reference_id": "../../etc/passwd"}, {"reference_id": "0" * 32 + ".png"},         # invalid / gone
            {"reference_filename": "../ui_server.py"}, {"reference_filename": "nope.png"},    # traversal / gone
            {"reference_filename": "a/b.png"},
        ]
        for body in bad:
            resp, mock_gen = self._generate_with(**body)
            self.assertEqual(resp.status_code, 400, (body, resp.text))
            self.assertEqual(resp.json()["error_type"], "validation_error")
            mock_gen.assert_not_awaited()

    def test_the_stream_route_forwards_the_reference_too(self) -> None:
        reference_id = self._upload().json()["reference_id"]
        sample = self._create_sample_png("stream_result.png", 768, 768)
        fake = {"ok": True, "status": "completed", "output_path": str(sample), "width": 768, "height": 768, "steps": 25,
                "seed": 2, "wall_time_seconds": 1.0, "max_rss_bytes": 9}
        with patch.object(ui_server.image_runtime, "generate_image", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = fake
            resp = self.client.post("/api/generate/stream", json={"prompt": "x", "reference_id": reference_id})
            self.assertEqual(resp.status_code, 200)
        self.assertTrue(mock_gen.await_args.kwargs["reference_image"].endswith(reference_id))
        bad = self.client.post("/api/generate/stream", json={"prompt": "x", "reference_id": reference_id, "count": 2})
        self.assertEqual(bad.status_code, 400)

    def _text_client(self):
        for name, value in (("GENERATED_DIR", self.generated_dir),):
            p = patch.object(ui_server.image_runtime, name, value)
            p.start()
            self.addCleanup(p.stop)
        self._create_sample_png("base.png", 1024, 1024)
        return {"reference_filename": "base.png", "template": "cover", "title": "สวัสดี"}

    def test_every_template_is_offered_with_thai_names(self) -> None:
        body = self.client.get("/api/text/templates").json()
        self.assertEqual({t["id"] for t in body["templates"]}, set(ui_server.text_overlay.TEMPLATES))
        for template in body["templates"]:
            for shown in (template["name"], template["use"], *template["fields"].values()):
                self.assertRegex(shown, "[ก-๙]", template["id"])

    @unittest.skipUnless(BROWSER, "the browser of Playwright is not installed")
    def test_text_is_shown_first_and_stored_only_when_asked(self) -> None:
        request = self._text_client()
        shown = self.client.post("/api/text", json={**request, "preview": True}).json()
        self.assertTrue(shown["image"].startswith("data:image/jpeg;base64,"), shown)
        self.assertEqual((shown["position"], shown["small"]), ("bottom", False))
        self.assertEqual([p.name for p in self.generated_dir.glob("*.png")], ["base.png"])
        made = self.client.post("/api/text", json={**request, "position": "top", "color": "red"}).json()["image"]
        self.assertEqual(made["text"], {"template": "cover", "title": "สวัสดี", "position": "top", "color": "red"})
        self.assertEqual((made["text_on"], made["prompt"]), ({"reference_filename": "base.png"}, "ข้อความ: สวัสดี"))
        refused = self.client.post("/api/generate", json={"continue_filenames": [made["filename"]]})
        self.assertIn("words written on it", refused.json()["error"])

    @unittest.skipUnless(BROWSER, "the browser of Playwright is not installed")
    def test_the_user_may_write_more_than_an_agent(self) -> None:
        request = {**self._text_client(), "title": "คำ" * 40, "preview": True}
        self.assertEqual(self.client.post("/api/text", json=request).status_code, 200)
        refused = self.client.post("/api/text", json={**request, "title": "คำ " * 190})
        self.assertEqual(refused.status_code, 400)
        self.assertIn("ยาวเกิน", refused.json()["error"])

    def test_text_takes_only_pictures_of_this_server(self) -> None:
        request = self._text_client()
        for bad in ({"reference_filename": "../x.png"}, {"reference_filename": None}, {"reference_id": "../../etc/passwd", "reference_filename": None}):
            self.assertEqual(self.client.post("/api/text", json={**request, **bad}).status_code, 400, bad)

    def test_the_page_offers_exactly_one_reference_picture_input(self) -> None:
        html = (PROJECT_DIR / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertRegex(html, r'<input type="file" id="referenceFile" accept="image/png,image/jpeg,image/webp"')
        self.assertNotRegex(html, r'id="referenceFile"[^>]*\bmultiple\b')   # never a multi-file picker
        for needle in ("/api/reference", "useActiveAsReference", "useModalAsReference", "reference_filename", "reference_id"):
            self.assertIn(needle, html)


if __name__ == "__main__":
    unittest.main()
