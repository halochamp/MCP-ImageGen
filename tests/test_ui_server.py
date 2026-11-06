from __future__ import annotations

import asyncio
from datetime import datetime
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
            patch.object(ui_server, "UI_DIR", self.ui_dir),
            patch.object(ui_server, "INDEX_HTML_PATH", self.index_html),
        ]
        for p in self.patchers:
            p.start()
            self.addCleanup(p.stop)

        self.app = ui_server.create_app()
        self.client = TestClient(self.app)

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
            self.assertNotIn("count", mock_gen.await_args.kwargs)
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

    def test_generate_endpoint_rejects_out_of_range_steps(self) -> None:
        for bad in (2, 24, 41):
            resp = self.client.post("/api/generate", json={"prompt": "x", "steps": bad})
            self.assertEqual(resp.status_code, 422)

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


if __name__ == "__main__":
    unittest.main()
