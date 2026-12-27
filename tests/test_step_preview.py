from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "tests"))

import image_runtime  # noqa: E402
import step_preview  # noqa: E402
from test_image_runtime import OK_LINE, _FakeProcess, _request  # noqa: E402


class StepPreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        import mlx.core as mx

        self.mx = mx
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "a.jpg"
        self.config = SimpleNamespace(width=96, height=64, scheduler=SimpleNamespace(sigmas=mx.array([1.0, 0.7, 0.0])))
        rng = np.random.default_rng(1)
        self.end, self.noise = (rng.normal(size=(1, 24, 64)).astype(np.float32) for _ in range(2))

    def _at(self, sigma: float):
        return self.mx.array((1 - sigma) * self.end + sigma * self.noise)

    def test_every_step_shows_where_a_straight_path_ends(self) -> None:
        preview = step_preview.StepPreview(self.path)
        preview.call_before_loop(1, "p", self._at(1.0), self.config)
        shown = []
        for t, sigma in enumerate((0.7, 0.0)):
            preview.call_in_loop(t, 1, "p", self._at(sigma), self.config, None)
            self.assertTrue(preview.ready)
            with Image.open(self.path) as picture:
                self.assertEqual(picture.size, (48, 32))  # half of 96 x 64
                shown.append(np.asarray(picture).astype(int))
        self.assertLessEqual(np.abs(shown[0] - shown[1]).max(), 2)  # the first step already names the end
        self.assertFalse(self.path.with_suffix(".part").exists())

    def test_a_failure_ends_the_previews_and_nothing_else(self) -> None:
        preview = step_preview.StepPreview(self.path)
        preview.call_before_loop(1, "p", self._at(1.0), self.config)
        with patch.object(step_preview, "MATRIX_PATH", Path("/nowhere.npy")), contextlib.redirect_stderr(io.StringIO()) as err:
            preview.call_in_loop(0, 1, "p", self._at(0.7), self.config, None)
            preview.call_in_loop(1, 1, "p", self._at(0.0), self.config, None)
        self.assertEqual((preview.ready, self.path.exists(), err.getvalue().count("preview stopped")), (False, False, 1))

    def test_without_a_path_it_does_nothing(self) -> None:
        preview = step_preview.StepPreview(None)
        preview.call_before_loop(1, "p", None, None)
        preview.call_in_loop(0, 1, "p", None, None, None)
        self.assertFalse(preview.ready)


class RuntimePreviewTests(unittest.TestCase):
    def _run(self, progress):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        previews = Path(folder.name) / "previews"
        step = {"event": "progress", "stage": "denoising", "step": 1, "total": 4, "preview": True}
        process = _FakeProcess(lines=[(json.dumps(step) + "\n").encode(), OK_LINE])

        async def run():
            with patch.object(image_runtime, "PREVIEW_DIR", previews), patch.object(
                image_runtime.asyncio, "create_subprocess_exec", new=AsyncMock(return_value=process)
            ):
                return await image_runtime._run_worker(
                    _request(Path(folder.name) / "abc.png"), timeout_seconds=1, progress=progress
                )

        self.assertTrue(asyncio.run(run())["ok"])
        return previews, json.loads(process.stdin.data)

    def test_the_progress_message_names_the_preview_which_is_gone_afterwards(self) -> None:
        messages = []

        async def progress(_value: float, message: str) -> None:
            text, preview = image_runtime.split_preview(message)
            messages.append((text, preview))
            assert preview is not None
            preview.write_bytes(b"x")  # what the worker leaves

        previews, request = self._run(progress)
        self.assertEqual(messages, [("กำลังสร้างภาพ 1/4", previews.resolve() / "abc.jpg")])
        self.assertEqual(request["preview"], str(previews.resolve() / "abc.jpg"))
        self.assertEqual(list(previews.iterdir()), [])

    def test_nobody_listens_no_preview_is_made(self) -> None:
        previews, request = self._run(None)
        self.assertNotIn("preview", request)
        self.assertFalse(previews.exists())

    def test_the_preview_line_survives_the_queue_prefix(self) -> None:
        got = []

        async def progress(_value: float, message: str) -> None:
            got.append(image_runtime.split_preview(message))

        scaled = image_runtime._scaled_progress(progress, 1, 3)
        asyncio.run(scaled(50, "กำลังสร้างภาพ 2/4\npreview-ready: /x/a b.jpg"))
        self.assertEqual(got, [("ภาพที่ 2/3: กำลังสร้างภาพ 2/4", Path("/x/a b.jpg"))])
        self.assertEqual(image_runtime.split_preview("plain"), ("plain", None))


if __name__ == "__main__":
    unittest.main()
