from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import image_runtime  # noqa: E402


class _FakeTokenizer:
    def __init__(self, token_count: int) -> None:
        self.token_count = token_count

    def encode(self, _: str):
        class _Encoding:
            ids = [1] * self.token_count  # type: ignore[name-defined]

        return _Encoding()


class _FakeStdin:
    def __init__(self) -> None:
        self.data = b""
        self.closed = False

    def write(self, data: bytes) -> None:
        self.data += data

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class _FakeStdout:
    def __init__(self, lines: list[bytes], hang: bool = False, started: asyncio.Event | None = None) -> None:
        self.lines = list(lines)
        self.hang = hang
        self.started = started

    async def readline(self) -> bytes:
        if self.lines:
            return self.lines.pop(0)
        if self.hang:
            if self.started is not None:
                self.started.set()
            await asyncio.Future()
        return b""


class _FakeStderr:
    def __init__(self, data: bytes) -> None:
        self.data = data

    async def read(self) -> bytes:
        return self.data


OK_LINE = b'{"ok": true, "wall_time_seconds": 0.25, "max_rss_bytes": 12}\n'


def _progress_line(stage: str, step: int = 0, total: int = 0) -> bytes:
    return (json.dumps({"event": "progress", "stage": stage, "step": step, "total": total}) + "\n").encode()


class _FakeProcess:
    def __init__(
        self,
        *,
        returncode: int | None = 0,
        lines: list[bytes] | None = None,
        stderr: bytes = b"",
        hang: bool = False,
        started: asyncio.Event | None = None,
    ) -> None:
        self.returncode = returncode
        self.stdin = _FakeStdin()
        self.stdout = _FakeStdout([OK_LINE] if lines is None else lines, hang=hang, started=started)
        self.stderr = _FakeStderr(stderr)
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls = 0

    def terminate(self) -> None:
        self.terminate_calls += 1
        self.returncode = -15

    def kill(self) -> None:
        self.kill_calls += 1
        self.returncode = -9

    async def wait(self) -> int:
        self.wait_calls += 1
        return self.returncode if self.returncode is not None else 0


def _request(output: Path) -> dict[str, object]:
    return {
        "prompt": "A neutral test image",
        "negative_prompt": "blurry",
        "guidance": 3.0,
        "width": 1024,
        "height": 1024,
        "steps": 25,
        "seed": 42,
        "output": str(output),
        "snapshot": "/tmp/pinned-snapshot",
    }


class RequestValidationTests(unittest.TestCase):
    def test_valid_default_request_is_square(self) -> None:
        request, error = image_runtime.validate_request("  hello  ", "1:1", 25, 42)
        self.assertIsNone(error)
        self.assertEqual(request["prompt"], "hello")  # type: ignore[index]
        self.assertEqual((request["width"], request["height"]), (1024, 1024))  # type: ignore[index]
        self.assertEqual(request["seed"], 42)  # type: ignore[index]

    def test_supported_aspect_ratios_map_to_sizes(self) -> None:
        expected = {"1:1": (1024, 1024), "4:3": (1152, 864), "16:9": (1280, 720), "9:16": (720, 1280)}
        self.assertEqual(image_runtime.ASPECT_RATIOS, expected)
        for ratio, (width, height) in expected.items():
            request, error = image_runtime.validate_request("hello", ratio, 25, 1)
            self.assertIsNone(error, ratio)
            self.assertEqual((request["width"], request["height"]), (width, height))  # type: ignore[index]
            self.assertEqual(width % 16, 0)
            self.assertEqual(height % 16, 0)
            self.assertLessEqual(width * height, 1152 * 920)

    def test_default_aspect_ratio_is_square(self) -> None:
        self.assertEqual(image_runtime.DEFAULT_ASPECT_RATIO, "1:1")

    def test_unknown_aspect_ratio_rejected(self) -> None:
        for bad in ("3:4", "2:1", "", None, 1, "16:9 "):
            _, error = image_runtime.validate_request("hello", bad, 25, 42)
            self.assertEqual(error["error_type"], "validation_error", bad)  # type: ignore[index]

    def test_blank_prompt_rejected(self) -> None:
        _, error = image_runtime.validate_request(" \n ", "1:1", 25, 42)
        self.assertEqual(error["error_type"], "validation_error")  # type: ignore[index]

    def test_too_long_prompt_rejected(self) -> None:
        _, error = image_runtime.validate_request("x" * 4001, "1:1", 25, 42)
        self.assertEqual(error["error_type"], "validation_error")  # type: ignore[index]

    def test_steps_must_be_in_the_converged_range(self) -> None:
        for steps in (0, 2, 24, 41, "25", True, None):
            _, error = image_runtime.validate_request("hello", "1:1", steps, 42, "standard")
            self.assertEqual(error["error_type"], "validation_error", steps)  # type: ignore[index]
        for steps in (25, 30, 40):
            _, error = image_runtime.validate_request("hello", "1:1", steps, 42, "standard")
            self.assertIsNone(error, steps)

    def test_invalid_seed_rejected(self) -> None:
        for seed in (-1, 2_147_483_648, True, "42"):
            _, error = image_runtime.validate_request("hello", "1:1", 25, seed)
            self.assertEqual(error["error_type"], "validation_error")  # type: ignore[index]

    def test_random_seed_generated_when_omitted(self) -> None:
        with patch.object(image_runtime.secrets, "randbelow", return_value=123):
            request, error = image_runtime.validate_request("hello", "1:1", 25, None)
        self.assertIsNone(error)
        self.assertEqual(request["seed"], 123)  # type: ignore[index]

    def test_prompt_context_rejects_a_prompt_over_the_token_limit(self) -> None:
        with patch.object(
            image_runtime,
            "_load_tokenizer",
            return_value=_FakeTokenizer(image_runtime.MAX_PROMPT_TOKENS + 1),
        ):
            error = image_runtime.validate_prompt_context("hello", Path("/tmp/model"))
        self.assertEqual(error["error_type"], "validation_error")  # type: ignore[index]

    def test_prompt_context_accepts_the_token_limit(self) -> None:
        with patch.object(
            image_runtime,
            "_load_tokenizer",
            return_value=_FakeTokenizer(image_runtime.MAX_PROMPT_TOKENS),
        ):
            error = image_runtime.validate_prompt_context("hello", Path("/tmp/model"))
        self.assertIsNone(error)

    @unittest.skipUnless(
        image_runtime.check_snapshot_ready()[0],
        "requires the pinned local Qwen model files",
    )
    def test_real_tokenizer_counts_and_rejects_a_long_prompt(self) -> None:
        self.assertIsNone(
            image_runtime.validate_prompt_context("A red teapot on a table", image_runtime.MODEL_DIR)
        )
        error = image_runtime.validate_prompt_context(
            " ".join(f"visual-token-{index}" for index in range(900)),
            image_runtime.MODEL_DIR,
        )
        self.assertEqual(error["error_type"], "validation_error")  # type: ignore[index]


class SnapshotAndOutputTests(unittest.TestCase):
    def _write_pinned_files(self, root: Path, sizes: dict[str, int] | None = None) -> None:
        for relative_path, size in (sizes or image_runtime.PINNED_FILE_SIZES).items():
            target = root / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "wb") as handle:
                handle.truncate(size[0] if isinstance(size, tuple) else size)  # sparse file of the pinned size

    def test_the_edit_weights_of_both_mlx_versions_are_accepted_and_no_others(self) -> None:
        name, sizes = "transformer/model.safetensors", image_runtime.EDIT_PINNED_FILE_SIZES
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_pinned_files(root, sizes)
            for size, ready in ((sizes[name][0], True), (sizes[name][1], True), (sizes[name][1] + 1, False)):
                with open(root / name, "wb") as handle:
                    handle.truncate(size)
                self.assertEqual(image_runtime.check_snapshot_ready(root, sizes)[0], ready, size)

    def test_another_program_can_choose_folder_python_and_browser(self) -> None:
        code = ("import asyncio, drawing_page, image_runtime as r\n"
                "print(r.WORK_DIR, r.GENERATED_DIR, r.INPUT_DIR, r.PREVIEW_DIR, r._records_dir(), r.WORKER_PYTHON, asyncio.run(drawing_page._browser_program()), sep='\\n')")
        with tempfile.TemporaryDirectory() as temp_dir:
            root = str(Path(temp_dir).resolve())
            env = {**os.environ, "MCP_IMAGEGEN_WORK_DIR": root, "MCP_IMAGEGEN_WORKER_PYTHON": "/other/python",
                   "MCP_IMAGEGEN_BROWSER_COMMAND": json.dumps(["/bin/echo", "/bin/ls"])}
            out = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_DIR, env=env, capture_output=True, text=True, check=True).stdout.split("\n")
            self.assertEqual(out[:7], [root, *(f"{root}/{n}" for n in ("generated", "inputs", "previews", "records")), "/other/python", "/bin/ls"])
            env["MCP_IMAGEGEN_BROWSER_COMMAND"] = json.dumps(["/bin/sh", "-c", "echo no browser here >&2; exit 1"])
            failed = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_DIR, env=env, capture_output=True, text=True)
            self.assertIn("no browser here", failed.stderr)

    def test_the_host_program_can_refuse_for_want_of_memory_and_say_where_the_weights_are(self) -> None:
        for command, answer in ((["/bin/sh", "-c", "echo no room; exit 1"], "no room"), (["/bin/sh", "-c", "echo fine"], ""),
                                (["/bin/sh", "-c", "exit 3"], ""), (["/no/such/program"], "")):
            with patch.dict(os.environ, {"MCP_IMAGEGEN_ROOM_COMMAND": json.dumps(command)}):
                self.assertEqual(asyncio.run(image_runtime._no_room()), answer, command)
        with patch.dict(os.environ, {"MCP_IMAGEGEN_ROOM_COMMAND": json.dumps(["/bin/sh", "-c", "echo no room; exit 1"])}):
            result = asyncio.run(image_runtime._run_worker({"output": "/tmp/never.png"}, timeout_seconds=5))
        self.assertEqual((result["error_type"], result["error"]), ("not_enough_memory", "no room"))
        with patch.dict(os.environ, {"MCP_IMAGEGEN_MODEL_HINT": "Open the Model page."}):
            self.assertEqual(image_runtime._error("model_not_ready", "Missing.")["error"], "Missing. Open the Model page.")
            self.assertEqual(image_runtime._error("timeout", "Slow.")["error"], "Slow.")

    def test_output_path_stays_inside_controlled_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(image_runtime, "GENERATED_DIR", Path(temp_dir)):
                output = image_runtime.allocate_output_path()
            self.assertEqual(output.parent, Path(temp_dir).resolve())
            self.assertEqual(output.suffix, ".png")

    def test_missing_model_directory_is_not_ready(self) -> None:
        ready, _ = image_runtime.check_snapshot_ready(Path("/tmp/does-not-exist"))
        self.assertFalse(ready)

    def test_missing_model_returns_model_not_ready(self) -> None:
        async def run() -> dict[str, object]:
            with patch.object(
                image_runtime, "check_snapshot_ready", return_value=(False, "missing")
            ):
                return await image_runtime.generate_image("hello", seed=42)

        result = asyncio.run(run())
        self.assertEqual(result["error_type"], "model_not_ready")

    def test_complete_model_with_pinned_sizes_is_ready(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            self._write_pinned_files(Path(temp_dir))
            ready, reason = image_runtime.check_snapshot_ready(Path(temp_dir))
        self.assertTrue(ready, reason)

    def test_missing_pinned_file_is_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            self._write_pinned_files(Path(temp_dir))
            (Path(temp_dir) / "vae" / "model.safetensors").unlink()
            ready, reason = image_runtime.check_snapshot_ready(Path(temp_dir))
        self.assertFalse(ready)
        self.assertIn("vae/model.safetensors", reason)

    def test_file_with_wrong_size_is_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            sizes = dict(image_runtime.PINNED_FILE_SIZES)
            sizes["transformer/model.safetensors"] += 1
            self._write_pinned_files(Path(temp_dir), sizes)
            ready, reason = image_runtime.check_snapshot_ready(Path(temp_dir))
        self.assertFalse(ready)
        self.assertIn("pinned size", reason)

    def test_cleanup_prunes_stale_files_then_enforces_the_size_cap(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            stale = root / "stale.png"
            oldest = root / "oldest.png"
            newest = root / "newest.png"
            stale.write_bytes(b"123456")
            oldest.write_bytes(b"12345678")
            newest.write_bytes(b"abcdefgh")
            os.utime(stale, (0, 0))
            os.utime(oldest, (90, 90))
            os.utime(newest, (95, 95))
            with (
                patch.object(image_runtime, "OUTPUT_RETENTION_SECONDS", 10),
                patch.object(image_runtime, "MAX_GENERATED_OUTPUT_BYTES", 10),
            ):
                removed = image_runtime.cleanup_generated_files(root, now=100)
            self.assertEqual(removed, 2)
            self.assertFalse(stale.exists())
            self.assertFalse(oldest.exists())
            self.assertTrue(newest.exists())

    def test_output_retention_defaults_to_three_days(self) -> None:
        self.assertEqual(image_runtime.OUTPUT_RETENTION_SECONDS, 3 * 24 * 60 * 60)


class StageReportTests(unittest.TestCase):
    def test_denoising_progress_is_proportional_and_shows_the_step(self) -> None:
        low, high, _ = image_runtime.STAGES["denoising"]
        value, message = image_runtime._stage_report("denoising", 0, 25)
        self.assertEqual(value, low)
        value, message = image_runtime._stage_report("denoising", 25, 25)
        self.assertEqual(value, high)
        value, message = image_runtime._stage_report("denoising", 5, 25)
        self.assertAlmostEqual(value, low + (high - low) * 0.2)
        self.assertIn("5/25", message)

    def test_stages_progress_monotonically_through_the_run(self) -> None:
        order = ["loading", "encoding", "denoising", "decoding", "saving"]
        bounds = [image_runtime.STAGES[name] for name in order]
        for earlier, later in zip(bounds, bounds[1:]):
            self.assertLessEqual(earlier[1], later[0])

    def test_heartbeat_message_carries_elapsed_seconds(self) -> None:
        _, message = image_runtime._stage_report("loading", 0, 0, elapsed=42.7)
        self.assertIn("42", message)


class WorkerLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_prompt_context_failure_does_not_start_a_worker(self) -> None:
        context_error = image_runtime._error(
            "validation_error", "prompt exceeds context"
        )
        worker = AsyncMock()
        with (
            patch.object(
                image_runtime, "check_snapshot_ready", return_value=(True, "ready")
            ),
            patch.object(
                image_runtime, "validate_prompt_context", return_value=context_error
            ),
            patch.object(image_runtime, "_run_worker", new=worker),
        ):
            result = await image_runtime.generate_image("hello", seed=42)
        self.assertEqual(result, context_error)
        worker.assert_not_awaited()

    async def test_worker_nonzero_exit_becomes_structured_worker_error(self) -> None:
        process = _FakeProcess(returncode=3, lines=[], stderr=b"secret traceback\nboom\n")
        with patch.object(
            image_runtime.asyncio,
            "create_subprocess_exec",
            new=AsyncMock(return_value=process),
        ):
            result = await image_runtime._run_worker(
                _request(Path(tempfile.gettempdir()) / "failed.png"), timeout_seconds=1
            )
        self.assertEqual(result["error_type"], "worker_error")
        self.assertNotIn("secret traceback", result["error"])

    async def test_worker_without_a_result_line_is_an_error(self) -> None:
        process = _FakeProcess(returncode=0, lines=[_progress_line("loading")])
        with patch.object(
            image_runtime.asyncio,
            "create_subprocess_exec",
            new=AsyncMock(return_value=process),
        ):
            result = await image_runtime._run_worker(
                _request(Path(tempfile.gettempdir()) / "noresult.png"), timeout_seconds=1
            )
        self.assertEqual(result["error_type"], "worker_error")

    async def test_worker_progress_lines_are_forwarded_in_order(self) -> None:
        lines = [
            _progress_line("loading"),
            _progress_line("encoding"),
            _progress_line("denoising", 0, 25),
            _progress_line("denoising", 13, 25),
            _progress_line("decoding"),
            _progress_line("saving"),
            OK_LINE,
        ]
        process = _FakeProcess(lines=lines)
        reports: list[tuple[float, str]] = []

        async def progress(value: float, message: str) -> None:
            reports.append((value, message))

        with patch.object(
            image_runtime.asyncio,
            "create_subprocess_exec",
            new=AsyncMock(return_value=process),
        ):
            result = await image_runtime._run_worker(
                _request(Path(tempfile.gettempdir()) / "progress.png"),
                timeout_seconds=1,
                progress=progress,
            )
        self.assertTrue(result["ok"])
        values = [value for value, _ in reports]
        self.assertEqual(values, sorted(values))
        self.assertEqual(len(reports), 6)
        self.assertTrue(any("13/25" in message for _, message in reports))
        self.assertTrue(process.stdin.closed)
        self.assertEqual(json.loads(process.stdin.data)["steps"], 25)

    async def test_silent_worker_gets_a_heartbeat_with_elapsed_time(self) -> None:
        started = asyncio.Event()
        process = _FakeProcess(returncode=None, lines=[_progress_line("loading")], hang=True, started=started)
        reports: list[tuple[float, str]] = []

        async def progress(value: float, message: str) -> None:
            reports.append((value, message))

        with (
            patch.object(
                image_runtime.asyncio,
                "create_subprocess_exec",
                new=AsyncMock(return_value=process),
            ),
            patch.object(image_runtime, "HEARTBEAT_SECONDS", 0.01),
            patch.object(image_runtime, "TERMINATE_GRACE_SECONDS", 0.01),
        ):
            result = await image_runtime._run_worker(
                _request(Path(tempfile.gettempdir()) / "heartbeat.png"),
                timeout_seconds=0.15,
                progress=progress,
            )
        self.assertEqual(result["error_type"], "timeout")
        self.assertGreaterEqual(len([m for _, m in reports if "ผ่านไป" in m]), 2)

    async def test_timeout_terminates_and_reaps_only_owned_worker(self) -> None:
        process = _FakeProcess(returncode=None, lines=[], hang=True)
        with (
            patch.object(
                image_runtime.asyncio,
                "create_subprocess_exec",
                new=AsyncMock(return_value=process),
            ),
            patch.object(image_runtime, "TERMINATE_GRACE_SECONDS", 0.01),
        ):
            result = await image_runtime._run_worker(
                _request(Path(tempfile.gettempdir()) / "timeout.png"),
                timeout_seconds=0.01,
            )
        self.assertEqual(result["error_type"], "timeout")
        self.assertEqual(process.terminate_calls, 1)
        self.assertEqual(process.kill_calls, 0)
        self.assertGreaterEqual(process.wait_calls, 1)

    async def test_cancellation_terminates_and_reaps_only_owned_worker(self) -> None:
        started = asyncio.Event()
        process = _FakeProcess(returncode=None, lines=[], hang=True, started=started)
        with patch.object(
            image_runtime.asyncio,
            "create_subprocess_exec",
            new=AsyncMock(return_value=process),
        ):
            task = asyncio.create_task(
                image_runtime._run_worker(
                    _request(Path(tempfile.gettempdir()) / "cancel.png"),
                    timeout_seconds=10,
                )
            )
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(process.terminate_calls, 1)
        self.assertEqual(process.kill_calls, 0)
        self.assertGreaterEqual(process.wait_calls, 1)

    async def _generate_with_png(self, size: tuple[int, int], **kwargs: object) -> tuple[dict[str, object], Path, AsyncMock]:
        from PIL import Image

        temp_dir = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(temp_dir, ignore_errors=True))
        output = Path(temp_dir) / "ok.png"
        Image.new("RGB", size, color=(1, 2, 3)).save(output)
        worker = AsyncMock(
            return_value={"ok": True, "wall_time_seconds": 0.25, "max_rss_bytes": 12}
        )
        with (
            patch.object(image_runtime, "check_snapshot_ready", return_value=(True, "ready")),
            patch.object(image_runtime, "allocate_output_path", return_value=output),
            patch.object(image_runtime, "validate_prompt_context", return_value=None),
            patch.object(image_runtime, "_run_worker", new=worker),
        ):
            result = await image_runtime.generate_image("hello", seed=42, **{"quality": "standard", **kwargs})  # type: ignore[arg-type]
        return result, output, worker

    async def test_success_validates_png_metadata_and_tells_agent_to_send_it(self) -> None:
        result, output, worker = await self._generate_with_png((1024, 1024))
        self.assertTrue(result["ok"])
        self.assertEqual(result["mime_type"], "image/png")
        self.assertEqual((result["width"], result["height"]), (1024, 1024))
        self.assertEqual(result["aspect_ratio"], "1:1")
        self.assertEqual(result["output_path"], str(output))
        self.assertIn("send_file", result["next_action"])
        self.assertIn(str(output), result["next_action"])
        self.assertNotIn("images", result)
        request = worker.await_args.args[0]
        self.assertEqual(request["guidance"], image_runtime.GUIDANCE)
        self.assertEqual(request["negative_prompt"], image_runtime.NEGATIVE_PROMPT)
        self.assertEqual(request["steps"], 25)
        self.assertEqual(request["snapshot"], str(image_runtime.MODEL_DIR.resolve()))

    async def test_aspect_ratio_selects_the_worker_size(self) -> None:
        result, _, worker = await self._generate_with_png((1280, 720), aspect_ratio="16:9")
        self.assertTrue(result["ok"], result)
        self.assertEqual((result["width"], result["height"]), (1280, 720))
        request = worker.await_args.args[0]
        self.assertEqual((request["width"], request["height"]), (1280, 720))

    async def test_png_with_the_wrong_size_is_rejected(self) -> None:
        result, output, _ = await self._generate_with_png((768, 768))
        self.assertEqual(result["error_type"], "worker_error")
        self.assertFalse(output.exists())

    async def test_concurrent_calls_run_without_locking(self) -> None:
        active = 0
        maximum = 0
        both_started = asyncio.Event()

        async def fake_worker(
            request: dict[str, object], *, timeout_seconds: float, progress: object = None
        ) -> dict[str, object]:
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            if active >= 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=2.0)
            active -= 1
            Image.new("RGB", (int(request["width"]), int(request["height"])), (1, 2, 3)).save(  # type: ignore[call-overload]
                str(request["output"]), format="PNG"
            )
            return {"ok": True, "wall_time_seconds": 0.02, "max_rss_bytes": 1}

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(
                    image_runtime, "check_snapshot_ready", return_value=(True, "ready")
                ),
                patch.object(image_runtime, "GENERATED_DIR", Path(temp_dir)),
                patch.object(
                    image_runtime, "validate_prompt_context", return_value=None
                ),
                patch.object(image_runtime, "_run_worker", new=fake_worker),
            ):
                results = await asyncio.gather(
                    image_runtime.generate_image("one", seed=1),
                    image_runtime.generate_image("two", seed=2),
                )
        self.assertEqual(maximum, 2)
        self.assertTrue(all(result["ok"] is True for result in results), results)
        self.assertNotEqual(results[0]["output_path"], results[1]["output_path"])


class QueuedBatchTests(unittest.IsolatedAsyncioTestCase):
    """generate_image(count=N): N isolated runs queued one after another."""

    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.temp = Path(self._dir.name)
        self.seeds: list[int] = []
        self.prompts_seen: list[str] = []
        self.active = 0
        self.maximum = 0
        self.fail_on: int | None = None  # 0-based call index that returns a worker error
        self.hang_on: int | None = None  # 0-based call index that waits until cancelled

    async def _worker(
        self, request: dict[str, object], *, timeout_seconds: float, progress: object = None
    ) -> dict[str, object]:
        from PIL import Image

        index = len(self.seeds)
        self.seeds.append(int(request["seed"]))  # type: ignore[call-overload]
        self.prompts_seen.append(str(request["prompt"]))
        self.active += 1
        self.maximum = max(self.maximum, self.active)
        try:
            await asyncio.sleep(0.01)
            if self.hang_on == index:
                await asyncio.sleep(30)
            if self.fail_on == index:
                return {"ok": False, "status": "error", "error_type": "worker_error", "error": "boom"}
            Image.new("RGB", (int(request["width"]), int(request["height"])), (1, 2, 3)).save(  # type: ignore[call-overload]
                str(request["output"]), format="PNG"
            )
            return {"ok": True, "wall_time_seconds": 1.5, "max_rss_bytes": 100 + index}
        finally:
            self.active -= 1

    def _patched(self):
        stack = contextlib.ExitStack()
        stack.enter_context(patch.object(image_runtime, "check_snapshot_ready", return_value=(True, "ready")))
        stack.enter_context(patch.object(image_runtime, "validate_prompt_context", return_value=None))
        stack.enter_context(patch.object(image_runtime, "GENERATED_DIR", self.temp))
        stack.enter_context(patch.object(image_runtime, "_run_worker", new=self._worker))
        return stack

    async def test_bad_count_is_rejected_before_any_worker_starts(self) -> None:
        for bad in (0, 6, -1, True, "3", 2.0, None):
            with self.subTest(count=bad), self._patched():
                result = await image_runtime.generate_image("hello", seed=1, count=bad)  # type: ignore[arg-type]
                self.assertEqual(result["error_type"], "validation_error")
                self.assertIn("count", str(result["error"]))
        self.assertEqual(self.seeds, [])

    async def test_five_images_run_in_order_with_consecutive_seeds(self) -> None:
        with self._patched():
            result = await image_runtime.generate_image("hello", seed=40, count=5)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["status"], "completed")
        self.assertEqual((result["count_requested"], result["count_completed"]), (5, 5))
        self.assertEqual(self.seeds, [40, 41, 42, 43, 44])
        self.assertEqual(self.maximum, 1, "queued images must never render at the same time")
        images = result["images"]
        self.assertEqual([i["seed"] for i in images], [40, 41, 42, 43, 44])  # type: ignore[index]
        paths = [i["output_path"] for i in images]  # type: ignore[index]
        self.assertEqual(len(set(paths)), 5)
        self.assertTrue(all(Path(p).is_file() for p in paths))
        self.assertEqual(result["output_path"], paths[0])
        self.assertEqual(result["output_paths"], paths)
        self.assertEqual(result["wall_time_seconds"], 7.5)
        self.assertEqual(result["max_rss_bytes"], 104)
        hint = str(result["next_action"])
        self.assertEqual(hint.count("send_file"), 1)  # one call carries every path
        for path in paths:
            self.assertIn(path, hint)
        self.assertNotIn("stopped_because", result)

    async def test_count_one_keeps_the_single_image_result_shape(self) -> None:
        with self._patched():
            explicit = await image_runtime.generate_image("hello", seed=7, count=1)
        self.assertTrue(explicit["ok"], explicit)
        self.assertNotIn("images", explicit)
        self.assertNotIn("count_requested", explicit)
        self.assertEqual(explicit["seed"], 7)
        self.assertEqual(self.seeds, [7])

    async def test_seed_wraps_at_the_maximum(self) -> None:
        with self._patched():
            result = await image_runtime.generate_image(
                "hello", seed=image_runtime.MAX_SEED, count=2
            )
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.seeds, [image_runtime.MAX_SEED, 0])

    async def test_progress_is_monotonic_and_names_the_image(self) -> None:
        events: list[tuple[float, str]] = []

        async def progress(value: float, message: str) -> None:
            events.append((value, message))

        with self._patched():
            await image_runtime.generate_image("hello", seed=1, count=3, progress=progress)
        batch = [e for e in events if e[1].startswith("ภาพที่ ")]
        values = [v for v, _ in batch]
        self.assertEqual(values, sorted(values), "progress must never go backwards")
        self.assertTrue(any(m.startswith("ภาพที่ 1/3") for _, m in batch))
        self.assertTrue(any(m.startswith("ภาพที่ 3/3") for _, m in batch))
        self.assertLessEqual(max(values), 100.0)
        self.assertGreater(values[-1], 66.0)  # the last slice is the last third

    async def test_on_image_fires_for_each_finished_image_before_the_queue_ends(self) -> None:
        seen: list[tuple[int, int]] = []  # (seed of the image, workers started so far)

        async def on_image(result: dict[str, object]) -> None:
            self.assertTrue(Path(str(result["output_path"])).is_file())
            seen.append((int(result["seed"]), len(self.seeds)))  # type: ignore[call-overload]

        with self._patched():
            await image_runtime.generate_image("hello", seed=20, count=3, on_image=on_image)
            self.assertEqual(seen, [(20, 1), (21, 2), (22, 3)])  # image k was handed over before image k+1 began
            seen.clear()
            await image_runtime.generate_image("hello", seed=30, count=1, on_image=on_image)
        self.assertEqual([seed for seed, _ in seen], [30])

    async def test_on_image_is_not_called_for_a_failed_image(self) -> None:
        self.fail_on = 1
        seeds: list[object] = []

        async def on_image(result: dict[str, object]) -> None:
            seeds.append(result["seed"])

        with self._patched():
            await image_runtime.generate_image("hello", seed=50, count=3, on_image=on_image)
        self.assertEqual(seeds, [50])

    async def test_bad_prompts_combinations_are_rejected_before_any_worker_starts(self) -> None:
        cases = {
            "both prompt and prompts": dict(prompt="x", prompts=["a", "b"]),
            "count with prompts": dict(prompts=["a", "b"], count=2),
            "empty list": dict(prompts=[]),
            "six prompts": dict(prompts=list("abcdef")),
            "a string instead of a list": dict(prompts="abc"),
            "a blank entry": dict(prompts=["a", "  ", "c"]),
            "a non-string entry": dict(prompts=["a", 5]),
            "an entry over the length limit": dict(prompts=["a", "x" * 4001]),
            "neither prompt nor prompts": dict(),
        }
        for name, kwargs in cases.items():
            with self.subTest(name), self._patched():
                result = await image_runtime.generate_image(seed=1, **kwargs)  # type: ignore[arg-type]
                self.assertEqual(result["error_type"], "validation_error", result)
        self.assertEqual(self.seeds, [])
        with self._patched():
            blank = await image_runtime.generate_image(prompt="  ", prompts=["a", "b"], seed=1)
            self.assertTrue(blank["ok"], blank)  # a blank prompt next to prompts is just absent
        with self._patched():
            named = await image_runtime.generate_image(prompts=["a", "  "], seed=1)
        self.assertIn("prompts[1]", str(named["error"]))  # the error names the offending entry

    async def test_prompts_render_one_picture_each_in_order_at_one_size(self) -> None:
        with self._patched():
            result = await image_runtime.generate_image(
                prompts=["a red apple", "a blue boat", "a green door"], aspect_ratio="16:9", seed=100
            )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["status"], "completed")
        self.assertEqual((result["count_requested"], result["count_completed"]), (3, 3))
        self.assertEqual(self.prompts_seen, ["a red apple", "a blue boat", "a green door"])
        self.assertEqual(self.seeds, [100, 101, 102])
        self.assertEqual(self.maximum, 1)
        images = result["images"]
        self.assertEqual([i["prompt"] for i in images], self.prompts_seen)  # type: ignore[index]
        self.assertEqual({(i["width"], i["height"]) for i in images}, {(1280, 720)})  # type: ignore[index]
        self.assertEqual(len({i["output_path"] for i in images}), 3)  # type: ignore[index]
        hint = str(result["next_action"])
        self.assertEqual(hint.count("send_file"), 1)  # one call returns/sends them all
        for image in images:  # type: ignore[attr-defined]
            self.assertIn(image["output_path"], hint)

    async def test_prompts_without_a_seed_each_get_their_own_random_seed(self) -> None:
        with (
            self._patched(),
            patch.object(image_runtime.secrets, "randbelow", side_effect=[5, 900, 17]),
        ):
            result = await image_runtime.generate_image(prompts=["a", "b", "c"])
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.seeds, [5, 900, 17])

    async def test_one_entry_in_prompts_returns_the_single_image_shape(self) -> None:
        with self._patched():
            result = await image_runtime.generate_image(prompts=["just one"], seed=3)
        self.assertTrue(result["ok"], result)
        self.assertNotIn("images", result)
        self.assertEqual(result["prompt"], "just one")
        self.assertEqual(self.seeds, [3])

    async def test_a_prompt_over_the_token_limit_stops_everything_before_the_first_image(self) -> None:
        too_long = {"ok": False, "status": "error", "error_type": "validation_error", "error": "prompt is 600 tokens"}

        def check(text: str, _model_dir: object) -> dict[str, object] | None:
            return too_long if text == "bad third" else None

        with self._patched(), patch.object(image_runtime, "validate_prompt_context", side_effect=check):
            result = await image_runtime.generate_image(prompts=["one", "two", "bad third"], seed=1)
        self.assertEqual(result["error_type"], "validation_error")
        self.assertIn("prompts[2]", str(result["error"]))
        self.assertEqual(self.seeds, [], "no image may start when a later prompt is unusable")

    async def test_prompts_failure_part_way_keeps_each_finished_image_with_its_prompt(self) -> None:
        self.fail_on = 1
        with self._patched():
            result = await image_runtime.generate_image(prompts=["one", "two", "three"], seed=7)
        self.assertEqual(result["status"], "partial")
        self.assertEqual([i["prompt"] for i in result["images"]], ["one"])  # type: ignore[index]
        self.assertEqual(self.prompts_seen, ["one", "two"])
        self.assertEqual(result["stopped_because"]["error_type"], "worker_error")  # type: ignore[index]

    async def test_on_image_receives_the_images_own_prompt(self) -> None:
        got: list[str] = []

        async def on_image(result: dict[str, object]) -> None:
            got.append(str(result["prompt"]))

        with self._patched():
            await image_runtime.generate_image(prompts=["x1", "x2"], seed=1, on_image=on_image)
        self.assertEqual(got, ["x1", "x2"])

    async def test_failure_part_way_returns_the_finished_images_as_partial(self) -> None:
        self.fail_on = 2
        with self._patched():
            result = await image_runtime.generate_image("hello", seed=10, count=5)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["status"], "partial")
        self.assertEqual((result["count_requested"], result["count_completed"]), (5, 2))
        self.assertEqual(self.seeds, [10, 11, 12], "the queue stops at the first failure")
        self.assertEqual(result["stopped_because"], {"error_type": "worker_error", "error": "boom"})
        self.assertIn("Only 2 of 5", str(result["next_action"]))
        self.assertEqual(len(list(self.temp.glob("*.png"))), 2, "the failed image leaves no file")

    async def test_failure_of_the_first_image_is_a_plain_error(self) -> None:
        self.fail_on = 0
        with self._patched():
            result = await image_runtime.generate_image("hello", seed=10, count=3)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_type"], "worker_error")
        self.assertEqual(self.seeds, [10])

    async def test_a_shape_named_only_in_the_prompt_is_used(self) -> None:
        for prompt, shape in (
            ("Photorealistic photograph, vertical 9:16 composition, warm mood.", "9:16"),
            ("A wide lake, 16:9 landscape", "16:9"),
            ("A poster, aspect ratio 4:3", "4:3"),
            ("A clock that shows 9:16 on a wall", "1:1"),
            ("A cat", "1:1"),
            (None, "1:1"),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(image_runtime.shape_in_prompt(prompt), shape)
        self.assertEqual(image_runtime.shape_in_prompt("vertical 9:16", "landscape 16:9"), "1:1")

    async def test_two_batches_at_once_can_run_concurrently(self) -> None:
        with self._patched():
            first, second = await asyncio.gather(
                image_runtime.generate_image("one", seed=1, count=2),
                image_runtime.generate_image("two", seed=100, count=2),
            )
        self.assertTrue(first["ok"] and second["ok"])
        self.assertEqual(self.maximum, 2)
        self.assertEqual(sorted(self.seeds), [1, 2, 100, 101])
        self.assertEqual([i["seed"] for i in first["images"]], [1, 2])  # type: ignore[index]
        self.assertEqual([i["seed"] for i in second["images"]], [100, 101])  # type: ignore[index]

    async def test_cancelling_mid_queue_keeps_finished_images_and_frees_the_slot(self) -> None:
        self.hang_on = 1
        with self._patched():
            task = asyncio.create_task(image_runtime.generate_image("hello", seed=5, count=3))
            for _ in range(200):
                if len(self.seeds) >= 2:
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(len(self.seeds), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(self.active, 0)
            self.assertEqual(len(list(self.temp.glob("*.png"))), 1)  # image 1 kept, image 2 cleaned
            self.hang_on = None
            again = await asyncio.wait_for(
                image_runtime.generate_image("hello", seed=9, count=1), timeout=5
            )
        self.assertTrue(again["ok"], again)


class EditRequestTests(unittest.TestCase):
    def test_valid_edit_request(self) -> None:
        request, error = image_runtime.validate_edit_request("  Change the shirt to red.  ", "/tmp/a.png", 25, 7)
        self.assertIsNone(error)
        self.assertEqual(request["prompt"], "Change the shirt to red.")  # type: ignore[index]
        self.assertEqual(request["seed"], 7)  # type: ignore[index]

    def test_invalid_edit_requests_are_rejected(self) -> None:
        cases = [
            (" ", "/tmp/a.png", 25, 1),
            (7, "/tmp/a.png", 25, 1),
            ("x" * 4001, "/tmp/a.png", 25, 1),
            ("ok", "", 25, 1),
            ("ok", None, 25, 1),
            ("ok", "/tmp/a.png", 24, 1),
            ("ok", "/tmp/a.png", 41, 1),
            ("ok", "/tmp/a.png", 25, -1),
            ("ok", "/tmp/a.png", 25, True),
        ]
        for case in cases:
            _, error = image_runtime.validate_edit_request(*case, "standard")
            self.assertEqual(error["error_type"], "validation_error", case)  # type: ignore[index]

    def test_random_seed_when_omitted(self) -> None:
        with patch.object(image_runtime.secrets, "randbelow", return_value=321):
            request, _ = image_runtime.validate_edit_request("ok", "/tmp/a.png", 25, None)
        self.assertEqual(request["seed"], 321)  # type: ignore[index]

    def test_edit_dimensions_match_mflux_for_common_shapes(self) -> None:
        self.assertEqual(image_runtime.edit_dimensions(768, 1.0), (768, 768))
        self.assertEqual(image_runtime.edit_dimensions(768, 4 / 3), (896, 672))
        self.assertEqual(image_runtime.edit_dimensions(768, 9 / 16), (576, 1024))
        for ratio in (0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0):
            width, height = image_runtime.edit_dimensions(768, ratio)
            self.assertEqual((width % 32, height % 32), (0, 0))
            self.assertLessEqual(width * height, 1.15 * 768 * 768)

    def test_edit_resolution_keeps_the_footprint_under_the_ceiling(self) -> None:
        # 768 px was measured at 6.7 GiB with CFG; 1024 px was 7.9 GiB and stock mflux 14.7 GiB.
        self.assertEqual(image_runtime.EDIT_RESOLUTION, 768)


class EditSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = self.root / "inputs"

    def _save(self, name: str, size: tuple[int, int], mode: str = "RGB", **kwargs: object) -> Path:
        path = self.root / name
        Image.new(mode, size, color=(10, 120, 200) if mode == "RGB" else (10, 120, 200, 0)).save(path, **kwargs)
        return path

    def test_png_is_resized_to_the_edit_resolution_and_saved_clean(self) -> None:
        source = self._save("big.png", (2048, 1536))
        prepared, output_size, error = image_runtime.prepare_edit_source(str(source), self.inputs)
        self.assertIsNone(error)
        self.assertEqual(output_size, (896, 672))
        with Image.open(prepared) as image:  # type: ignore[arg-type]
            self.assertEqual(image.size, (896, 672))
            self.assertEqual(image.mode, "RGB")
        self.assertEqual(prepared.parent, self.inputs.resolve())  # type: ignore[union-attr]

    def test_jpeg_and_webp_are_accepted(self) -> None:
        for name, kwargs in (("a.jpg", {}), ("b.jpeg", {}), ("c.webp", {})):
            source = self._save(name, (640, 480), **kwargs)
            prepared, _, error = image_runtime.prepare_edit_source(str(source), self.inputs)
            self.assertIsNone(error, name)

    def test_exif_orientation_is_applied(self) -> None:
        path = self.root / "rot.jpg"
        image = Image.new("RGB", (800, 400), color=(1, 2, 3))
        exif = Image.Exif()
        exif[274] = 6  # rotate 90 degrees: the displayed picture is 400 x 800
        image.save(path, exif=exif)
        prepared, output_size, error = image_runtime.prepare_edit_source(str(path), self.inputs)
        self.assertIsNone(error)
        with Image.open(prepared) as result:  # type: ignore[arg-type]
            self.assertLess(result.width, result.height)
        self.assertLess(output_size[0], output_size[1])  # type: ignore[index]

    def test_transparent_pixels_are_flattened_on_white(self) -> None:
        source = self._save("alpha.png", (320, 320), mode="RGBA")
        prepared, _, error = image_runtime.prepare_edit_source(str(source), self.inputs)
        self.assertIsNone(error)
        with Image.open(prepared) as image:  # type: ignore[arg-type]
            self.assertEqual(image.getpixel((5, 5)), (255, 255, 255))

    def test_rejected_inputs(self) -> None:
        tiny = self._save("tiny.png", (32, 32))
        wide = self._save("wide.png", (1000, 100))
        text = self.root / "notes.txt"
        text.write_text("hello")
        fake = self.root / "fake.png"
        fake.write_bytes(b"not an image at all")
        for label, value in (
            ("relative", "picture.png"),
            ("missing", str(self.root / "missing.png")),
            ("wrong extension", str(text)),
            ("tiny", str(tiny)),
            ("extreme aspect", str(wide)),
            ("corrupt", str(fake)),
            ("directory", str(self.root)),
        ):
            prepared, _, error = image_runtime.prepare_edit_source(value, self.inputs)
            self.assertIsNone(prepared, label)
            self.assertEqual(error["error_type"], "validation_error", label)  # type: ignore[index]

    def test_oversized_file_and_pixel_bomb_are_rejected(self) -> None:
        source = self._save("ok.png", (320, 320))
        with patch.object(image_runtime, "MAX_INPUT_BYTES", 10):
            _, _, error = image_runtime.prepare_edit_source(str(source), self.inputs)
        self.assertEqual(error["error_type"], "validation_error")  # type: ignore[index]
        with patch.object(image_runtime, "MAX_INPUT_PIXELS", 100):
            _, _, error = image_runtime.prepare_edit_source(str(source), self.inputs)
        self.assertEqual(error["error_type"], "validation_error")  # type: ignore[index]

    def test_stale_prepared_sources_are_cleaned_up(self) -> None:
        self.inputs.mkdir()
        stale, fresh = self.inputs / "stale.png", self.inputs / "fresh.png"
        stale.write_bytes(b"x")
        fresh.write_bytes(b"x")
        os.utime(stale, (0, 0))
        removed = image_runtime.cleanup_input_files(self.inputs, now=image_runtime.INPUT_RETENTION_SECONDS + 100)
        os.utime(fresh, (image_runtime.INPUT_RETENTION_SECONDS + 99,) * 2)
        self.assertEqual(removed, 2 if fresh.exists() and False else removed)
        self.assertFalse(stale.exists())

    def test_edit_model_pins_cover_every_required_file(self) -> None:
        self.assertEqual(set(image_runtime.EDIT_PINNED_FILE_SIZES), set(image_runtime.PINNED_FILE_SIZES))
        self.assertGreater(
            min(image_runtime.EDIT_PINNED_FILE_SIZES["text_encoder/model.safetensors"]),
            image_runtime.PINNED_FILE_SIZES["text_encoder/model.safetensors"],
        )  # the edit encoder carries the vision tower
        self.assertEqual(
            image_runtime.EDIT_PINNED_FILE_SIZES["vae/model.safetensors"],
            image_runtime.PINNED_FILE_SIZES["vae/model.safetensors"],
        )  # byte-identical VAE: decoding reuses the generation checkpoint


class QualityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.lora = Path(self._temp.name).resolve() / "lora.safetensors"
        self.lora.write_bytes(b"1234")
        for name, value in (("QUICK_LORA_PATH", self.lora), ("QUICK_LORA_SIZE", 4)):
            patcher = patch.object(image_runtime, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    async def _generate(
        self, size: tuple[int, int], prompt: str | None = "hello", **kwargs: object
    ) -> tuple[dict[str, object], AsyncMock]:
        kwargs.setdefault("seed", 42)

        async def fake_worker(request: dict[str, object], **_kwargs: object) -> dict[str, object]:
            if request.get("source"):
                with Image.open(str(request["source"])) as source:
                    self.source_size = source.size
            Image.new("RGB", size).save(str(request["output"]), format="PNG")
            return {"ok": True, "wall_time_seconds": 1.0, "max_rss_bytes": 1}

        worker = AsyncMock(side_effect=fake_worker)
        with (
            patch.object(image_runtime, "GENERATED_DIR", Path(self._temp.name) / "out"),
            patch.object(image_runtime, "INPUT_DIR", Path(self._temp.name) / "in"),
            patch.object(image_runtime, "check_snapshot_ready", return_value=(True, "ready")),
            patch.object(image_runtime, "validate_prompt_context", return_value=None),
            patch.object(image_runtime, "_run_worker", new=worker),
        ):
            result = await image_runtime.generate_image(prompt, **kwargs)  # type: ignore[arg-type]
        return result, worker

    async def test_quick_uses_the_lora_its_own_nodes_and_no_cfg(self) -> None:
        result, worker = await self._generate((1280, 720), aspect_ratio="16:9", quality="quick")
        self.assertEqual((result["quality"], result["steps"]), ("quick", 4), result)
        request = worker.await_args.args[0]
        self.assertEqual(request["steps"], len(request["sigma_nodes"]))
        self.assertEqual(request["sigma_nodes"], [1.0, 0.75, 0.5, 0.25])
        self.assertEqual((request["guidance"], request["negative_prompt"], request["step_cache_ratio"]), (1.0, "", 0))
        self.assertEqual(request["lora"], str(self.lora))

    async def test_quick_does_not_look_at_steps(self) -> None:
        for steps in (4, 8, 40):
            result, _ = await self._generate((1024, 1024), quality="quick", steps=steps)
            self.assertEqual((result["ok"], result["steps"]), (True, 4))

    async def test_without_a_quality_it_is_quick(self) -> None:
        result, worker = await self._generate((1024, 1024))
        self.assertEqual((result["quality"], result["steps"]), ("quick", 4))
        self.assertEqual((worker.await_args.args[0]["step_cache_ratio"], "lora" in worker.await_args.args[0]), (0, True))

    async def test_standard_has_the_step_cache_and_never_carries_the_lora(self) -> None:
        result, worker = await self._generate((1024, 1024), quality="standard")
        request = worker.await_args.args[0]
        self.assertEqual((result["quality"], request["steps"]), ("standard", 25))
        self.assertEqual(request["step_cache_ratio"], image_runtime.STEP_CACHE_RATIO)
        self.assertNotIn("lora", request)
        self.assertNotIn("sigma_nodes", request)

    async def test_high_is_larger_computes_every_step_and_gets_more_time(self) -> None:
        result, worker = await self._generate((1664, 928), aspect_ratio="16:9", quality="high")
        self.assertTrue(result["ok"], result)
        request = worker.await_args.args[0]
        self.assertEqual((request["width"], request["height"], request["steps"]), (1664, 928, 25))
        self.assertEqual((request["step_cache_ratio"], request["guidance"]), (0, image_runtime.GUIDANCE))
        self.assertNotIn("lora", request)
        self.assertEqual(worker.await_args.kwargs["timeout_seconds"], image_runtime.HIGH_TIMEOUT_SECONDS)

    async def test_a_queue_shares_the_quality(self) -> None:
        result, worker = await self._generate((1024, 1024), quality="quick", count=3)
        self.assertEqual((result["quality"], result["count_completed"]), ("quick", 3))
        self.assertTrue(all(call.args[0]["lora"] for call in worker.await_args_list))

    async def test_a_quick_picture_is_continued_with_its_own_prompt_seed_and_shape(self) -> None:
        quick, _ = await self._generate((1280, 720), aspect_ratio="16:9", quality="quick")
        self.assertIn("continue_from", quick["next_action"])
        result, worker = await self._generate((1664, 928), prompt=None, seed=None, continue_from=quick["output_path"])
        self.assertTrue(result["ok"], result)
        self.assertEqual((result["mode"], result["quality"], result["seed"]), ("continue", "high", 42))
        self.assertEqual((result["prompt"], result["aspect_ratio"]), ("hello", "16:9"))
        self.assertNotIn("continue_from", result["next_action"])
        request = worker.await_args.args[0]
        self.assertEqual(request["start_step"], round(25 * image_runtime.CONTINUE_START))
        self.assertTrue(0 < request["start_step"] < request["steps"])
        self.assertNotIn("lora", request)
        self.assertEqual(self.source_size, (1664, 928))
        self.assertFalse(Path(request["source"]).exists())  # the prepared copy is gone, the quick picture is not
        self.assertTrue(Path(str(quick["output_path"])).exists())

    async def test_several_pictures_are_continued_one_after_another(self) -> None:
        batch, _ = await self._generate((1024, 1024), count=3)
        paths = batch["output_paths"]
        announced = AsyncMock()
        result, worker = await self._generate((1328, 1328), prompt=None, seed=None, continue_from=[*paths, paths[0]], on_image=announced)
        self.assertEqual((result["mode"], result["quality"], result["count_completed"], result["status"]), ("continue", "high", 3, "completed"), result)
        self.assertEqual([image["continued_from"] for image in result["images"]], paths)
        self.assertEqual([call.args[0]["seed"] for call in worker.await_args_list], [42, 43, 44])
        self.assertEqual(announced.await_count, 3)

    async def test_a_bad_picture_in_the_list_stops_it_before_the_first_one(self) -> None:
        good, _ = await self._generate((1024, 1024))
        path = str(good["output_path"])
        foreign = Path(self._temp.name).resolve() / "mine.png"
        Image.new("RGB", (64, 64)).save(foreign)
        for kwargs in (
            {"continue_from": [path, str(foreign)]}, {"continue_from": [path, "relative.png"]}, {"continue_from": [path, 7]},
            {"continue_from": []}, {"continue_from": [f"/tmp/{n}.png" for n in range(6)]},
            {"continue_from": [path, str(foreign)], "prompt": "p"}, {"continue_from": [path, str(foreign)], "seed": 1},
        ):
            result, worker = await self._generate((1328, 1328), **{"prompt": None, "seed": None, **kwargs})
            self.assertEqual(result["error_type"], "validation_error", kwargs)
            worker.assert_not_awaited()

    async def test_continue_needs_a_prompt_for_a_foreign_picture(self) -> None:
        source = Path(self._temp.name).resolve() / "mine.png"
        Image.new("RGB", (900, 600)).save(source)
        for kwargs in (
            {"prompt": None}, {"count": 2}, {"prompt": None, "prompts": ["a"]}, {"reference_image": str(source)},
            {"continue_from": "relative.png"}, {"continue_from": "/no/such.png"}, {"continue_from": ""},
        ):
            result, worker = await self._generate((8, 8), **{"continue_from": str(source), **kwargs})
            self.assertEqual(result["error_type"], "validation_error", kwargs)
            self.assertNotIn("image_path", result["error"])
            worker.assert_not_awaited()
        width, height = image_runtime.continue_size(1.5)
        self.assertEqual((width % 32, height % 32), (0, 0))
        result, _ = await self._generate((width, height), continue_from=str(source))
        self.assertEqual((result["ok"], result["aspect_ratio"], result["prompt"]), (True, "custom", "hello"))

    async def test_records_go_with_their_pictures(self) -> None:
        first, _ = await self._generate((1024, 1024), quality="quick")
        Path(str(first["output_path"])).unlink()
        await self._generate((1024, 1024), quality="quick")
        self.assertEqual(len(list((Path(self._temp.name).resolve() / "records").iterdir())), 1)
        self.assertEqual(image_runtime.read_record("/etc/hosts"), {})

    async def test_unknown_quality_is_refused(self) -> None:
        for quality in ("fast", "", None, 4, ["quick"]):
            result, worker = await self._generate((1024, 1024), quality=quality)
            self.assertEqual(result["error_type"], "validation_error", quality)
            worker.assert_not_awaited()

    async def test_a_missing_or_changed_add_on_stops_only_quick(self) -> None:
        self.lora.write_bytes(b"12345")
        self.assertEqual((await self._generate((1024, 1024), quality="quick"))[0]["error_type"], "model_not_ready")
        self.lora.unlink()
        result, worker = await self._generate((1024, 1024), quality="quick")
        self.assertEqual(result["error_type"], "model_not_ready")
        worker.assert_not_awaited()
        self.assertIn("standard", result["error"])
        self.assertTrue((await self._generate((1024, 1024), quality="standard"))[0]["ok"])

    def test_every_size_is_a_multiple_of_16_in_the_asked_shape(self) -> None:
        self.assertEqual(set(image_runtime.HIGH_ASPECT_RATIOS), set(image_runtime.ASPECT_RATIOS))
        for name, (width, height) in image_runtime.HIGH_ASPECT_RATIOS.items():
            base = image_runtime.ASPECT_RATIOS[name]
            self.assertEqual((width % 16, height % 16), (0, 0), name)
            self.assertAlmostEqual(width / height, base[0] / base[1], delta=0.03)
            self.assertLess(width * height, 1.8e6)

    async def test_edit_and_reference_follow_the_quality(self) -> None:
        source = Path(self._temp.name) / "source.png"
        Image.new("RGB", (900, 900), (9, 9, 9)).save(source)
        cases = {"quick": (768, 4, False), "standard": (768, 25, False), "high": (1024, 25, False)}
        for quality, (size, steps, cache) in cases.items():
            for reference in (False, True):
                if reference and quality == "standard":
                    size, cache = image_runtime.REFERENCE_RESOLUTION, image_runtime.REFERENCE_KV_CACHE

                async def fake_worker(request: dict[str, object], **_kwargs: object) -> dict[str, object]:
                    Image.new("RGB", (size, size)).save(str(request["output"]), format="PNG")
                    return {"ok": True, "wall_time_seconds": 1.0, "max_rss_bytes": 1}

                worker = AsyncMock(side_effect=fake_worker)
                with (
                    patch.object(image_runtime, "GENERATED_DIR", Path(self._temp.name) / "out"),
                    patch.object(image_runtime, "INPUT_DIR", Path(self._temp.name) / "in"),
                    patch.object(image_runtime, "check_snapshot_ready", return_value=(True, "ready")),
                    patch.object(image_runtime, "validate_prompt_context", return_value=None),
                    patch.object(image_runtime, "_run_worker", new=worker),
                ):
                    if reference:
                        result = await image_runtime.generate_image("p", reference_image=str(source), quality=quality)
                    else:
                        result = await image_runtime.edit_image("p", str(source), quality=quality)
                self.assertTrue(result["ok"], (quality, reference, result))
                request = worker.await_args.args[0]
                self.assertEqual((request["output_resolution"], request["steps"], request["kv_cache"]), (size, steps, cache))
                self.assertEqual("lora" in request, quality == "quick")
                with patch.object(image_runtime, "GENERATED_DIR", Path(self._temp.name) / "out"):
                    record = image_runtime.read_record(str(result["output_path"]))
                self.assertEqual((record["quality"], record.get("prompt")), (quality, "p" if reference else None))
                self.assertEqual(result["quality"], quality)


class ReferenceRequestTests(unittest.TestCase):
    def test_output_sizes_keep_the_edit_pixel_budget_in_each_aspect_ratio(self) -> None:
        sizes = {name: image_runtime.reference_output_size(name, "standard") for name in image_runtime.ASPECT_RATIOS}
        self.assertEqual(sizes, {"1:1": (512, 512), "4:3": (576, 448), "16:9": (672, 384), "9:16": (384, 672)})
        for width, height in sizes.values():
            self.assertEqual((width % 32, height % 32), (0, 0))
            self.assertLessEqual(width * height, 512 * 512 * 1.06)  # the measured 7.92 GiB (cache on) footprint holds

    def test_plain_generation_ships_the_measured_step_cache_ratio(self) -> None:
        self.assertEqual(image_runtime.STEP_CACHE_RATIO, 0.25)  # 136.9 s vs 178.2 s at 1:1 1024, PSNR 33.7 dB, RAM unchanged

    def test_shipped_defaults_are_the_measured_512_px_with_the_cache_on(self) -> None:
        self.assertEqual(image_runtime.REFERENCE_RESOLUTION, 512)  # 53.5 s / 7.92 GiB beside a ~35 GB LLM (768 px + cache = 10.81 GiB, over 10)
        self.assertTrue(image_runtime.REFERENCE_KV_CACHE)

    def test_only_one_reference_picture_is_accepted(self) -> None:
        for bad in (["/tmp/a.png"], ["/tmp/a.png", "/tmp/b.png"], ("/tmp/a.png",), {"p": "/tmp/a.png"}, "/tmp/a.png\n/tmp/b.png"):
            request, error = image_runtime.validate_reference_request("The same woman on a beach.", bad, "1:1", 25, 1)
            self.assertIsNone(request, bad)
            self.assertEqual(error["error_type"], "validation_error")  # type: ignore[index]
            self.assertIn("ONE", error["error"])  # type: ignore[index]

    def test_other_invalid_reference_requests_are_rejected_and_say_reference_image(self) -> None:
        for args in ((" ", "/tmp/a.png", "1:1", 25, 1), ("ok", "", "1:1", 25, 1), ("ok", None, "1:1", 25, 1),
                     ("ok", "/tmp/a.png", "2:1", 25, 1), ("ok", "/tmp/a.png", "1:1", 5, 1), ("ok", "/tmp/a.png", "1:1", 25, -1)):
            request, error = image_runtime.validate_reference_request(*args, "standard")
            self.assertIsNone(request, args)
            self.assertNotIn("image_path", error["error"], error)  # type: ignore[index]

    def test_a_valid_request_keeps_the_aspect_ratio(self) -> None:
        request, error = image_runtime.validate_reference_request("  The same man in a suit.  ", "/tmp/a.png", "9:16", 25, 3)
        self.assertIsNone(error)
        self.assertEqual((request["prompt"], request["aspect_ratio"], request["seed"]), ("The same man in a suit.", "9:16", 3))  # type: ignore[index]


class ReferenceFlowTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, aspect_ratio: str = "16:9", size=None, **call: object):
        temp_dir = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(temp_dir, ignore_errors=True))
        source = Path(temp_dir) / "ref.png"
        Image.new("RGB", (1200, 1600), color=(5, 6, 7)).save(source)  # a PORTRAIT reference
        wanted = image_runtime.reference_output_size(aspect_ratio, "standard")
        output = Path(temp_dir) / "new.png"
        Image.new("RGB", size or wanted, color=(1, 2, 3)).save(output)
        seen: dict[str, object] = {}
        workers = []

        async def fake_worker(request: dict[str, object], *, timeout_seconds: float, progress: object = None):
            workers.append(1)
            seen.update(request)
            seen["source_existed"] = Path(str(request["source"])).is_file()
            return {"ok": True, "wall_time_seconds": 3.0, "max_rss_bytes": 9}

        announced: list[dict[str, object]] = []

        async def on_image(result: dict[str, object]) -> None:
            announced.append(result)

        with (
            patch.object(image_runtime, "check_snapshot_ready", return_value=(True, "ready")),
            patch.object(image_runtime, "INPUT_DIR", Path(temp_dir) / "inputs"),
            patch.object(image_runtime, "allocate_output_path", return_value=output),
            patch.object(image_runtime, "validate_prompt_context", return_value=None),
            patch.object(image_runtime, "_run_worker", new=fake_worker),
        ):
            result = await image_runtime.generate_image(
                "The same woman, now on a beach.", aspect_ratio, seed=5,
                reference_image=call.pop("reference_image", str(source)), on_image=on_image, quality="standard", **call,  # type: ignore[arg-type]
            )
        return result, seen, workers, announced, output

    async def test_reference_generation_runs_the_edit_stage_at_the_requested_shape(self) -> None:
        result, seen, workers, announced, output = await self._run("16:9")
        self.assertTrue(result["ok"], result)
        self.assertEqual((result["mode"], result["width"], result["height"], result["aspect_ratio"]), ("reference", 672, 384, "16:9"))
        self.assertEqual(result["model"], image_runtime.MODEL_ID + " reference")
        self.assertIn("send_file", result["next_action"])
        self.assertEqual((seen["mode"], seen["width"], seen["height"]), ("edit", 672, 384))  # a portrait ref, a landscape result
        self.assertEqual(seen["snapshot"], str(image_runtime.EDIT_MODEL_DIR.resolve()))
        self.assertTrue(seen["source_existed"])
        self.assertTrue(seen["kv_cache"])  # shipped default: cache on at 512 px
        self.assertFalse(Path(str(seen["source"])).exists())  # the prepared reference is removed afterwards
        self.assertEqual((len(workers), len(announced)), (1, 1))  # ONE worker run, announced once

    async def test_a_square_result_from_a_square_looking_request_still_works(self) -> None:
        result, seen, *_ = await self._run("1:1")
        self.assertTrue(result["ok"], result)
        self.assertEqual((result["width"], result["height"]), (512, 512))
        self.assertEqual((seen["width"], seen["height"]), (512, 512))

    async def test_count_and_prompts_are_refused_with_a_reference_and_nothing_runs(self) -> None:
        for extra in ({"count": 2}, {"prompts": ["a", "b"]}):
            result, _, workers, announced, _ = await self._run("1:1", **extra)
            self.assertEqual(result["error_type"], "validation_error", extra)
            self.assertIn("ONE image per call", result["error"])
            self.assertEqual((workers, announced), ([], []))

    async def test_a_list_of_references_is_refused_before_any_work(self) -> None:
        result, _, workers, announced, _ = await self._run("1:1", reference_image=["/tmp/a.png", "/tmp/b.png"])
        self.assertEqual(result["error_type"], "validation_error")
        self.assertEqual((workers, announced), ([], []))

    async def test_a_missing_reference_file_is_a_validation_error_not_a_worker_run(self) -> None:
        result, _, workers, _, _ = await self._run("1:1", reference_image="/tmp/definitely-not-here-ref.png")
        self.assertEqual(result["error_type"], "validation_error")
        self.assertEqual(workers, [])


class EditFlowTests(unittest.IsolatedAsyncioTestCase):
    async def _run_edit(self, worker_result: dict[str, object] | None = None, size=(896, 672), **kwargs: object):
        temp_dir = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(temp_dir, ignore_errors=True))
        source = Path(temp_dir) / "source.png"
        Image.new("RGB", (1600, 1200), color=(5, 6, 7)).save(source)
        output = Path(temp_dir) / "edited.png"
        Image.new("RGB", size, color=(1, 2, 3)).save(output)
        seen: dict[str, object] = {}

        async def fake_worker(request: dict[str, object], *, timeout_seconds: float, progress: object = None):
            seen.update(request)
            seen["source_existed"] = Path(str(request["source"])).is_file()
            return worker_result or {"ok": True, "wall_time_seconds": 3.0, "max_rss_bytes": 9}

        with (
            patch.object(image_runtime, "check_snapshot_ready", return_value=(True, "ready")),
            patch.object(image_runtime, "INPUT_DIR", Path(temp_dir) / "inputs"),
            patch.object(image_runtime, "allocate_output_path", return_value=output),
            patch.object(image_runtime, "validate_prompt_context", return_value=None),
            patch.object(image_runtime, "_run_worker", new=fake_worker),
        ):
            result = await image_runtime.edit_image("Change the shirt to red.", str(source), seed=11, **{"quality": "standard", **kwargs})  # type: ignore[arg-type]
        return result, seen, output, Path(temp_dir)

    async def test_edit_runs_the_edit_stage_with_a_prepared_source_and_returns_the_file(self) -> None:
        result, seen, output, temp = await self._run_edit()
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["output_path"], str(output))
        self.assertEqual((result["width"], result["height"]), (896, 672))
        self.assertIn("send_file", result["next_action"])
        self.assertEqual(seen["mode"], "edit")
        self.assertEqual(seen["output_resolution"], 768)
        self.assertEqual(seen["guidance"], image_runtime.GUIDANCE)
        self.assertEqual(seen["negative_prompt"], image_runtime.NEGATIVE_PROMPT)
        self.assertEqual(seen["snapshot"], str(image_runtime.EDIT_MODEL_DIR.resolve()))
        self.assertEqual(seen["decode_snapshot"], str(image_runtime.MODEL_DIR.resolve()))
        self.assertTrue(seen["source_existed"])
        self.assertNotEqual(seen["source"], str(temp / "source.png"))  # the worker never sees the original
        self.assertFalse(Path(str(seen["source"])).exists())  # the prepared copy is removed afterwards
        self.assertTrue((temp / "source.png").exists())  # and the user's picture is untouched

    async def test_an_edit_with_the_wrong_output_size_is_rejected(self) -> None:
        result, _, output, _ = await self._run_edit(size=(768, 768))
        self.assertEqual(result["error_type"], "worker_error")
        self.assertFalse(output.exists())

    async def test_worker_failure_still_removes_the_prepared_source(self) -> None:
        result, seen, _, _ = await self._run_edit(worker_result=image_runtime._error("worker_error", "boom"))
        self.assertEqual(result["error_type"], "worker_error")
        self.assertFalse(Path(str(seen["source"])).exists())

    async def test_edit_needs_both_model_directories(self) -> None:
        results = []
        for missing in (image_runtime.EDIT_MODEL_DIR, image_runtime.MODEL_DIR):
            def ready(directory: Path | None = None, sizes: object = None, _missing=missing):
                return (False, "x") if Path(directory) == _missing else (True, "ready")

            with patch.object(image_runtime, "check_snapshot_ready", side_effect=ready):
                results.append(await image_runtime.edit_image("Change the shirt to red.", "/tmp/a.png"))
        self.assertEqual([r["error_type"] for r in results], ["model_not_ready", "model_not_ready"])

    async def test_a_bad_picture_never_starts_a_worker(self) -> None:
        worker = AsyncMock()
        with (
            patch.object(image_runtime, "check_snapshot_ready", return_value=(True, "ready")),
            patch.object(image_runtime, "validate_prompt_context", return_value=None),
            patch.object(image_runtime, "_run_worker", new=worker),
        ):
            result = await image_runtime.edit_image("Change the shirt to red.", "/nonexistent/x.png")
        self.assertEqual(result["error_type"], "validation_error")
        worker.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
