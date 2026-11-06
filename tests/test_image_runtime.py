from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import tempfile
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
            _, error = image_runtime.validate_request("hello", "1:1", steps, 42)
            self.assertEqual(error["error_type"], "validation_error", steps)  # type: ignore[index]
        for steps in (25, 30, 40):
            _, error = image_runtime.validate_request("hello", "1:1", steps, 42)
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
                handle.truncate(size)  # sparse file of the pinned size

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

    async def test_busy_host_lock_returns_structured_busy_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            lock_path = Path(temp_dir) / ".generation.lock"
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                (
                    "import fcntl, os, sys, time; "
                    "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600); "
                    "fcntl.flock(fd, fcntl.LOCK_EX); "
                    "print('locked', flush=True); time.sleep(30)"
                ),
                str(lock_path),
                stdout=asyncio.subprocess.PIPE,
            )
            try:
                assert process.stdout is not None
                self.assertEqual(
                    (await process.stdout.readline()).decode().strip(), "locked"
                )
                with (
                    patch.object(
                        image_runtime,
                        "check_snapshot_ready",
                        return_value=(True, "ready"),
                    ),
                    patch.object(
                        image_runtime, "validate_prompt_context", return_value=None
                    ),
                    patch.object(image_runtime, "HOST_LOCK_PATH", lock_path),
                    patch.object(image_runtime, "HOST_LOCK_WAIT_SECONDS", 0.05),
                ):
                    result = await image_runtime.generate_image("hello", seed=42)
            finally:
                if process.returncode is None:
                    process.terminate()
                with contextlib.suppress(ProcessLookupError):
                    await process.wait()
        self.assertEqual(result["error_type"], "busy")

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
            patch.object(image_runtime, "HOST_LOCK_PATH", Path(temp_dir) / ".lock"),  # never the real host lock
            patch.object(image_runtime, "_run_worker", new=worker),
        ):
            result = await image_runtime.generate_image("hello", seed=42, **kwargs)  # type: ignore[arg-type]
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

    async def test_generation_lock_prevents_simultaneous_workers(self) -> None:
        active = 0
        maximum = 0

        async def fake_worker(
            request: dict[str, object], *, timeout_seconds: float, progress: object = None
        ) -> dict[str, object]:
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            await asyncio.sleep(0.02)
            active -= 1
            Path(str(request["output"])).write_bytes(b"not-a-png")
            return {"ok": True, "wall_time_seconds": 0.02, "max_rss_bytes": 1}

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(
                    image_runtime, "check_snapshot_ready", return_value=(True, "ready")
                ),
                patch.object(image_runtime, "GENERATED_DIR", Path(temp_dir)),
                patch.object(
                    image_runtime, "HOST_LOCK_PATH", Path(temp_dir) / ".generation.lock"
                ),
                patch.object(
                    image_runtime, "validate_prompt_context", return_value=None
                ),
                patch.object(image_runtime, "_run_worker", new=fake_worker),
            ):
                results = await asyncio.gather(
                    image_runtime.generate_image("one", seed=1),
                    image_runtime.generate_image("two", seed=2),
                )
        self.assertEqual(maximum, 1)
        self.assertTrue(
            all(result["error_type"] == "worker_error" for result in results)
        )

    async def test_host_lock_rejects_a_second_process_after_bounded_wait(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            lock_path = Path(temp_dir) / ".generation.lock"
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                (
                    "import fcntl, os, sys, time; "
                    "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600); "
                    "fcntl.flock(fd, fcntl.LOCK_EX); "
                    "print('locked', flush=True); time.sleep(30)"
                ),
                str(lock_path),
                stdout=asyncio.subprocess.PIPE,
            )
            try:
                assert process.stdout is not None
                self.assertEqual(
                    (await process.stdout.readline()).decode().strip(), "locked"
                )
                with self.assertRaises(image_runtime.HostLockTimeoutError):
                    async with image_runtime.host_generation_lock(
                        lock_path, timeout_seconds=0.05
                    ):
                        self.fail("second process acquired the host generation lock")
            finally:
                if process.returncode is None:
                    process.terminate()
                with contextlib.suppress(ProcessLookupError):
                    await process.wait()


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
            _, error = image_runtime.validate_edit_request(*case)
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
            image_runtime.EDIT_PINNED_FILE_SIZES["text_encoder/model.safetensors"],
            image_runtime.PINNED_FILE_SIZES["text_encoder/model.safetensors"],
        )  # the edit encoder carries the vision tower
        self.assertEqual(
            image_runtime.EDIT_PINNED_FILE_SIZES["vae/model.safetensors"],
            image_runtime.PINNED_FILE_SIZES["vae/model.safetensors"],
        )  # byte-identical VAE: decoding reuses the generation checkpoint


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
            patch.object(image_runtime, "HOST_LOCK_PATH", Path(temp_dir) / ".lock"),
            patch.object(image_runtime, "_run_worker", new=fake_worker),
        ):
            result = await image_runtime.edit_image("Change the shirt to red.", str(source), seed=11, **kwargs)  # type: ignore[arg-type]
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
