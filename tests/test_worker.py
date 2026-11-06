from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import worker  # noqa: E402  (imports only the standard library, no MLX)


class _Stdin(io.StringIO):
    def close(self) -> None:  # keep what was written readable after the runner closes it
        self.captured = self.getvalue()
        super().close()


class _FakeChild:
    """Stands in for one stage's subprocess: replays stdout lines, records stdin."""

    def __init__(self, lines: list[dict], returncode: int = 0) -> None:
        self.stdin = _Stdin()
        self.stdout = io.StringIO("".join(json.dumps(line) + "\n" for line in lines))
        self.returncode = returncode

    def poll(self):
        return self.returncode

    def wait(self):
        return self.returncode

    def kill(self) -> None:
        self.returncode = -9


def _request(output: Path) -> dict[str, object]:
    return {"prompt": "p", "steps": 25, "seed": 1, "output": str(output), "snapshot": "/tmp/x"}


class StageRunnerTests(unittest.TestCase):
    def test_progress_lines_are_forwarded_and_the_result_is_returned(self) -> None:
        child = _FakeChild(
            [
                {"event": "progress", "stage": "loading", "step": 0, "total": 0},
                {"event": "progress", "stage": "denoising", "step": 3, "total": 25},
                {"ok": True, "wall_time_seconds": 1.0, "max_rss_bytes": 5, "mlx_peak_bytes": 7},
            ]
        )
        out = io.StringIO()
        with patch.object(worker.subprocess, "Popen", return_value=child), patch.object(sys, "stdout", out):
            result = worker._run_stage("--denoise", _request(Path("/tmp/a.png")))
        self.assertEqual(result["mlx_peak_bytes"], 7)
        forwarded = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([line["stage"] for line in forwarded], ["loading", "denoising"])
        self.assertEqual(json.loads(child.stdin.captured)["steps"], 25)

    def test_a_stage_that_fails_raises(self) -> None:
        for child in (_FakeChild([{"ok": False}], returncode=1), _FakeChild([], returncode=0)):
            with patch.object(worker.subprocess, "Popen", return_value=child):
                with self.assertRaises(RuntimeError):
                    worker._run_stage("--decode", _request(Path("/tmp/a.png")))

    def test_latents_file_sits_next_to_the_output_and_is_not_a_png(self) -> None:
        path = worker._latents_path({"output": "/x/y/abc.png"})
        self.assertEqual(path, Path("/x/y/abc.latents.safetensors"))
        self.assertNotEqual(path.suffix, ".png")


class OrchestratorTests(unittest.TestCase):
    def _run(self, stage_results: list[object], output: Path) -> tuple[int, list[dict]]:
        calls: list[str] = []

        def fake_stage(stage: str, request: object) -> dict[str, object]:
            calls.append(stage)
            result = stage_results.pop(0)
            if isinstance(result, Exception):
                raise result
            worker._latents_path(request).write_bytes(b"latents")  # type: ignore[arg-type]
            return result  # type: ignore[return-value]

        out = io.StringIO()
        stdin = io.StringIO(json.dumps(_request(output)))
        with (
            patch.object(worker, "_run_stage", side_effect=fake_stage),
            patch.object(sys, "stdin", stdin),
            patch.object(sys, "stdout", out),
            patch.object(worker.signal, "signal"),
        ):
            code = worker._orchestrate()
        self.orchestrated_calls = calls
        return code, [json.loads(line) for line in out.getvalue().splitlines()]

    def test_denoise_then_decode_run_in_separate_processes_and_latents_are_removed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "img.png"
            code, lines = self._run(
                [
                    {"ok": True, "max_rss_bytes": 5, "mlx_peak_bytes": 50},
                    {"ok": True, "max_rss_bytes": 3, "mlx_peak_bytes": 40},
                ],
                output,
            )
            self.assertEqual(code, 0)
            self.assertEqual(self.orchestrated_calls, ["--denoise", "--decode"])
            self.assertEqual(lines[-1]["ok"], True)
            self.assertEqual(lines[-1]["max_rss_bytes"], 5)
            self.assertEqual(lines[-1]["mlx_peak_bytes"], 50)
            self.assertFalse(worker._latents_path({"output": str(output)}).exists())

    def test_edit_mode_runs_the_edit_stage_then_decode(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "img.png"
            request = {**_request(output), "mode": "edit"}
            seen: list[str] = []

            def fake_stage(stage: str, req: object) -> dict[str, object]:
                seen.append(stage)
                return {"ok": True, "max_rss_bytes": 1, "mlx_peak_bytes": 1}

            with (
                patch.object(worker, "_run_stage", side_effect=fake_stage),
                patch.object(sys, "stdin", io.StringIO(json.dumps(request))),
                patch.object(sys, "stdout", io.StringIO()),
                patch.object(worker.signal, "signal"),
            ):
                self.assertEqual(worker._orchestrate(), 0)
        self.assertEqual(seen, ["--edit", "--decode"])

    def test_a_failing_denoise_skips_decode_and_still_removes_latents(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "img.png"
            worker._latents_path({"output": str(output)}).write_bytes(b"stale")
            code, lines = self._run([RuntimeError("--denoise stage failed")], output)
            self.assertEqual(code, 1)
            self.assertEqual(self.orchestrated_calls, ["--denoise"])
            self.assertEqual(lines[-1], {"ok": False, "error": "Native image generation failed."})
            self.assertFalse(worker._latents_path({"output": str(output)}).exists())


if __name__ == "__main__":
    unittest.main()
