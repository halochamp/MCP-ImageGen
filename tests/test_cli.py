"""Unit tests for the MCP-imageGen CLI (cli.py)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import cli  # noqa: E402
import image_runtime  # noqa: E402


class CliTests(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_status_json_reports_readiness(self) -> None:
        with patch.object(
            image_runtime, "check_snapshot_ready", side_effect=[(True, "ready"), (True, "ready")]
        ):
            code, out, err = self._run_cli(["status", "--json"])
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertTrue(data["generate_model"]["ready"])
        self.assertTrue(data["edit_model"]["ready"])

    def test_status_returns_nonzero_when_model_missing(self) -> None:
        with patch.object(
            image_runtime,
            "check_snapshot_ready",
            side_effect=[(False, "missing"), (True, "ready")],
        ):
            code, out, _ = self._run_cli(["status", "--json"])
        self.assertEqual(code, 1)
        data = json.loads(out)
        self.assertFalse(data["ok"])

    def test_generate_single_plain_and_output_copy(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            generated = temp / "gen.png"
            Image.new("RGB", (64, 64), (10, 20, 30)).save(generated, format="PNG")
            dest = temp / "copied" / "out.png"

            fake_result = {
                "ok": True,
                "status": "completed",
                "output_path": str(generated),
                "seed": 42,
                "wall_time_seconds": 1.2,
            }
            mock_gen = AsyncMock(return_value=fake_result)
            with patch.object(image_runtime, "generate_image", new=mock_gen):
                code, out, err = self._run_cli(
                    ["generate", "a cat", "-a", "16:9", "-s", "28", "--seed", "42", "-Q", "high", "-o", str(dest)]
                )

            self.assertEqual(code, 0, err)
            self.assertEqual(out.strip(), str(dest.resolve()))
            self.assertTrue(dest.is_file())
            self.assertEqual(mock_gen.await_args.args, ("a cat",))
            kwargs = mock_gen.await_args.kwargs
            self.assertEqual(kwargs["aspect_ratio"], "16:9")
            self.assertEqual(kwargs["steps"], 28)
            self.assertEqual(kwargs["seed"], 42)
            self.assertEqual(kwargs["count"], 1)
            self.assertEqual(kwargs["quality"], "high")

    def test_generate_batch_json_and_copy_to_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            p1, p2 = temp / "a.png", temp / "b.png"
            Image.new("RGB", (32, 32), (1, 2, 3)).save(p1, format="PNG")
            Image.new("RGB", (32, 32), (4, 5, 6)).save(p2, format="PNG")
            out_dir = temp / "batch_out"

            fake_result = {
                "ok": True,
                "status": "completed",
                "output_path": str(p1),
                "output_paths": [str(p1), str(p2)],
                "seed": 10,
                "wall_time_seconds": 2.4,
            }
            mock_gen = AsyncMock(return_value=fake_result)
            with patch.object(image_runtime, "generate_image", new=mock_gen):
                code, out, err = self._run_cli(
                    ["gen", "--prompts", "cat", "--prompts", "dog", "-o", str(out_dir), "--json", "-q"]
                )

            self.assertEqual(code, 0, err)
            data = json.loads(out)
            self.assertEqual(len(data["copied_to"]), 2)
            self.assertTrue(all(Path(p).is_file() for p in data["copied_to"]))
            self.assertEqual(mock_gen.await_args.kwargs["prompts"], ["cat", "dog"])

    def test_generate_rejects_both_positional_and_flag_prompt(self) -> None:
        code, out, err = self._run_cli(["generate", "cat", "--prompt", "dog", "--json"])
        self.assertEqual(code, 1)
        data = json.loads(out)
        self.assertEqual(data["error_type"], "validation_error")
        self.assertEqual(err, "")

    def test_generate_reference_resolves_relative_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            ref = temp / "ref.png"
            Image.new("RGB", (64, 64), (7, 8, 9)).save(ref, format="PNG")
            mock_gen = AsyncMock(
                return_value={
                    "ok": True,
                    "status": "completed",
                    "output_path": str(temp / "out.png"),
                    "seed": 7,
                    "wall_time_seconds": 1.0,
                }
            )
            old_cwd = os.getcwd()
            try:
                os.chdir(temp)
                with patch.object(image_runtime, "generate_image", new=mock_gen):
                    code, _, err = self._run_cli(
                        ["generate", "same subject on a beach", "-r", "ref.png", "-q"]
                    )
            finally:
                os.chdir(old_cwd)
            self.assertEqual(code, 0, err)
            self.assertEqual(mock_gen.await_args.kwargs["reference_image"], str(ref.resolve()))

    def test_edit_command_resolves_path_and_returns_error_code(self) -> None:
        mock_edit = AsyncMock(
            return_value={
                "ok": False,
                "status": "error",
                "error_type": "validation_error",
                "error": "image_path does not point to an existing file.",
            }
        )
        with patch.object(image_runtime, "edit_image", new=mock_edit):
            code, out, err = self._run_cli(["edit", "missing.png", "Change shirt to red."])
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("validation_error", err)
        called_path = mock_edit.await_args.args[1]
        self.assertTrue(Path(called_path).is_absolute())

    def test_wrapper_script_runs_help(self) -> None:
        wrapper = PROJECT_DIR / "imagegen"
        proc = subprocess.run(
            [str(wrapper), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("generate", proc.stdout)
        self.assertIn("edit", proc.stdout)
        self.assertIn("status", proc.stdout)


if __name__ == "__main__":
    unittest.main()
