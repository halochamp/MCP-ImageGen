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


class ContinueTests(unittest.TestCase):
    def test_mflux_starts_at_the_step_the_request_names(self) -> None:
        try:
            from mflux.models.common.config import ModelConfig
            from mflux.models.common.config.config import Config
        except ImportError:
            self.skipTest("mflux is not installed")
        for steps in (25, 30, 40):
            for start in (1, 10, 14, 20):
                config = Config(
                    width=1328, height=1328, guidance=3.0, scheduler="linear", model_config=ModelConfig.qwen_image_21(),
                    num_inference_steps=steps, image_path="/x.png", image_strength=(start + 0.5) / steps,
                )
                self.assertEqual(config.init_time_step, start)


class SourceLatentsTests(unittest.TestCase):
    def test_mflux_gets_the_latents_of_the_encode_stage_and_only_for_that_size(self) -> None:
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx is not installed")
        with tempfile.TemporaryDirectory() as temp_dir:
            request = {"output": str(Path(temp_dir) / "a.png")}
            latents = mx.random.normal((1, 64, 4, 6))
            mx.save_safetensors(str(worker._source_latents_path(request)), {"latents": latents, "size": mx.array([64, 96])})
            vae = type("Vae", (), {})()
            worker._use_source_latents(vae, request)
            for pixels in (mx.zeros((1, 3, 64, 96)), mx.zeros((1, 3, 1, 64, 96))):  # both layouts of mflux
                self.assertTrue(mx.array_equal(vae.encode(pixels), latents).item())
            with self.assertRaises(RuntimeError):  # mflux cutting it into tiles must never pass unnoticed
                vae.encode(mx.zeros((1, 3, 1, 32, 32)))


class QuickModeTests(unittest.TestCase):
    """The parts of quick mode that mflux could change under us; no weights are loaded."""

    def test_without_the_fields_nothing_changes(self) -> None:
        self.assertEqual(worker._lora_arguments({}), {})
        self.assertEqual(worker._fast_schedule({}), "linear")

    def test_the_schedule_is_the_trained_nodes_with_the_shift_and_without_the_terminal(self) -> None:
        try:
            from mflux.models.common.config import ModelConfig
            from mflux.models.common.config.config import Config
        except ImportError:
            self.skipTest("mflux is not installed")
        import math

        name = worker._fast_schedule({"sigma_nodes": [1.0, 0.75, 0.5, 0.25]})
        config = Config(
            width=1024, height=1024, guidance=1.0, scheduler=name, model_config=ModelConfig.qwen_image_21(), num_inference_steps=4
        )
        mu = 0.5 + (0.9 - 0.5) / (8192 - 256) * (4096 - 256)  # the model card's numbers
        expected = [math.exp(mu) / (math.exp(mu) + 1 / node - 1) for node in (1.0, 0.75, 0.5, 0.25)] + [0.0]
        for got, want in zip(config.scheduler.sigmas.tolist(), expected, strict=True):
            self.assertAlmostEqual(got, want, places=4)

    def test_the_lora_is_not_baked_and_its_original_names_are_known(self) -> None:
        try:
            from mflux.models.qwen21.weights.qwen21_lora_mapping import Qwen21LoRAMapping
        except ImportError:
            self.skipTest("mflux is not installed")
        original = Qwen21LoRAMapping.__dict__["get_mapping"]
        self.addCleanup(setattr, Qwen21LoRAMapping, "get_mapping", original)
        arguments = worker._lora_arguments({"lora": "/x/lora.safetensors"})
        self.assertEqual(arguments, {"lora_paths": ["/x/lora.safetensors"], "lora_scales": [1.0], "bake_lora": False})
        targets = {target.model_path: target for target in Qwen21LoRAMapping.get_mapping()}
        target = targets["transformer_blocks.{block}.attn.to_q"]
        self.assertIn("transformer.transformer_blocks.{block}.attn.to_q.lora.up.weight", target.possible_up_patterns)
        self.assertIn("transformer.transformer_blocks.{block}.attn.to_q.lora.down.weight", target.possible_down_patterns)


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
