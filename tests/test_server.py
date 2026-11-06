from __future__ import annotations

import ast
import inspect
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import server  # noqa: E402


class _CapturingContext:
    def __init__(self) -> None:
        self.events: list[tuple[float, float | None, str | None]] = []

    async def report_progress(
        self, progress: float, total: float | None, message: str | None
    ) -> None:
        self.events.append((progress, total, message))


class ServerToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_guidance_reaches_server_instructions_and_tool_description(self) -> None:
        tools = await server.mcp.list_tools()
        description = next(tool.description for tool in tools if tool.name == "generate_image")
        self.assertIn("send_file", server.mcp.instructions)
        for text in (server.mcp.instructions, description):
            self.assertIn("Prompt guide", text)
            self.assertIn("aspect_ratio", text)
            self.assertIn("1:1", text)
        self.assertIn("next_action", description)
        self.assertIn("progress", description)

    async def test_tool_calls_runtime_once_and_passes_structured_result(self) -> None:
        context = _CapturingContext()
        expected = {"ok": True, "status": "completed", "output_path": "/tmp/image.png"}

        async def fake_runtime(
            prompt: str,
            *,
            aspect_ratio: str,
            steps: int,
            seed: int | None,
            progress: object,
        ) -> dict[str, object]:
            self.assertEqual(
                (prompt, aspect_ratio, steps, seed),
                ("hello", "16:9", 25, 42),
            )
            await progress(5, "ตรวจคำขอ")  # type: ignore[misc]
            await progress(60, "กำลังสร้างภาพ 12/25")  # type: ignore[misc]
            await progress(100, "ภาพพร้อมแล้ว")  # type: ignore[misc]
            return expected

        runtime = AsyncMock(side_effect=fake_runtime)
        with patch.object(server.image_runtime, "generate_image", new=runtime):
            result = await server.generate_image(
                "hello", aspect_ratio="16:9", seed=42, ctx=context  # type: ignore[arg-type]
            )
        self.assertEqual(result, expected)
        runtime.assert_awaited_once()
        self.assertEqual(
            context.events,
            [
                (5, 100, "ตรวจคำขอ"),
                (60, 100, "กำลังสร้างภาพ 12/25"),
                (100, 100, "ภาพพร้อมแล้ว"),
            ],
        )

    async def test_progress_failure_does_not_break_a_completed_generation(self) -> None:
        class _Broken:
            async def report_progress(self, *_: object) -> None:
                raise RuntimeError("client went away")

        async def fake_runtime(prompt: str, *, progress: object, **_: object) -> dict[str, object]:
            await progress(50, "halfway")  # type: ignore[misc]
            return {"ok": True}

        with patch.object(server.image_runtime, "generate_image", new=AsyncMock(side_effect=fake_runtime)):
            result = await server.generate_image("hello", ctx=_Broken())  # type: ignore[arg-type]
        self.assertEqual(result, {"ok": True})

    async def test_edit_guidance_reaches_instructions_and_tool_description(self) -> None:
        tools = {tool.name: tool for tool in await server.mcp.list_tools()}
        description = tools["edit_image"].description
        for text in (server.mcp.instructions, description):
            self.assertIn("Edit guide", text)
            self.assertIn("Keep everything else unchanged", text)
            self.assertIn("image_path", text)
        self.assertIn("next_action", description)
        self.assertIn("progress", description)
        self.assertIn("edit_image", server.mcp.instructions)

    async def test_edit_tool_calls_runtime_and_reports_progress(self) -> None:
        context = _CapturingContext()
        expected = {"ok": True, "status": "completed", "output_path": "/tmp/edited.png"}

        async def fake_runtime(prompt: str, image_path: str, *, steps: int, seed: int | None, progress: object):
            self.assertEqual((prompt, image_path, steps, seed), ("Change the shirt to red.", "/tmp/in.png", 25, 7))
            await progress(60, "กำลังสร้างภาพ 12/25")  # type: ignore[misc]
            return expected

        runtime = AsyncMock(side_effect=fake_runtime)
        with patch.object(server.image_runtime, "edit_image", new=runtime):
            result = await server.edit_image(
                "Change the shirt to red.", "/tmp/in.png", seed=7, ctx=context  # type: ignore[arg-type]
            )
        self.assertEqual(result, expected)
        runtime.assert_awaited_once()
        self.assertEqual(context.events, [(60, 100, "กำลังสร้างภาพ 12/25")])

    def test_edit_defaults_are_fixed(self) -> None:
        signature = inspect.signature(server.edit_image)
        self.assertEqual(signature.parameters["steps"].default, 25)
        self.assertEqual(signature.parameters["seed"].default, None)
        self.assertEqual(set(signature.parameters), {"prompt", "image_path", "steps", "seed", "ctx"})

    def test_public_defaults_are_fixed(self) -> None:
        signature = inspect.signature(server.generate_image)
        self.assertEqual(signature.parameters["aspect_ratio"].default, "1:1")
        self.assertEqual(signature.parameters["steps"].default, 25)
        self.assertEqual(signature.parameters["seed"].default, None)
        for removed in ("width", "height", "count"):
            self.assertNotIn(removed, signature.parameters)

    def test_implementation_has_exactly_the_two_public_tools(self) -> None:
        tree = ast.parse((PROJECT_DIR / "server.py").read_text(encoding="utf-8"))
        tool_names = []
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call) and isinstance(
                    decorator.func, ast.Attribute
                ):
                    if (
                        isinstance(decorator.func.value, ast.Name)
                        and decorator.func.value.id == "mcp"
                    ):
                        if decorator.func.attr == "tool":
                            tool_names.append(node.name)
        self.assertEqual(tool_names, ["generate_image", "edit_image"])


if __name__ == "__main__":
    unittest.main()
