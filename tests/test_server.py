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
            count: int,
            prompts: object,
            reference_image: object,
            continue_from: object,
            quality: str,
            progress: object,
            on_image: object,
        ) -> dict[str, object]:
            self.assertIsNone(reference_image)  # a plain text-to-image call carries no reference
            self.assertIsNone(continue_from)
            self.assertEqual(quality, "quick")
            self.assertEqual(
                (prompt, aspect_ratio, steps, seed, count, prompts),
                ("hello", "16:9", 25, 42, 1, None),
            )
            self.assertTrue(callable(on_image))  # a single picture is announced too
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

    async def test_count_reaches_the_runtime_and_is_documented_for_the_agent(self) -> None:
        runtime = AsyncMock(return_value={"ok": True})
        with patch.object(server.image_runtime, "generate_image", new=runtime):
            await server.generate_image("hello", count=5, ctx=_CapturingContext())  # type: ignore[arg-type]
        self.assertEqual(runtime.await_args.kwargs["count"], 5)
        with patch.object(server.image_runtime, "generate_image", new=runtime):
            await server.generate_image(prompts=["a", "b"], ctx=_CapturingContext())  # type: ignore[arg-type]
        self.assertEqual(runtime.await_args.kwargs["prompts"], ["a", "b"])
        self.assertIsNone(runtime.await_args.args[0])  # no single prompt alongside prompts
        tools = {tool.name: tool for tool in await server.mcp.list_tools()}
        for text in (server.mcp.instructions, tools["generate_image"].description):
            self.assertIn("count", text)
            self.assertIn("prompts", text)
            self.assertIn("1-5", text)
        self.assertNotIn("count", tools["edit_image"].inputSchema["properties"])

    async def test_each_finished_image_of_a_queue_is_announced_with_a_file_ready_line(self) -> None:
        context = _CapturingContext()
        paths = [f"/tmp/queue_{i}.png" for i in range(3)]

        async def fake_runtime(prompt: object = None, *, on_image: object = None, **_: object) -> dict[str, object]:
            for path in paths:
                await on_image({"output_path": path})  # type: ignore[misc]
            return {"ok": True}

        with patch.object(server.image_runtime, "generate_image", new=AsyncMock(side_effect=fake_runtime)):
            await server.generate_image(prompts=["a", "b", "c"], ctx=context)  # type: ignore[arg-type]
        ready = [e for e in context.events if "file-ready: " in e[2]]
        self.assertEqual(len(ready), 3)
        for index, (event, path) in enumerate(zip(ready, paths), start=1):
            self.assertEqual(event[2].split("\n"), [f"ภาพที่ {index}/3 เสร็จแล้ว", f"file-ready: {path}"])
            self.assertAlmostEqual(event[0], index / 3 * 100)
        values = [e[0] for e in context.events]
        self.assertEqual(values, sorted(values))

    async def test_a_single_image_is_announced_too_so_parallel_calls_deliver_one_by_one(self) -> None:
        # An agent may issue several generate_image calls at once; they only return together, so
        # each finished picture must be announced by its own call.
        for kwargs in ({}, {"count": 1}, {"prompts": ["only one"]}):
            context = _CapturingContext()

            async def fake_runtime(prompt: object = None, *, on_image: object = None, **_: object) -> dict[str, object]:
                await on_image({"output_path": "/tmp/solo.png"})  # type: ignore[misc]
                return {"ok": True}

            with patch.object(server.image_runtime, "generate_image", new=AsyncMock(side_effect=fake_runtime)):
                await server.generate_image("x" if "prompts" not in kwargs else None, ctx=context, **kwargs)  # type: ignore[arg-type]
            ready = [e for e in context.events if "file-ready: " in e[2]]
            self.assertEqual(len(ready), 1, kwargs)
            self.assertEqual(ready[0][2].split("\n"), ["ภาพเสร็จแล้ว", "file-ready: /tmp/solo.png"])
            self.assertEqual(ready[0][0], 100.0)

    async def test_count_variations_are_announced_with_their_position(self) -> None:
        context = _CapturingContext()

        async def fake_runtime(prompt: object = None, *, on_image: object = None, **_: object) -> dict[str, object]:
            await on_image({"output_path": "/tmp/v1.png"})  # type: ignore[misc]
            return {"ok": True}

        with patch.object(server.image_runtime, "generate_image", new=AsyncMock(side_effect=fake_runtime)):
            await server.generate_image("x", count=4, ctx=context)  # type: ignore[arg-type]
        ready = [e for e in context.events if "file-ready: " in e[2]]
        self.assertEqual(ready[0][2].split("\n")[0], "ภาพที่ 1/4 เสร็จแล้ว")

    async def test_edit_guidance_reaches_instructions_and_tool_description(self) -> None:
        tools = {tool.name: tool for tool in await server.mcp.list_tools()}
        description = tools["edit_image"].description
        self.assertIn("may slide the whole picture", description)  # agents read this text, not the docstring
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

        async def fake_runtime(prompt: str, image_path: str, *, steps: int, seed: int | None, quality: str, progress: object):
            self.assertEqual(quality, "quick")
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
        self.assertEqual(set(signature.parameters), {"prompt", "image_path", "steps", "seed", "quality", "ctx"})

    def test_public_defaults_are_fixed(self) -> None:
        signature = inspect.signature(server.generate_image)
        self.assertIsNone(signature.parameters["aspect_ratio"].default)  # none: 1:1, or the shape the prompt names
        self.assertEqual(signature.parameters["steps"].default, 25)
        self.assertEqual(signature.parameters["seed"].default, None)
        self.assertEqual(signature.parameters["count"].default, 1)
        for removed in ("width", "height"):
            self.assertNotIn(removed, signature.parameters)

    async def test_reference_mode_is_one_optional_string_parameter_and_is_documented(self) -> None:
        tools = {tool.name: tool for tool in await server.mcp.list_tools()}
        schema = tools["generate_image"].inputSchema["properties"]["reference_image"]
        self.assertEqual({branch.get("type") for branch in schema["anyOf"]}, {"string", "null"})  # ONE path, never a list
        self.assertNotIn("reference_image", tools["generate_image"].inputSchema.get("required", []))
        self.assertNotIn("reference_image", tools["edit_image"].inputSchema["properties"])
        for text in (tools["generate_image"].description, server.mcp.instructions):
            self.assertIn("reference_image", text)
            self.assertIn("ONE picture", text)
            self.assertIn("edit_image", text)  # the guide says when to edit instead

    async def test_reference_image_reaches_the_runtime_and_is_announced_like_any_picture(self) -> None:
        seen: dict[str, object] = {}

        async def fake_runtime(prompt: object = None, *, reference_image: object = None, on_image: object = None, **kw: object):
            seen.update(prompt=prompt, reference_image=reference_image, count=kw.get("count"), prompts=kw.get("prompts"))
            result = {"ok": True, "status": "completed", "output_path": "/tmp/new.png", "mode": "reference"}
            await on_image(result)  # type: ignore[misc]
            return result

        context = _CapturingContext()
        with patch.object(server.image_runtime, "generate_image", new=AsyncMock(side_effect=fake_runtime)):
            result = await server.generate_image(
                "The same woman, now on a beach.", reference_image="/tmp/ref.png", ctx=context  # type: ignore[arg-type]
            )
        self.assertEqual(result["mode"], "reference")
        self.assertEqual((seen["reference_image"], seen["count"], seen["prompts"]), ("/tmp/ref.png", 1, None))
        self.assertTrue(any("file-ready: /tmp/new.png" in str(message) for _, _, message in context.events), context.events)

    async def test_thai_letters_in_a_prompt_are_sent_to_add_text(self) -> None:
        with patch.object(server.image_runtime, "generate_image") as generate, patch.object(server.image_runtime, "edit_image") as edit:
            for result in (
                await server.generate_image(prompt='A poster with the text "เทศกาล"'),
                await server.generate_image(prompts=["a cat", "แมว"]),
                await server.edit_image("เปลี่ยนสี", "/tmp/x.png"),
            ):
                self.assertFalse(result["ok"])
                self.assertIn("add_text", str(result["error"]))
        generate.assert_not_called()
        edit.assert_not_called()

    def test_implementation_has_exactly_the_four_public_tools(self) -> None:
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
        self.assertEqual(tool_names, ["generate_image", "edit_image", "add_text", "design_image"])


if __name__ == "__main__":
    unittest.main()
