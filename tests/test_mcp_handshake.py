from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import image_runtime  # noqa: E402


class MCPHandshakeTests(unittest.IsolatedAsyncioTestCase):
    async def test_server_lists_exactly_the_four_tools_with_safe_schemas(self) -> None:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        parameters = StdioServerParameters(
            command=sys.executable,
            args=[str(PROJECT_DIR / "server.py")],
            cwd=str(PROJECT_DIR),
            env=env,
        )
        async with stdio_client(parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                initialized = await session.initialize()
                self.assertEqual(initialized.serverInfo.name, "MCP-imageGen")
                result = await session.list_tools()
                self.assertEqual(
                    {tool.name for tool in result.tools}, {"generate_image", "edit_image", "add_text", "design_image"}
                )
                tools = {tool.name: tool for tool in result.tools}
                edit_properties = tools["edit_image"].inputSchema["properties"]
                self.assertEqual(set(edit_properties), {"prompt", "image_path", "steps", "seed", "quality"})
                self.assertEqual(edit_properties["steps"]["default"], 25)
                for hidden in ("model", "snapshot", "output", "guidance", "negative_prompt", "mask", "strength"):
                    self.assertNotIn(hidden, edit_properties)
                text = tools["add_text"].inputSchema
                self.assertEqual(text["required"], ["image_path", "template", "title"])
                self.assertIn("poster", text["properties"]["template"]["enum"])
                self.assertEqual(
                    set(tools["design_image"].inputSchema["properties"]), {"html", "width", "height", "images", "change_of", "changes"}
                )
                properties = tools["generate_image"].inputSchema["properties"]
                self.assertEqual(
                    set(properties), {"prompt", "aspect_ratio", "steps", "seed", "count", "prompts", "reference_image", "continue_from", "quality"}
                )
                self.assertNotIn("prompt", tools["generate_image"].inputSchema.get("required", []))
                self.assertIn("prompts", properties)
                self.assertIsNone(properties["aspect_ratio"]["default"])
                self.assertEqual(properties["steps"]["default"], 25)
                self.assertEqual(properties["count"]["default"], 1)
                for schema in (properties, edit_properties):
                    self.assertEqual(schema["quality"]["default"], "quick")
                    self.assertEqual(schema["quality"]["enum"], ["quick", "standard", "high"])
                for hidden in (
                    "model", "snapshot", "output", "dtype", "tiled_decode",
                    "scheduler", "guidance", "negative_prompt", "width", "height",
                ):
                    self.assertNotIn(hidden, properties)

    @unittest.skipUnless(
        image_runtime.check_snapshot_ready()[0],
        "requires the pinned local Qwen model files",
    )
    async def test_server_rejects_an_over_context_prompt_before_starting_a_worker(
        self,
    ) -> None:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        parameters = StdioServerParameters(
            command=sys.executable,
            args=[str(PROJECT_DIR / "server.py")],
            cwd=str(PROJECT_DIR),
            env=env,
        )
        async with stdio_client(parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(
                    "generate_image", {"prompt": "a " * 1_000}
                )
        self.assertFalse(result.isError)
        self.assertIsInstance(result.structuredContent, dict)
        self.assertEqual(result.structuredContent["error_type"], "validation_error")  # type: ignore[index]

    async def test_server_rejects_an_unsupported_step_count_and_reports_progress(self) -> None:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        parameters = StdioServerParameters(
            command=sys.executable,
            args=[str(PROJECT_DIR / "server.py")],
            cwd=str(PROJECT_DIR),
            env=env,
        )
        progress_events: list[tuple[float, float | None, str | None]] = []

        async def on_progress(progress: float, total: float | None, message: str | None) -> None:
            progress_events.append((progress, total, message))

        async with stdio_client(parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(
                    "generate_image",
                    {"prompt": "a valid short prompt", "steps": 3, "quality": "standard"},
                    progress_callback=on_progress,
                )
        self.assertFalse(result.isError)
        self.assertIsInstance(result.structuredContent, dict)
        self.assertEqual(result.structuredContent["error_type"], "validation_error")  # type: ignore[index]
        # The server's progress notifications reach an MCP client over stdio.
        self.assertTrue(progress_events, "no progress notification reached the client")
        self.assertEqual(progress_events[0][1], 100)
        self.assertTrue(progress_events[0][2])

    async def test_server_rejects_an_unknown_aspect_ratio(self) -> None:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        parameters = StdioServerParameters(
            command=sys.executable,
            args=[str(PROJECT_DIR / "server.py")],
            cwd=str(PROJECT_DIR),
            env=env,
        )
        async with stdio_client(parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(
                    "generate_image", {"prompt": "a valid short prompt", "aspect_ratio": "21:9"}
                )
        self.assertEqual(result.structuredContent["error_type"], "validation_error")  # type: ignore[index]


    async def test_edit_image_rejects_a_missing_file_and_reports_progress(self) -> None:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        parameters = StdioServerParameters(
            command=sys.executable,
            args=[str(PROJECT_DIR / "server.py")],
            cwd=str(PROJECT_DIR),
            env=env,
        )
        events: list[str] = []

        async def on_progress(progress: float, total: float | None, message: str | None) -> None:
            events.append(message or "")

        async with stdio_client(parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(
                    "edit_image",
                    {"prompt": "Change the shirt to red.", "image_path": "/nonexistent/picture.png", "steps": 3, "quality": "standard"},
                    progress_callback=on_progress,
                )
        self.assertFalse(result.isError)
        self.assertEqual(result.structuredContent["error_type"], "validation_error")  # type: ignore[index]
        self.assertTrue(events)


if __name__ == "__main__":
    unittest.main()
