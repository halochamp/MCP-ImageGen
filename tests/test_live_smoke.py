from __future__ import annotations

import os
import unittest
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parents[1]
VENV_PYTHON = PROJECT_DIR / ".venv" / "bin" / "python"


@unittest.skipUnless(
    os.environ.get("MCP_IMAGEGEN_LIVE") == "1",
    "set MCP_IMAGEGEN_LIVE=1 to run the live MLX/MCP acceptance smoke",
)
class LiveSmokeTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_mcp_stdio_generation(self) -> None:
        self.assertTrue(
            VENV_PYTHON.is_file(), f"missing dedicated interpreter: {VENV_PYTHON}"
        )
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["MCP_IMAGEGEN_LIVE"] = "1"
        parameters = StdioServerParameters(
            command=str(VENV_PYTHON),
            args=[str(PROJECT_DIR / "server.py")],
            cwd=str(PROJECT_DIR),
            env=env,
        )
        progress_messages: list[str] = []

        async def on_progress(progress: float, total: float | None, message: str | None) -> None:
            progress_messages.append(message or "")

        async with stdio_client(parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(
                    "generate_image",
                    {
                        "prompt": "A calm English countryside landscape at sunrise",
                        "aspect_ratio": "4:3",
                        "seed": 42,
                    },
                    progress_callback=on_progress,
                )
        self.assertFalse(result.isError)
        self.assertIsInstance(result.structuredContent, dict)
        structured = result.structuredContent
        self.assertEqual(structured["ok"], True)  # type: ignore[index]
        self.assertEqual(structured["status"], "completed")  # type: ignore[index]
        output_path = Path(structured["output_path"])  # type: ignore[index]
        self.assertTrue(output_path.is_file())
        with Image.open(output_path) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.size, (1152, 864))
            image.verify()
        # The user must see what the tool is doing while it works (load, encode, steps, decode).
        joined = "\n".join(progress_messages)
        for expected in ("กำลังโหลดโมเดล", "กำลังแปลง prompt", "กำลังสร้างภาพ 1/25", "กำลังสร้างภาพ 25/25", "กำลังถอดรหัส"):
            self.assertIn(expected, joined)
        self.assertGreater(float(structured["wall_time_seconds"]), 0)  # type: ignore[index]
        self.assertGreater(int(structured["max_rss_bytes"]), 0)  # type: ignore[index]
        print(
            "LIVE_IMAGE "
            f"path={output_path} "
            f"wall_time_seconds={structured['wall_time_seconds']} "
            f"max_rss_bytes={structured['max_rss_bytes']}"
        )


if __name__ == "__main__":
    unittest.main()
