from __future__ import annotations

import hashlib
import os
import unittest
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parents[1]
VENV_PYTHON = PROJECT_DIR / ".venv" / "bin" / "python"

CASES = (
    {
        "name": "portrait-9x16",
        "prompt": (
            "Editorial portrait photograph of a ceramic artist in a bright studio, "
            "three-quarter view, natural window light, textured linen apron, calm expression"
        ),
        "aspect_ratio": "9:16",
        "seed": 101,
        "size": (720, 1280),
    },
    {
        "name": "landscape-16x9",
        "prompt": (
            "Wide landscape of a lighthouse on a cliff at dawn, misty sea, dramatic clouds, "
            "golden light"
        ),
        "aspect_ratio": "16:9",
        "seed": 202,
        "size": (1280, 720),
    },
    {
        "name": "sign-4x3",
        "prompt": (
            "A cozy coffee shop at dusk, a chalkboard sign that reads HAPPY BEAN COFFEE, "
            "warm lights, rain on the street"
        ),
        "aspect_ratio": "4:3",
        "seed": 303,
        "size": (1152, 864),
    },
    {
        "name": "default-square",
        "prompt": "A red fox running through fresh snow, late-afternoon winter sunlight",
        "seed": 404,
        "size": (1024, 1024),
    },
)


@unittest.skipUnless(
    os.environ.get("MCP_IMAGEGEN_LIVE_MATRIX") == "1",
    "set MCP_IMAGEGEN_LIVE_MATRIX=1 to run the diverse live MCP acceptance matrix",
)
class LiveMatrixTests(unittest.IsolatedAsyncioTestCase):
    async def test_diverse_real_mcp_generations(self) -> None:
        self.assertTrue(
            VENV_PYTHON.is_file(), f"missing dedicated interpreter: {VENV_PYTHON}"
        )
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        parameters = StdioServerParameters(
            command=str(VENV_PYTHON),
            args=[str(PROJECT_DIR / "server.py")],
            cwd=str(PROJECT_DIR),
            env=env,
        )
        async with stdio_client(parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                for case in CASES:
                    request = {
                        key: value for key, value in case.items() if key not in ("name", "size")
                    }
                    result = await session.call_tool("generate_image", request)
                    self.assertFalse(result.isError, case["name"])
                    self.assertIsInstance(result.structuredContent, dict)
                    structured = result.structuredContent
                    self.assertEqual(structured["ok"], True, case["name"])  # type: ignore[index]
                    self.assertEqual(structured["status"], "completed", case["name"])  # type: ignore[index]
                    self.assertEqual((structured["width"], structured["height"]), case["size"], case["name"])  # type: ignore[index]
                    self.assertEqual(structured["steps"], 25, case["name"])  # type: ignore[index]
                    self.assertEqual(structured["seed"], case["seed"], case["name"])  # type: ignore[index]
                    output_path = Path(structured["output_path"])  # type: ignore[index]
                    self.assertTrue(output_path.is_file(), case["name"])
                    with Image.open(output_path) as image:
                        self.assertEqual(image.format, "PNG", case["name"])
                        self.assertEqual(image.size, case["size"], case["name"])
                        image.verify()
                    with output_path.open("rb") as output_file:
                        digest = hashlib.file_digest(output_file, "sha256").hexdigest()
                    print(
                        "MATRIX_IMAGE "
                        f"case={case['name']} "
                        f"path={output_path} "
                        f"wall_time_seconds={structured['wall_time_seconds']} "  # type: ignore[index]
                        f"sha256={digest}"
                    )


if __name__ == "__main__":
    unittest.main()
