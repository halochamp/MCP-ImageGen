# MCP-ImageGen — Agent Overview

This file is the **quick operating map for an agent opened directly inside this public repository**.

This project is self-contained. Do **not** assume access to a private parent repository or external agent procedure.

Read order:

1. [`CLAUDE.md`](CLAUDE.md) — hard project constraints.
2. **This file** — quick workflow and decision points.
3. [`AGENT_PROCEDURE.md`](AGENT_PROCEDURE.md) — full repository-agent procedure.
4. [`README.md`](README.md) — setup, exact tool contract, measurements.

## Core model

MCP-ImageGen is a local MCP stdio server for Apple Silicon that runs Qwen Image 2.1 (4-bit, mflux) in a low-RAM recipe.

- Two tools: `generate_image` (new picture, one per call) and `edit_image` (change an existing picture by an English instruction).
- Each call takes about 3 to 4 minutes and reports progress; only one job runs per machine at a time.
- Results carry `output_path` (an absolute PNG under `work/generated/`) and a `next_action` asking the caller to deliver the file.
- Everything is local: no inner LLM, no remote API, no implicit download. Weights are converted once with `tools/convert_weights.py`.

## Quick workflow when you only use the tools

```text
generate_image(prompt="<English, 1-3 sentences>", aspect_ratio="1:1|4:3|16:9|9:16")
edit_image(prompt="<only the change>. Keep everything else unchanged.", image_path="<absolute path>")
```

- Call one tool at a time and wait for the result; never start a second call to "retry" while one runs.
- Write prompts in English: subject, setting, camera, light, style. Stay under about 300 tokens (hard limit 512).
- Open the saved picture and check it against the request before reporting success.

## When modifying MCP-ImageGen itself

- Keep the low-RAM recipe in `worker.py` and the pinned file sizes in `image_runtime.py`.
- Run the full suite after every change and one deliberate live check if the worker, runtime or weights path changed.
- Never commit pictures; never add a download step to the runtime.

Full rule: [`AGENT_PROCEDURE.md`](AGENT_PROCEDURE.md).
