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

- Four tools: `generate_image` (new pictures, one to five per call), `edit_image` (change an existing picture by an English instruction), `add_text` (words over any picture from a ready template) and `design_image` (a whole layout in your own HTML and CSS; the server repairs small mistakes). Look at a picture before you write on it or lay it out.
- Quality is `quick` unless you say otherwise (about half a minute); `standard` 2 to 4 minutes, `high` 5 to 7. Every call reports progress.
- `continue_from` finishes a quick picture the user likes in high quality; `reference_image` makes a new picture of the same person.
- Results carry `output_path` (an absolute PNG under `work/generated/`) and a `next_action` asking the caller to deliver the file.
- Everything is local: no inner LLM, no remote API, no implicit download. Weights are converted once with `tools/convert_weights.py`; quick mode needs one 67 MB add-on file (README, Setup).

## Quick workflow when you only use the tools

```text
generate_image(prompt="<English, 1-3 sentences>", aspect_ratio="1:1|4:3|16:9|9:16")
generate_image(continue_from=["<path of a picture the user liked>"])
add_text(image_path="<absolute path>", template="cover", title="<short words>")
design_image(html="<style>…</style><div class='page'>…</div>", width=1080, height=1350, images=["<absolute path>"])
design_image(change_of="<output_path of a design>", changes={"#d4a574": "#2e8b57"})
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
