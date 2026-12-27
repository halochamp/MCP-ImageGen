# MCP-ImageGen — Agent Procedure

This document is the **complete repository-agent operating procedure** for working directly inside the public `MCP-ImageGen` project.

It is intentionally self-contained. Do not assume the agent can read another private repository, a parent workspace, or external project rules.

Document roles:

- [`CLAUDE.md`](CLAUDE.md) — hard project constraints that must always hold.
- [`AGENT.md`](AGENT.md) — short overview and decision map.
- **This file** — full execution procedure for an agent working in this repository.
- [`README.md`](README.md) — setup, MCP tool contract, memory recipe, tests.
- [`GUIDE_TH.md`](GUIDE_TH.md) — Thai operating guide with the measurements.

When instructions conflict, follow the most restrictive applicable rule.

## 1. Purpose and boundaries

MCP-ImageGen turns a prompt into a picture, or edits a picture by instruction, on the user's own Apple Silicon Mac. It does so with Qwen Image 2.1 (4-bit) through mflux's native Python API and a recipe that keeps the whole process tree between 5.5 and 8 GiB in every mode.

- No inner LLM, no browser, no remote image API, no implicit download.
- The server owns the model path, guidance, negative prompt, decode policy and output path. Callers choose only the prompt(s), `quality`, `aspect_ratio`, `count`, `reference_image` and `continue_from` (generation), `image_path` (edit), `steps` and `seed`.

## 2. Hard constraints

- Use only the pinned local weights. A missing or changed file fails closed with `model_not_ready`.
- Import `QwenImage21` / `QwenImage21Edit` directly; never call the upstream CLI.
- Keep the memory recipe: evaluate prompt embeddings before the text encoder is freed, 256 px VAE tiles, decode in its own process. Plain generation must stay under 7 GiB, any mode under 10 GiB (whole process tree, also with a cold page cache).
- The pictures of one call render one after another. Separate callers are not held back by a lock: do not start a second call while one runs.
- Never stop, restart or reconfigure other programs on the machine to make room; ask the user.
- Generated files stay under `work/generated/` (git-ignored). Never commit a picture, a prompt log or a path from a user's machine.

## 3. Using the tools

- `generate_image`: quick by default, about half a minute per picture. Several pictures go in ONE call (`count` or `prompts`, up to five). When the user likes a quick picture, `continue_from` finishes it in high quality. Prompt in English, subject first, one subject, 1 to 3 plain sentences; no tag lists such as "masterpiece, 8k". Quote text that must appear in the picture exactly.
- `edit_image`: one change per call, about half a minute in quick quality. Describe only the change and end with what must stay, for example `Change the shirt to red. Keep everything else unchanged.` The source file is never modified; the result is a new PNG of about 768 px that can be edited again.
- Call tools one at a time. Do not resend after a timeout: look in `work/generated/` first.
- The result's `next_action` asks the caller to deliver `output_path`. If your client has no `send_file` tool, report the path instead.

## 4. Failure and recovery

| Situation | Action |
|---|---|
| `model_not_ready` | A weight file is missing or its size differs. Re-run `tools/convert_weights.py`, or get the quick add-on (README, Setup step 4) when only quick mode fails; do not edit the pinned sizes to make it pass. |
| `status: "partial"` | A queue stopped at a failure. Deliver the finished pictures, say what failed, do not retry by yourself. |
| Prompt rejected (over 512 tokens) | Shorten it. |
| Worker error | The result carries a short error and no traceback. Rerun the stage with `MCP_IMAGEGEN_LIVE=1` tests only when the GPU is free. |
| Memory pressure | Close other heavy programs yourself only if the user asks; otherwise report it. |

## 5. Working on MCP-ImageGen itself

- Keep orchestration, validation and output handling in `image_runtime.py`; keep the MLX-specific recipe in `worker.py`.
- Keep the MCP surface small: exactly `generate_image` and `edit_image`.
- After every code change run the suite and compile check from the README:

  ```bash
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -v
  .venv/bin/python -m py_compile server.py image_runtime.py worker.py cli.py tools/convert_weights.py
  ```

- Unit tests mock the worker. After a change to the worker, runtime or weights path run the opt-in live smoke (`MCP_IMAGEGEN_LIVE=1`, one real image) while watching GPU use, and measure the process-tree footprint if memory handling changed.
- Do not weaken the memory recipe or the pinned sizes without new measurements recorded in `README.md` and `GUIDE_TH.md`.

## 6. Verification and closure

Before saying work is done:

1. the full test suite passes;
2. any live check you claim was actually run, with its observed result and the footprint if memory-relevant;
3. nothing private (local paths, pictures, prompts) is committed;
4. documentation matches the behavior, including this file and `README.md`.

If a live check could not be run (GPU busy, weights missing), say so explicitly instead of claiming full completion.

## 7. Quick decision table

| Situation | Action |
|---|---|
| New picture requested | `generate_image`, then check the file |
| Change to an existing picture | `edit_image`, one change per call |
| A quick picture is good and wanted properly | `generate_image` with only `continue_from` |
| Weights missing | Follow the README setup; never download from the runtime |
| Code changed | Full tests, compile check, one bounded live check |
| User did not ask to commit or push | Do not |
