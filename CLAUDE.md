# MCP-ImageGen project rules

- MCP-ImageGen is an independent local text-to-image MCP server.
- Three public MCP tools: `add_text` (words over a picture from a template in `text_templates/`, drawn by Playwright in `text_overlay.py`: no model, no network, the original is never changed, text too long for the template is sent back to be shortened), `generate_image` (one image per call by default; `count` 1-5 or `prompts` 1-5 queue several, rendered one after another; `aspect_ratio` 1:1 default, 4:3, 16:9, 9:16) and `edit_image` (instruction edit of an existing picture at ~768 px).
- **Quality modes**: `quality` on both tools: `quick` (THE DEFAULT; distilled LoRA, 4 fixed steps on its trained schedule, no CFG, no step cache, never baked into the 4-bit weights), `standard` (25 steps, step cache 0.25), `high` (~1.7 MP, no step cache; edits and references 1024 px without the K/V cache). Numbers: [README](README.md#quality-modes). Measure the whole process tree before changing a size.
- `continue_from` on `generate_image` finishes 1-5 earlier pictures in high quality, one after another: img2img from 76 % of the steps with the full model; prompts and seeds come from `work/records/`, never from inside the PNG.
- **Reference mode** is the optional `reference_image` of `generate_image`, not a third tool: ONE path, one new picture, no `count`/`prompts`.
- A source picture is always encoded in one piece by the worker's own `--encode` stage, never in tiles (71 % latent error: milky eyes).
- Use only the pinned local Qwen Image 2.1 mflux weights (`~/Models/ImageStudio/Qwen-Image-2.1-MLX-4bit-mflux` and `…-mflux-edit`, overridable with `MCP_IMAGEGEN_MODEL_DIR` / `MCP_IMAGEGEN_EDIT_MODEL_DIR`) and the quick add-on (`…/Qwen-Image-2.1-Lightning`, `MCP_IMAGEGEN_QUICK_LORA`); sizes pinned in `image_runtime.py`; never download implicitly.
- There is no inner LLM and no remote image API.
- Never stop, restart or reconfigure another program on the machine (a local LLM server, for example) to make room for a measurement; ask the user.
- Import mflux's native Python API (`QwenImage21`) directly; never use the upstream CLI. Keep the low-RAM recipe in `worker.py` (eval the prompt embeddings before the encoder is freed, 256 px VAE tiles, VAE decode in its own process because in-process freeing is unreliable under memory pressure): footprint ~5.8 GiB, it must stay under 7 GiB so it can run beside a ~35 GB local LLM; measure the whole process tree and also with a cold page cache. Editing (`--edit` stage: K/V cache off, 768 px) is 6.8 GiB; the hard ceiling for any mode is 10 GiB.
- There is no host-wide lock: separate callers may overlap; the pictures of one call render one after another, each in processes of its own. The first failure stops the queue and the finished pictures come back as `status: "partial"`. Every finished picture is announced with a `file-ready: <absolute path>` progress line.
- `cli.py` (wrapper `./imagegen`) has `generate`/`gen`, `continue`, `edit`, `text`, `status`. Progress goes to stderr, paths or JSON to stdout.
- The worker reports stage/step progress as JSON lines; the runtime forwards it as MCP progress notifications so the caller can show what the tool is doing. After every step a `preview-ready: <jpg>` line names the picture so far (`step_preview.py`, numpy only, no VAE; HaloImageStudio has the same file). A preview that fails must never stop the picture.
- Generated files stay under `work/generated/`. Never commit a picture; keep `.gitignore` as it is.
- Run unit, stdio-handshake, and opt-in live smoke tests after meaningful runtime changes.
- Monitor GPU during live MLX tests.
- Do not commit or push unless the user explicitly requests it.
