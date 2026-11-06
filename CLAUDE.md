# MCP-ImageGen project rules

- MCP-ImageGen is an independent local text-to-image MCP server.
- Exactly two public MCP tools: `generate_image` (one image per call; `aspect_ratio` 1:1 default, 4:3, 16:9, 9:16) and `edit_image` (instruction edit of an existing picture at ~768 px).
- Use only the pinned local Qwen Image 2.1 mflux weights (`~/Models/ImageStudio/Qwen-Image-2.1-MLX-4bit-mflux` and `…-mflux-edit`, overridable with `MCP_IMAGEGEN_MODEL_DIR` / `MCP_IMAGEGEN_EDIT_MODEL_DIR`, sizes pinned in `image_runtime.py`); never download implicitly.
- There is no inner LLM and no remote image API.
- Never stop, restart or reconfigure another program on the machine (a local LLM server, for example) to make room for a measurement; ask the user.
- Import mflux's native Python API (`QwenImage21`) directly; never use the upstream CLI. Keep the low-RAM recipe in `worker.py` (eval the prompt embeddings before the encoder is freed, 256 px VAE tiles, VAE decode in its own process because in-process freeing is unreliable under memory pressure): footprint ~5.8 GiB, it must stay under 7 GiB so it can run beside a ~35 GB local LLM; measure the whole process tree and also with a cold page cache. Editing (`--edit` stage: tiled reference VAE encode, K/V cache off, 768 px) is 6.7 GiB; the hard ceiling for any mode is 10 GiB.
- Run at most one image generation at a time (host lock).
- The worker reports stage/step progress as JSON lines; the runtime forwards it as MCP progress notifications so the caller can show what the tool is doing.
- Generated files stay under `work/generated/`. Never commit a picture; keep `.gitignore` as it is.
- Run unit, stdio-handshake, and opt-in live smoke tests after meaningful runtime changes.
- Monitor GPU during live MLX tests.
- Do not commit or push unless the user explicitly requests it.
