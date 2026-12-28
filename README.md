# MCP-ImageGen

MCP-ImageGen is a small standalone MCP stdio server that generates and edits
pictures **locally on Apple Silicon**. It has no inner LLM, no browser and no
remote image API: the only model is Qwen Image 2.1 (4-bit, run with
[mflux](https://github.com/filipstrand/mflux)) in a low-RAM recipe whose whole
process tree stays between **5.5 and 8 GiB** in every mode, so it can run next to
a large local LLM.

- Four MCP tools: `generate_image` (text to picture), `edit_image` (change an
  existing picture by instruction), [`add_text`](#add_text) (words over any picture from
  nine ready templates) and [`design_image`](#design_image) (a layout the agent designs in
  HTML and CSS, with small mistakes repaired). Words in Thai and English, about a second.
- Three qualities: `quick` (the default, about half a minute), `standard` and `high`
  (a larger, finer picture). A quick picture you like can be
  [continued in high quality](#continue-a-quick-picture-in-high-quality).
- Up to five pictures per call, and new pictures of the same person from one
  [reference picture](#reference-mode-generate_image-with-reference_image).
- Live progress through MCP progress notifications.
- A small web UI (`ui_server.py`) and a [command line](#command-line) for using it
  without an agent.

For Thai operating guidance and the measurements, see [GUIDE_TH.md](GUIDE_TH.md).
If you are an agent working inside this repository, start with [AGENTS.md](AGENTS.md).

## Requirements

- Apple Silicon Mac (MLX), Python 3.11.
- About 32 GB of free disk for the weights: the 10.5 GB download plus the converted
  generation copy (9.6 GB) and the converted edit copy (10.6 GB). Skip the edit copy
  if you only need `generate_image`.
- Free RAM: 6 to 8 GiB while a job runs.

## Setup

1. Create the environment. mflux is installed last with `--no-deps` because it
   asks for newer `torch`/`pillow` than the versions this project was measured with;
   the set below is the one that was run:

   ```bash
   python3.11 -m venv .venv
   .venv/bin/python -m pip install mlx==0.32.0 torch==2.12.0 transformers==5.14.1 \
       pillow==12.2.0 tokenizers==0.22.2 numpy==2.4.6 safetensors==0.8.0 \
       fastapi==0.136.3 uvicorn==0.48.0 huggingface_hub==1.16.4 mcp==1.26.0 \
       toml==0.10.2 sentencepiece==0.2.1 requests==2.33.0 urllib3==2.7.0 \
       opencv-python==4.13.0.92 matplotlib==3.10.9 protobuf==6.33.6
   .venv/bin/python -m pip install --no-deps -r requirements.txt   # mflux, platformdirs, piexif
   ```

2. Download the source checkpoint (about 10.5 GB). `HF_HUB_DISABLE_XET=1` keeps
   the transfer from buffering in RAM on a slow link:

   ```bash
   HF_HUB_DISABLE_XET=1 .venv/bin/hf download mlx-community/Qwen-Image-2.1-MLX-4bit \
       --local-dir ~/Models/ImageStudio/Qwen-Image-2.1-MLX-4bit
   ```

3. Convert it to the layout mflux loads (once for generation, once for editing).
   The generation conversion only rewrites safetensors headers and takes seconds;
   the edit one loads about 9 GB through MLX, so run it with free memory:

   ```bash
   .venv/bin/python tools/convert_weights.py          # ...-mflux
   .venv/bin/python tools/convert_weights.py --edit   # ...-mflux-edit
   ```

4. Get the add-on file of quick mode, which is the default quality (67 MB):

   ```bash
   .venv/bin/hf download lightx2v/Qwen-Image-2.1-Lightning pytorch_lora_weights.safetensors \
       --local-dir ~/Models/ImageStudio/Qwen-Image-2.1-Lightning
   ```

   Without it quick mode answers `model_not_ready`; `standard` and `high` work.
   **Updating from an earlier version? This is the only new model file you need.**

   `~/Models/ImageStudio/` is the default location (a historical folder name).
   Override it with `MCP_IMAGEGEN_MODEL_DIR`, `MCP_IMAGEGEN_EDIT_MODEL_DIR` and
   `MCP_IMAGEGEN_QUICK_LORA` (the file itself), and pass `--src` / `--dst-root` to the converter. Keep the downloaded folder: it is
   the conversion source.

   The runtime never downloads anything. It pins the byte size of every weight
   file in `image_runtime.py` and answers `model_not_ready` when a file is missing
   or changed. The Qwen Image weights and the add-on have their own license: read the
   model cards before using the pictures.

5. For `add_text` and `design_image`: Playwright with its own Chromium; for `add_text` also Apple Vision, which finds the people in
   the picture so that the words do not hide them:

   ```bash
   .venv/bin/python -m pip install playwright==1.60.0 pyobjc-core==12.1 pyobjc-framework-Cocoa==12.1 \
       pyobjc-framework-CoreML==12.1 pyobjc-framework-Quartz==12.1 pyobjc-framework-Vision==12.1
   .venv/bin/python -m playwright install chromium
   ```

   **Updating from an earlier version? Run this step too.** The other tools work without it.

6. Register the server in your MCP client, for example:

   ```json
   {
     "mcpServers": {
       "mcp-imagegen": {
         "command": "/absolute/path/to/MCP-ImageGen/.venv/bin/python",
         "args": ["/absolute/path/to/MCP-ImageGen/server.py"]
       }
     }
   }
   ```

   A quick picture takes about half a minute, a high one 5 to 7 minutes, and a call
   can queue five of them. Raise the client's per-tool timeout well above its default
   (3600 seconds covers every case).

Start the stdio server by hand with `.venv/bin/python server.py`. Start the web UI
with `./run_ui.sh` (port 7860) or by double-clicking `ImageGen_UI.command`.

## MCP surface

The server exposes four tools: `generate_image`, [`edit_image`](#edit_image),
[`add_text`](#add_text) (words over any picture, from a ready template) and [`design_image`](#design_image) (a whole
layout that the agent designs itself in HTML and CSS). `generate_image` renders ONE image per call by
default, or a queue of up to five (`count` variations of one prompt, or `prompts`:
one picture per prompt):

```json
{
  "prompt": "A quiet mountain lake at sunrise",
  "aspect_ratio": "16:9",
  "seed": 42
}
```

| field | values | default |
|---|---|---|
| `aspect_ratio` | `1:1` 1024×1024, `4:3` 1152×864, `16:9` 1280×720, `9:16` 720×1280 | `1:1` |
| `quality` | `quick` (about 30 s), `standard` (about 2.5 min), `high` (about 5.5 min, a larger picture); see [Quality modes](#quality-modes) | `quick` |
| `steps` | 25–40 (fewer steps under-converge at CFG); quick mode has its own fixed 4 and does not look at this field | 25 |
| `seed` | 0–2147483647, random when omitted | random |
| `continue_from` | path of an earlier picture, or a list of 1–5: [finish them in high quality](#continue-a-quick-picture-in-high-quality) | – |
| `count` | 1–5 variations of `prompt`, queued one after another; image *i* uses `seed + i` (wrapping), so they differ and the batch is reproducible | 1 |
| `prompts` | 1–5 different prompt strings (use instead of `prompt`; cannot be combined with `count`): one picture per prompt, all with the same `aspect_ratio` and `steps`. A given `seed` becomes `seed + i`; without one each picture gets its own random seed | – |

The server owns the model path, guidance (3.0), negative prompt, decode policy
and output path. Generated PNGs are written to `work/generated/` and the result
returns the absolute path plus a `next_action` telling the caller to deliver it
with a `send_file` tool: a client without one can ignore it and use `output_path`.

Every prompt is validated (blank, length, token limit) before the first image starts, and
an error names the entry (`prompts[2]: …`). With `count` > 1 or several `prompts` the result lists every finished image in `images[]`, each with the `prompt` it was made from (`output_paths` has
the bare paths, `output_path` is the first image) and one `next_action` that sends them
all with a single `send_file` call. Images inside one batch render sequentially, while separate
callers (MCP, web UI, CLI) are not held back by a lock and may overlap: each job needs its own 6 to 8 GiB, so start them one
at a time on a small Mac. If one fails the batch
stops and the finished images are returned with `status: "partial"` and
`stopped_because`; if the first one fails the call returns the plain error. Progress
messages are prefixed `ภาพที่ i/N` and the percentage covers the whole batch. When an image is
finished (every image, whether from a queue or a single call) the server also sends a progress message whose second line is
`file-ready: <absolute path>`; a host that understands it can hand that picture to the user
immediately instead of waiting for the whole queue. The final result still carries every image, so a host that ignores the line
loses nothing.

After every drawing step (new pictures, edits and reference pictures) the progress message has a second line
`preview-ready: <absolute path of a small JPEG>`: the picture as it looks so far, half its final width and height. Its file name
is the finished picture's name, the file is replaced after every step and removed when the picture ends. The web page shows it in
the large view, the CLI prints its path once per picture. It costs no measurable time and loads no extra model: `step_preview.py`
turns the latents into colours with a small matrix (`latent_preview.npy`, made by `fit_preview.py`), so the first steps are blurred
and the colours are only close; the finished picture is not touched.

A call with
`count` = N takes N times the time of one picture, so the caller's MCP timeout must allow for it.

A call takes about half a minute per image (quick, the default). While it runs the server sends
MCP progress notifications with a status text (model load, prompt encode,
`กำลังสร้างภาพ n/4`, decode, save) and a heartbeat with elapsed seconds when the
worker is silent, so the caller can show what is happening. The runtime rejects
prompts over 512 tokens, removes outputs after three days and caps the output directory at 1 GiB.

## Quality modes

`quality` is a field of both tools (`-Q/--quality` in the CLI, three buttons in the web page). It holds for every picture of
the call, for edits and for a reference picture. Without it a call is `quick`. `steps` counts only in the other two modes.

| | `quick` (default) | `standard` | `high` |
|---|---|---|---|
| new picture | same sizes as standard | 1024×1024 and its shapes | 1:1 1328×1328, 4:3 1472×1104, 16:9 1664×928, 9:16 928×1664 |
| edit | ~768 px | ~768 px | ~1024 px |
| reference picture | ~768 px | ~512 px, K/V cache on | ~1024 px |
| steps, CFG | 4 fixed steps, no CFG | 25 (–40), CFG 3 | 25 (–40), CFG 3 |
| step cache | off | 0.25 (new pictures) | off: every step is computed |
| time, new picture 1:1 | 30 s | 146–149 s | 319–321 s |
| memory, whole process tree | 5.52 GiB | 5.97 GiB | 6.57 GiB |

Edits and reference pictures, measured the same way: quick 32–34 s at 5.95 GiB; standard edit 218 s at 6.82 GiB, standard
reference 59 s at 7.42 GiB; high (1024 px) 423–429 s at no more than 7.60 GiB. All numbers: seed 11, a 48 GB Apple Silicon Mac
with a ~35 GB local LLM loaded at the same time, `footprint` of every process of the job.

### Continue a quick picture in high quality

When a quick picture is good, `continue_from` finishes **that** picture: the same people, pose and scene, at the high size with finer
detail. It takes one path, or a list of one to five:

```json
{ "continue_from": ["/absolute/path/to/picture1.png", "/absolute/path/to/picture4.png"] }
```

- **Several pictures** render one after another, each in processes of its own, so the memory does not grow with their number.
  Measured with five 1:1 pictures in one call (beside a loaded ~35 GB LLM): 507 s, about 101 s each, peak 6.54–6.61 GiB per
  picture. The five quick pictures before them: 146 s, 5.55 GiB. All paths are checked before the first picture starts; a failure
  part-way returns the finished ones (`status: "partial"`), and each entry of `images[]` names its `continued_from`.
- Nothing else is needed for a picture made here: its prompt and seed are kept in `work/records/` (never inside the PNG, because
  pictures get published) and its shape decides the size. For ONE picture `prompt` and `seed` replace the kept ones; with several
  they are refused. `count`, `prompts` and `reference_image` are always refused; `quality` is not looked at.
- For any other picture, also one from `edit_image`, send it alone with a `prompt` that describes the whole picture.
- CLI: `./imagegen continue PICTURE [PICTURE ...]` (`-p` for the prompt). Web page: "💎 ทำภาพนี้ต่อเป็นคุณภาพสูง" under a picture that is not
  in high quality yet, and one button for the whole set under the pictures of a queue.
- How: the picture is enlarged, encoded, noised as far as 76 % of the steps, and the full model (CFG, no LoRA) draws the rest. Earlier
  starts (40, 56 and 68 %) took longer and drifted: other cloth patterns, a stain on a chin.

### Notes on the modes

- **A quick edit may slide the picture sideways** by 7–9 % of its width, always to the left (two pictures, 2026-12-28). It comes from the
  add-on. When everything must stay where it is, use `standard`.
- **What to expect** (four subjects looked at side by side, one seed each): quick pictures are sharp with strong contrast, and hands and
  the main sign text were right; small writing on objects comes out as nonsense and skin looks a little rough. High keeps the calm look of
  standard and has finer hair, eyes and cloth. The same seed gives another picture in another mode; to keep the picture use `continue_from`.
- **Quick mode** is the distilled LoRA [lightx2v/Qwen-Image-2.1-Lightning](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning)
  (67 MB) on the same 4-bit weights. `worker.py` gives it the schedule it was trained on (nodes 1, 0.75, 0.5, 0.25 with the model's
  resolution shift, no terminal stretch) and never bakes it into the weights. The negative prompt has no effect without CFG.
- **The add-on file** is never downloaded by the server ([Setup](#setup), step 4). Its size is pinned (67,144,280 bytes; sha256
  `53c69320d4163da51032f90275074028cb098556039c72b45f8dce9f0f9e34a3`). The card names no licence of its own; its base model has the
  Qwen Research licence.
- **High mode** was chosen by measuring: more pixels helped, more steps (40) did not, and a higher CFG broke faces.

### `edit_image`

Changes an existing picture by an English instruction (colour, clothing, remove an
object or person, fix an anatomy flaw) and returns a new PNG; the source is never modified.

```json
{
  "prompt": "Change the shirt to red. Keep everything else unchanged.",
  "image_path": "/absolute/path/to/picture.png",
  "seed": 42
}
```

`image_path` is a PNG/JPEG/WebP (<= 25 MB, <= 50 MP, aspect ratio within 4:1): a file
you have, or the `output_path` of an earlier `generate_image`/`edit_image` result
(edits can be chained). The server applies the EXIF rotation, flattens transparency on
white, drops metadata and resizes to the edit resolution (768 px area, aspect ratio kept)
before the worker sees it. Output is about 768 px in half a minute (quick), about four minutes in
standard; `high` gives about 1024 px in seven minutes. Describe only the change and end with what must stay. Editing uses the separately converted edit checkpoint
(`~/Models/ImageStudio/Qwen-Image-2.1-MLX-4bit-mflux-edit`, sizes pinned; override with
`MCP_IMAGEGEN_EDIT_MODEL_DIR`) and the generation checkpoint's byte-identical VAE for decoding.

Edit memory (process-tree footprint, CFG on): 6.8 GiB at 768 px; stock mflux 14.7 GiB. Three changes versus stock: the source
picture goes through the VAE in a process of its own (a full pass beside the other parts is +3.5 GiB), the K/V cache of the reference
tokens is off (+4.4 GiB at 768 px, +8 GiB at 1024 px) and the CFG negative embeddings are evaluated before the encoder is freed.
An earlier version encoded the source in 256 px tiles instead. That saved memory too, but the encoder looks at the whole picture:
the tiled latents were 71 % off the real ones (512 px tiles 42 %; picture in and out of the VAE 36.7 dB against 44.3 dB).

### `add_text`

Writes words over a picture: one just made here, a picture the user sent, or any PNG/JPEG/WebP on disk. No model and no
network: a ready HTML template is laid out by Playwright's own Chromium (about a second) and saved as a new PNG. The caller
picks a template and fills in the words; the original is never changed. The image model misspells Thai, so Thai words on a
picture always come from here (the MCP tools send a prompt with Thai letters back with that advice).

```json
{
  "image_path": "/absolute/path/to/picture.png",
  "template": "poster",
  "title": "เทศกาลโคมไฟริมน้ำ",
  "detail": "เสาร์ที่ 16 มกราคม 2570\nท่าน้ำบ้านเหนือ"
}
```

| template | for | fields besides `title` | `position` (first = own) |
|---|---|---|---|
| `cover` | cover of an article, book, podcast, post | `subtitle`, `label` | bottom, top |
| `thumbnail` | video thumbnail, very large words | `subtitle` | left, right, bottom |
| `poster` | event, announcement | `subtitle`, `label`, `detail` | top |
| `quote` | quotation | `detail` (who) | center |
| `promo` | offer: price badge and contact bar | `subtitle`, `label` (the badge), `detail` | left, right |
| `list` | title and 2-6 points in a panel | `points`, `detail` | left, right |
| `caption` | text band below the picture, which stays whole | `subtitle`, `label`, `detail` | bottom |
| `greeting` | card with a thin frame | `subtitle`, `detail` | bottom, top, center |
| `meme` | outlined words at both edges | `subtitle` | top |

- **Look first.** The one who chooses the template and the place should see the picture; the tool texts tell the agent so.
- **Place.** Without `position` the server takes the side where the words hide the least of the faces, people, animals and main
  objects that Apple Vision finds, and makes the column narrower when that helps. If a person is still covered, the result says so in `note`.
- **Words.** `\n` starts a new line and `*words*` take the accent colour (`color`: a name or `#RRGGBB`). Letters shrink until the
  text fits. Text over the length of a field (title 40 letters, subtitle 70, a point 45 or 30 in Thai, …) or too small to read is sent back with
  what there is room for, so that the agent says it in fewer words; `caption` has room for the most, about 160. A field the template does not show is refused, never dropped in silence.
- **Left open.** When the user names no words, template or colour, the agent chooses them from the request and the picture.
- **Size.** The picture's own; one with a short side under 1080 px is enlarged to that, so that the letters are sharp.
- **Your own template:** put `name.html` into [`text_templates/`](text_templates/) (an `about` block, then the layout; copy one that is
  there). Fonts: the ten families of [`design_image`](#design_image), under the SIL Open Font License (texts beside the font files).

```bash
./imagegen text picture.png cover "แสงสุดท้ายที่ปลายแหลม" --subtitle "เรื่องเล่าจากคนเฝ้าประภาคาร" -o cover.png
./imagegen text --help        # every template with its fields
```

**Web UI** (`ImageGen_UI.command`): "✍️ เขียนข้อความบนภาพ" below a picture (or the button of the gallery for a picture from the Mac)
opens a panel where the user chooses template, words, place and colour; a preview follows the typing in about a second, and only
"บันทึก" stores a picture. The lengths are advice there, not a limit. The words are kept beside the picture (`work/records/`), so
"แก้ข้อความ" opens them again over the picture below, also for pictures an agent made. Endpoints: `GET /api/text/templates`,
`POST /api/text` (`preview: true` stores nothing).

### `design_image`

Free form: the agent writes the HTML and CSS of the whole picture and Chromium draws it in about a second. For what no template
covers: an infographic, a comparison, a table, a menu, an invitation, a card with several pictures, a chart in SVG.

```json
{
  "html": "<style>:root{--main:#d4a574}.page{height:100%;padding:80px;background:#1b1208;color:#fff}h1{font:700 110px 'IBM Plex Sans Thai';color:var(--main)}</style><div class='page'><h1>กาแฟสองสไตล์</h1><img src='image1'></div>",
  "width": 1080,
  "height": 1350,
  "images": ["/absolute/path/to/picture.png"]
}
```

- **Pictures:** up to four absolute paths in `images`, used in the html as `image1` … `image4`. No network, no scripts.
- **Canvas:** `width` x `height`, 200 to 3000 px. Without them the size that the outermost element gives itself, else 1080 x 1080.
- **Fonts** (all Thai and Latin, SIL Open Font License): Kanit, Prompt, Sarabun, IBM Plex Sans Thai, Mitr, Chakra Petch, Trirong, Chonburi,
  Charm and Itim. The tool text tells the agent which ones suit which mood and how to pair them. Another font is replaced by the nearest of these.
- **Changes:** `change_of` (the `output_path` of a design) with `changes` = find and replace pairs of its html, for example
  `{"#d4a574": "#2e8b57", "Old title": "New title"}`; the whole html is not sent again.

A language model writes a long html without seeing it, so the server puts small faults right and names them in `put_right`:

| fault | what the server does |
|---|---|
| missing `;`, `}`, closing quote or `</style>`, a number without `px`, a class name one letter off, code fences, double escapes | repaired when there is one sensible correction (`html_repair.py`) |
| a font that is not here, a link to a web font | the bundled family of that name or the nearest one |
| letters under 2.2 % of the short side, pale letters, spaced Thai letters, a Thai word cut before its vowel | larger, stronger, closed up, kept together |
| a layout up to 15 % too large (30 % on a second try) | everything smaller, in proportion |
| a full page with a large empty part | everything up to 50 % larger |
| text still cut off or on top of other text | refused with its place and a `draft-…` name, so that the correction sends only the pieces that change |

An element that is meant to be cut or overlaid carries `data-ok`.

```bash
./imagegen design page.html -W 1080 -H 1350 -i picture.png -o page.png
```

### Reference mode: `generate_image` with `reference_image`

Makes a NEW picture that keeps the person (or subject) of ONE reference picture: "the same woman at a
cafe", "this character as a knight". It is the optional `reference_image` field of `generate_image`:

```json
{
  "prompt": "The same woman as in the reference image, now standing on a beach at sunset in a white sundress. Keep her face, hair, skin tone and age identical. Photorealistic photograph.",
  "reference_image": "/absolute/path/to/picture.png",
  "aspect_ratio": "9:16",
  "seed": 12
}
```

- **One picture only.** `reference_image` is a single path string; a list (or several lines) is refused with
  `validation_error` before anything starts, because each extra reference picture adds tokens and memory.
  The file rules are `edit_image`'s (PNG/JPEG/WebP, <= 25 MB, <= 50 MP, aspect within 4:1).
- **One image per call.** `count` and `prompts` are refused with a reference (call again for another picture); the result is announced with `file-ready:` like any other image.
- **Shape.** `aspect_ratio` sets the output at ~768 px of area (quick, the default), ~1024 px (high) or, in standard, ~512 px: 1:1 512x512, 4:3 576x448,
  16:9 672x384, 9:16 384x672 (768 px: set `MCP_IMAGEGEN_REFERENCE_RESOLUTION=768`, cache then off); the reference may have any shape (a portrait reference gave a landscape picture).
- **Engine.** The same low-RAM edit stage as `edit_image` (source encoded in its own process, K/V cache ON in standard at its 512 px) with the output
  size given explicitly; the result carries `mode: "reference"`, `model: "... reference"`, the size and the seed.
- **Likeness.** Hair, skin tone and general face stayed recognisably the same person in the test (a fictional adult);
  fine facial detail is not identical, because there is no face-recognition model. If the face drifts, call again with
  another seed. In quick quality parts of the old background can stay (one test: the street of the reference behind the new
  library): describe the whole new background.
- **K/V cache of the reference (standard only).** Measured with 4:3, seed 11, 25 steps, whole process tree:

  | K/V cache | area | time | peak | size |
  |---|---|---|---|---|
  | off | 512 | 96.2 s | 6.40 GiB | 576x448 |
  | **on (shipped)** | 512 | 53.5 s | 7.92 GiB | 576x448 |
  | on | 640 | 82.1 s | 9.11 GiB | 736x544 |
  | off | 768 | 221.7 s | 6.87 GiB | 896x672 |
  | on | 768 | 122.8 s | 10.81 GiB | 896x672 |

  The project's ceiling is 10 GiB, so a 768 px run in standard needs `MCP_IMAGEGEN_REFERENCE_RESOLUTION=768` together with
  `MCP_IMAGEGEN_REFERENCE_KV_CACHE=0`.
- **Step cache of plain pictures (standard only).** `MCP_IMAGEGEN_STEP_CACHE_RATIO` (0.25; 0 = off) skips that share of the
  denoise steps: 178.2 s without it, 136.9 s with 0.25 (PSNR 33.7 dB against the uncached picture), 114.1 s with 0.4 (28.7 dB).
  The memory does not change. `quality: "standard"` with 0 is how the first version of this project made its
  pictures: a gallery picture of that time came out the same (39.5 dB against its published JPEG).
- **Web UI** (`ImageGen_UI.command`): the "ภาพอ้างอิง" box takes ONE picture (file picker, never multiple) or the
  "ใช้เป็นภาพอ้างอิง" button on a gallery picture; with a reference the count and the multi-prompt switch are turned
  off. `POST /api/reference` stores the upload under `work/references/` (newest 10 kept, 25 MB cap while streaming)
  and generation only ever receives files the server itself stored.

## Command line

You can invoke the same runtime directly from the terminal via `./imagegen` (wrapper around `.venv/bin/python cli.py`):

```bash
# Check model readiness and defaults
./imagegen status

# Generate one image (prints output path to stdout; progress goes to stderr)
./imagegen generate "A quiet mountain lake at sunrise. Photorealistic photograph." -a 16:9 --seed 42

# In high quality from the start (without -Q it is quick)
./imagegen generate "A quiet mountain lake at sunrise. Photorealistic photograph." -Q high -o ./lake.png

# The quick picture is good: finish that very picture in high quality
./imagegen continue ./work/generated/<name>.png -o ./lake.png
# ... or up to five of them, one after another
./imagegen continue ./work/generated/<name1>.png ./work/generated/<name2>.png -o ./good/

# Generate variations or multiple prompts, optionally copying outputs and printing JSON
./imagegen generate "A quiet mountain lake at sunrise." -n 3 -o /tmp/lake_batch --json
./imagegen gen --prompts "A red cat on a wooden chair." --prompts "A blue bird on a branch."

# Reference mode (ONE reference image)
./imagegen generate "The same woman standing on a beach at sunset." -r ./portrait.png -a 9:16

# Draw your own layout from an HTML file
./imagegen design ./page.html -W 1080 -H 1350 -i ./photo.png -o ./page.png

# Write words over a picture (templates and fields: ./imagegen text --help)
./imagegen text ./photo.png cover "The last light" --subtitle "A story from the cape" -o ./cover.png

# Edit an existing image
./imagegen edit ./photo.png "Change the shirt to red. Keep everything else unchanged." -o ./edited.png
```

## How the low-RAM recipe works

The worker calls mflux's native `QwenImage21` API (never the CLI) with offline
flags set. Measured at 1024×1024, the footprint is 5.8 GiB versus 23.5 GiB for
stock mflux, with the same images:

1. evaluate the prompt embeddings before mflux frees the text encoder (lazy
   embeddings otherwise keep the 4 GiB encoder alive next to the 4 GiB transformer),
2. decode the VAE in 256 px tiles,
3. run the decode in its OWN process: `worker.py` is a light orchestrator that runs
   `--denoise` (encode + denoise, saves the latents) and then `--decode` (VAE only).
   Freeing the transformer inside the process that used it is not reliable under
   memory pressure (MLX kept about 2.4 GiB alive after every Python reference was
   gone, a decode peak of 7.3 GiB); a process exit returns it for certain.
   Per-process footprint: denoise 5.75 GiB (the peak), decode about 4.4 GiB, stable
   over 6 cold/warm-cache runs.

Measured on a 48 GB Apple Silicon Mac (2026-11-05, 4:3, 25 steps): worker wall time
159 s, max RSS 4.96 GB; stock mflux at 1024×1024 and the same seed took 171–172 s
versus 181–187 s for the low-RAM recipe (+4 to 9 %).

## Tests

The normal suite uses mocked workers and skips the live model test:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m py_compile server.py image_runtime.py text_overlay.py free_design.py html_repair.py drawing_page.py worker.py step_preview.py
```

Opt into the real MCP stdio smoke (one real image, also checks that
the progress notifications arrive) only when the GPU is free:

```bash
MCP_IMAGEGEN_LIVE=1 PYTHONDONTWRITEBYTECODE=1 \
.venv/bin/python -m unittest tests.test_live_smoke -v
```

`tests.test_live_matrix` (`MCP_IMAGEGEN_LIVE_MATRIX=1`) renders one image per aspect
ratio sequentially (about 12 minutes).

## Privacy

Everything runs on your machine. Generated pictures stay under `work/` (git-ignored)
and are never committed; `.gitignore` also blocks common picture file types as a
safety net.

## License

MIT — see [LICENSE](LICENSE). The fonts in `text_templates/fonts/` are under the SIL Open Font License (their texts are beside them). The Qwen Image weights are not part of this repository and have their own license (see the model card).
