# คู่มือใช้งาน MCP-ImageGen (Qwen Image 2.1 แบบ low-RAM)

MCP-ImageGen สร้างและแก้ภาพ **ในเครื่อง Apple Silicon ล้วน** ด้วย Qwen Image 2.1 (4-bit, mflux) ไม่มี LLM ภายใน ไม่มีเบราว์เซอร์
และไม่เรียก API ภาพจากภายนอก ใช้ RAM จริง **5.5–8 GiB** ทุกโหมด จึงรันคู่กับโมเดล LLM ใหญ่ในเครื่อง
(~35 GB) ได้ ประวัติของ backend เดิม (SanaSprint) อยู่ใน git history ก่อน 2026-11-05 ของโปรเจกต์ต้นทาง

ติดตั้งและเชื่อมต่อ: ดู [README.md](README.md) (ภาษาอังกฤษ) เอกสารนี้เป็นคู่มือใช้งานและตัวเลขที่วัดได้

## ขอบเขตที่รองรับ

- tool สองตัว: `generate_image` สร้างภาพ และ `edit_image` แก้ภาพที่มีอยู่ ใช้เวลาประมาณ **ครึ่งนาทีต่อภาพ** ในโหมดด่วนซึ่งเป็นค่าเริ่มต้น (ดู [โหมดคุณภาพ](#โหมดคุณภาพ-ด่วน--ปกติ--สูง))
- สร้างครั้งละ 1 ภาพ หรือต่อคิวได้ถึง 5 ภาพในคำสั่งเดียว: `count` 2–5 = หลายแบบจาก prompt เดียว (seed ถัดกัน) · `prompts: ["…", "…"]` = หนึ่งภาพต่อหนึ่ง prompt (ใช้แทน `prompt` และใช้ร่วมกับ `count` ไม่ได้)
  ทุก prompt ถูกตรวจก่อนเริ่ม ภาพที่เสร็จแต่ละภาพถูกประกาศในข้อความ progress เป็นบรรทัด `file-ready: <path>` และผลสุดท้ายมีทุกภาพใน `images[]`
- สร้างภาพใหม่ของคนเดิมจาก[ภาพอ้างอิง](#สร้างภาพใหม่จากภาพอ้างอิง-generate_image--reference_image)หนึ่งภาพ
- `aspect_ratio` เลือกได้ 4 แบบ ถ้าไม่เลือกจะเป็น `1:1`:

| aspect_ratio | ขนาด |
|---|---|
| `1:1` (ค่าเริ่มต้น) | 1024×1024 |
| `4:3` | 1152×864 |
| `16:9` | 1280×720 |
| `9:16` | 720×1280 |

- `quality` เลือกได้ `quick` (ค่าเริ่มต้น) / `standard` / `high`
- `steps` 25–40 ใช้เฉพาะโหมดปกติและสูง (ค่าเริ่มต้น 25 น้อยกว่านี้ภาพไม่คม ตามที่วัดไว้), `seed` เว้นว่าง = สุ่ม
  seed เดิม + prompt เดิม + aspect_ratio/steps เดิม ได้ภาพเดิม
- guidance (3.0) และ negative prompt ตายตัวฝั่ง server
- ภาพอยู่ใน `work/generated/` เก็บ 3 วัน และจำกัดรวม 1 GiB

## โหมดคุณภาพ (ด่วน / ปกติ / สูง)

ใช้ช่อง `quality` ได้ทั้งสร้างภาพ แก้ภาพ และภาพอ้างอิง ถ้าไม่ใส่จะเป็น**โหมดด่วน**

| โหมด | เหมาะกับ | ขนาด 1:1 | เวลา | RAM ทั้งชุด |
|---|---|---|---|---|
| ⚡ ด่วน `quick` | ร่างไอเดีย ลองหลายแบบ | 1024×1024 | 30 วินาที | 5.52 GiB |
| ปกติ `standard` | งานทั่วไป | 1024×1024 | ~2.5 นาที | 5.97 GiB |
| 💎 สูง `high` | งานจริง ภาพใหญ่ พิมพ์ | 1328×1328 | ~5.5 นาที | 6.57 GiB |

- โหมดสูงขนาดอื่น: 4:3 = 1472×1104, 16:9 = 1664×928, 9:16 = 928×1664
- แก้ภาพ/ภาพอ้างอิง: ด่วน ~33 วินาที (5.95 GiB) · ปกติ แก้ภาพ 3.6 นาที (6.82 GiB) อ้างอิง 1 นาที (7.42 GiB) · สูง ~7 นาที ภาพ ~1024 px (ไม่เกิน 7.60 GiB)
- **ทำภาพด่วนต่อเป็นคุณภาพสูง (`continue_from`):** ถ้าภาพด่วนออกมาดี สั่งทำต่อจาก**ภาพนั้นเลย** ได้คนเดิม ท่าเดิม ฉากเดิม แต่ใหญ่ขึ้นและละเอียดขึ้น ใช้ ~1.7 นาทีต่อภาพ
  - **ทำต่อได้ครั้งละ 1–5 ภาพ** ระบบทำทีละภาพและคืน RAM ก่อนเริ่มภาพถัดไป RAM จึงไม่เพิ่มตามจำนวนภาพ วัดจริง 5 ภาพ: 8 นาที 27 วินาที RAM สูงสุด **6.61 GiB**
  - หน้าเว็บ: ปุ่ม "💎 ทำภาพนี้ต่อเป็นคุณภาพสูง" ใต้ภาพ หรือปุ่มทำต่อทั้งชุดใต้แถวภาพที่เพิ่งสร้าง · CLI: `./imagegen continue ภาพ1.png ภาพ2.png` · agent: ส่ง `continue_from` ช่องเดียว (path เดียวหรือรายการ path)
  - ระบบจำ prompt กับ seed ของภาพที่สร้างเองไว้ใน `work/records/` (ไม่ฝังในไฟล์ภาพ) ถ้าเป็นภาพจากที่อื่นหรือภาพที่ผ่าน `edit_image` ให้ส่งทีละภาพ พร้อม `prompt` บรรยายภาพทั้งภาพ
- วิธีใช้ที่คุ้มที่สุด: สร้างแบบด่วนหลายแบบ เลือกภาพที่ชอบ แล้วสั่งทำภาพเหล่านั้นต่อเป็นคุณภาพสูง
- โหมดด่วน: ภาพคม สีเข้ม มือและป้ายตัวใหญ่ถูกต้อง แต่ตัวหนังสือเล็กๆ บนสิ่งของมักอ่านไม่ออก และผิวคนหยาบกว่าเล็กน้อย
- โหมดสูง: เส้นผม ดวงตา เนื้อผ้าละเอียดกว่าโหมดปกติ เลือกค่านี้จากการวัด (เพิ่มเป็น 40 steps ไม่ช่วย, CFG สูงขึ้นทำใบหน้าเพี้ยน)
- โหมดด่วนใช้ไฟล์เสริม 67 MB ที่ `~/Models/ImageStudio/Qwen-Image-2.1-Lightning/` (วิธีโหลดอยู่ใน [README](README.md#setup) ขั้นที่ 4) ถ้าไม่มีไฟล์นี้ โหมดอื่นยังใช้ได้ตามปกติ
- วัดบน Mac Apple Silicon 48 GB ขณะมี LLM ~35 GB เปิดอยู่ในเครื่องเดียวกัน seed 11

## ความคืบหน้าระหว่างรอ

ระหว่างสร้างภาพ server ส่ง MCP progress เป็นข้อความไทยให้ผู้เรียกเห็นว่ากำลังทำอะไร:
`กำลังโหลดโมเดล Qwen Image` → `กำลังแปลง prompt` → `กำลังสร้างภาพ n/4` (โหมดด่วน; โหมดอื่น n/25) → `กำลังถอดรหัสเป็นภาพ` → `กำลังบันทึกไฟล์`
และถ้า worker เงียบเกิน 10 วินาที (เช่น โหลดโมเดลตอน cache เย็น) จะส่งซ้ำพร้อม `ผ่านไป N วินาที`

หลังทุก step จะเห็น**ภาพตัวอย่างที่วาดได้ถึงตอนนั้น** ทั้งตอนสร้างภาพ แก้ภาพ และสร้างจากภาพอ้างอิง หน้าเว็บแสดงให้เอง ส่วน MCP client
รับได้จากบรรทัด `preview-ready:` ในข้อความความคืบหน้า ภาพตัวอย่างกว้างยาวครึ่งหนึ่งของภาพจริง step แรกๆ จะเบลอและสีเพี้ยนเล็กน้อย
เป็นเรื่องปกติ ไม่ทำให้สร้างช้าลง และหายไปเองเมื่อภาพจริงเสร็จ

ค่า timeout ต่อ tool ของ MCP client ส่วนใหญ่ default อยู่ราว 60 วินาที ซึ่งสั้นเกินไปสำหรับคิวหลายภาพหรือโหมดสูง ให้ตั้ง **3600 วินาที**
และถ้า client รองรับ progress notification ให้ต่อไปแสดงผู้ใช้ด้วย

## ใช้ RAM เท่าไร และวิธีลด

ตัวเลขของแต่ละโหมดอยู่ใน[ตารางโหมดคุณภาพ](#โหมดคุณภาพ-ด่วน--ปกติ--สูง) ส่วนนี้อธิบายสูตร วัดที่ 25 steps ขนาด 1024×1024 บนเครื่อง Apple Silicon 48 GB ด้วย `phys_footprint` ของ process จริง (ไม่ใช่แค่ `ru_maxrss` ที่ไม่นับหน่วยความจำ GPU):

| แบบ | footprint peak | เวลาต่อภาพ (25 steps, CFG 3) |
|---|---|---|
| mflux ปกติ (decode ทั้งภาพ) | 23.5 GiB | 171–172 วินาที |
| `--low-ram` ของ mflux เฉย ๆ | 8.5 GiB (ขึ้นไป 8.4 อีกเมื่อ cache เย็น) | — (วัดที่ 2 steps) |
| สูตรของโปรเจกต์นี้ (tile 256 + decode แยก process) | **5.8 GiB** (denoise 5.75, decode ~4.4) | 181–187 วินาที + ~4 วินาทีเปิด process decode |

สูตรใน `worker.py` มี 3 ข้อ:

1. สั่ง `mx.eval` ผล encode ของ prompt ทันที **ก่อน** ที่ mflux ปล่อย text encoder ถ้าปล่อยให้เป็น lazy graph
   มันจะถือ weights ของ encoder (4 GiB) ไว้จนถึงตอน transformer ทำงาน ทำให้ทั้งสองอยู่พร้อมกัน (peak 7.7 GiB)
2. decode VAE เป็น tile 256 px (ถ้าไม่ tile ใช้ ~19 GiB ตอน decode ที่ 1024²) และจำกัด MLX cache ของ process decode ที่ 256 MB
   (ไม่จำกัด = footprint 6.9 GB สำหรับ decode ที่ใช้จริง 4.0 GiB)
3. **decode ใน process ของตัวเอง**: `worker.py` เป็นตัวประสานเบา ๆ ที่รัน `--denoise` (encode + denoise แล้วบันทึก latents)
   จบแล้วค่อยรัน `--decode` (โหลดเฉพาะ VAE) ไม่ปล่อย transformer ใน process เดิมแล้วหวังว่าจะคืนหน่วยความจำ

เหตุผลของข้อ 3 (วัดได้จริง): ตอนระบบมี memory pressure (LLM ใหญ่โหลดอยู่ + page cache เย็น) หลัง denoise MLX ยังถือ
ส่วนของ transformer ~2.4 GiB ไว้ทั้งที่ไม่มี Python reference เหลือ (รอ 30 วินาที synchronize/gc/clear_cache ก็ไม่คืน)
ทำให้ decode มี peak 7.3 GiB / footprint 8.4 GiB ประมาณ 1 ใน 5–8 รอบ การจบ process คืนให้ OS แน่นอน
หลังแก้: 6 รอบ (cache เย็น 5 อุ่น 1) footprint รวมของ process tree นิ่งที่ 5.76–5.77 GiB

## คุณภาพเทียบกับ mflux ปกติ

เทียบ prompt เดียวกัน seed เดียวกัน (7) 3 ชุดที่ 1024², 25 steps, CFG 3: portrait ชายชรา / ร้านกาแฟมีป้ายตัวอักษร /
ประภาคาร ภาพต่างกันเฉลี่ย 0.7–1.3 จาก 255 (p99 ≤ 11) ไม่เห็นริ้วสีหรือรอยต่อ tile ตัวอักษร `HAPPY BEAN COFFEE`
สะกดถูกทั้งสองแบบ (ดูด้วยตาจากภาพย่อครึ่งขนาด ตัวอย่าง 1 seed ต่อ prompt)

## แก้ไขภาพ (`edit_image`)

แก้ภาพที่มีอยู่แล้วด้วยคำสั่งภาษาอังกฤษ เช่น เปลี่ยนสีเสื้อ เปลี่ยนเสื้อผ้า เอาวัตถุ/คนออก แก้ส่วนที่ผิดสัดส่วน
(ขา มือ) ผลเป็นไฟล์ใหม่ ภาพต้นฉบับไม่ถูกแตะ โหมดด่วนใช้เวลาราวครึ่งนาที มี progress เหมือน `generate_image`

- **รับ:** `image_path` เป็นไฟล์ PNG/JPEG/WebP หรือ `output_path` ของภาพที่เพิ่งสร้าง/แก้ (แก้ต่อเป็นทอด ๆ ได้)
  จำกัด 25 MB, 50 ล้านพิกเซล, สัดส่วนไม่เกิน 4:1 ระบบหมุนตาม EXIF, ลงพื้นขาวถ้ามีความโปร่งใส, ตัด metadata และย่อเป็น ~768 px ก่อนส่งให้ worker
- **ความละเอียดผลลัพธ์:** ~768 px ตามสัดส่วนเดิม (โหมดสูง ~1024 px)
- **RAM (footprint รวม process tree, CFG เปิด):** โหมดด่วน 5.95 GiB · ปกติ **6.8 GiB** · สูง ไม่เกิน 7.6 GiB (mflux ปกติ = 14.7 GiB)
  วิธีลด 3 ข้อ: VAE encode ภาพต้นทางทั้งใบใน process ของตัวเอง (ทำรวมกับส่วนอื่น +3.5 GiB; รุ่นก่อนใช้ tile 256 px ซึ่งทำให้ข้อมูลภาพเพี้ยน 71%), ปิด KV cache ของ token ภาพอ้างอิง (+4.4 GiB ที่ 768 px, +8 GiB ที่ 1024 px),
  และ `mx.eval` embeddings ของ prompt ฝั่ง negative (CFG) ก่อนปล่อย text encoder
- **โมเดล:** checkpoint ฝั่งแก้ไข `…-mflux-edit` (text encoder มี vision tower 5.1 GB, pin ขนาดไฟล์ไว้) ส่วน decode ใช้ VAE ของฝั่งสร้างภาพ (ไฟล์เหมือนกันทุกไบต์)
- **วิธีสั่งให้ได้ผลดี:** ประโยคเดียวบอก "เฉพาะสิ่งที่เปลี่ยน" แล้วลงท้าย `Keep everything else unchanged.` เช่น
  `Change the shirt to red. Keep everything else unchanged.` / `Change the clothes to a red raincoat. Keep the face, hair, pose and background unchanged.` /
  `Remove the vase from the table and fill the area naturally with the table and background. Keep everything else unchanged.` — ทีละ 1 การเปลี่ยนแปลงต่อครั้ง
- **ผลที่ตรวจด้วยตา (768², 25 steps, seed 5):** เปลี่ยนเสื้อชายชราเป็นสีแดง ใบหน้า ท่า และพื้นหลังคงเดิมเกือบทุกพิกเซล

## สร้างภาพใหม่จากภาพอ้างอิง (`generate_image` + `reference_image`)

ใช้เมื่ออยากได้ภาพใหม่ที่ **คนหรือของยังเป็นอันเดิม** เช่น "ผู้หญิงคนเดิมนั่งในคาเฟ่" "ตัวละครนี้ใส่ชุดอัศวิน"

- **รับภาพอ้างอิงภาพเดียว** เป็นพาธสตริงเดียว ข้อกำหนดไฟล์เหมือน `edit_image` และได้ภาพเดียวต่อครั้ง (ใช้ `count` / `prompts` ร่วมไม่ได้)
- **ขนาด** ตาม `aspect_ratio`: โหมดด่วนพื้นที่ราว 768 px, โหมดปกติราว 512 px, โหมดสูงราว 1024 px ภาพอ้างอิงเป็นสัดส่วนอะไรก็ได้
- **วิธีเขียน prompt** เริ่มด้วยการโยงตัวตน แล้วบอกฉากใหม่ ลงท้ายด้วยสิ่งที่ต้องคงเดิม เช่น
  `The same woman as in the reference image, now standing on a beach at sunset in a white sundress. Keep her face, hair, skin tone and age identical. Photorealistic photograph.`
- **ความเหมือน:** ทรงผม สีผิว และโครงหน้าโดยรวมยังเป็นคนเดียวกัน แต่รายละเอียดใบหน้าไม่เหมือนเป๊ะ เพราะไม่มีโมเดลจดจำใบหน้า ถ้าหน้าเพี้ยนให้ลอง seed อื่น
- **ฉากหลัง:** โหมดด่วนอาจมีฉากเดิมติดมาบางส่วน (ที่ลองหนึ่งภาพ ถนนเดิมยังอยู่ข้างชั้นหนังสือ) ให้บรรยายฉากหลังใหม่ให้ครบ
- **หน้าเว็บ:** ช่อง "ภาพอ้างอิง" รับไฟล์ภาพเดียว หรือกด "ใช้เป็นภาพอ้างอิง" ที่ภาพในแกลเลอรี
- ผลวัดเรื่อง K/V cache และตัวแปรที่ปรับได้อยู่ใน [README](README.md#reference-mode-generate_image-with-reference_image)

## ข้อจำกัดที่ต้องรู้

- เวลาขึ้นกับโหมด ขนาด และว่า weights อยู่ใน page cache หรือไม่ ผู้เรียกต้องรอได้
- ภาพในคำสั่งเดียวสร้างทีละภาพ แต่ผู้เรียกคนละตัว (MCP / หน้าเว็บ / CLI) เริ่มพร้อมกันได้ แต่ละงานใช้ RAM ของตัวเอง 5.5–8 GiB จึงควรสั่งทีละงานบนเครื่อง RAM น้อย
- ถ้าภาพกลางคิวล้ม ระบบหยุดและคืนภาพที่เสร็จแล้วเป็น `status: "partial"`
- prompt ยาวเกิน 512 tokens ถูกปฏิเสธ (วัดด้วย tokenizer ของ Qwen)
- ตัวอักษรในภาพ: ข้อความอังกฤษสั้น ๆ ที่ใส่เครื่องหมายคำพูดตรง ๆ มักได้ ส่วนข้อความไทยยังไม่ได้วัด
- กลุ่มคนหลายคนหรือมือ/นิ้ว อาจผิดสัดส่วน ใช้ subject เดียวให้ชัด

## การสั่งงานผ่าน CLI (`./imagegen` / `cli.py`)

รองรับการสั่งงานตรงจาก terminal หรือให้ agent เรียกผ่านคำสั่ง shell โดยใช้ runtime เดียวกับ MCP server และ Web UI ผ่านสคริปต์ `./imagegen` (เรียก `.venv/bin/python cli.py` ให้อัตโนมัติ):

- **ความคืบหน้าและผลลัพธ์:** ข้อความ progress ส่งออกทาง `stderr` ส่วนผลลัพธ์ (path ของไฟล์ภาพ หรือ JSON เมื่อใส่ `--json`) ส่งออกทาง `stdout` จึงนำไปต่อท่อหรือเก็บลงตัวแปรได้สะอาด (`-q/--quiet` เพื่อปิด progress)
- **คัดลอกไฟล์ปลายทาง (`-o/--output`):** ไฟล์ต้นฉบับยังคงอยู่ใน `work/generated/` ตามเดิม แต่ถ้าส่ง `-o /path/to/out.png` (ภาพเดี่ยว) หรือ `-o /path/to/dir` (ชุดหลายภาพ) ระบบจะคัดลอกไฟล์ PNG ไปให้ด้วย
- **พาธภาพอ้างอิง/ภาพแก้ไข:** พาธแบบ relative ใน CLI (เช่น `./photo.png`) จะถูกแปลงเป็น absolute path ให้อัตโนมัติ

```bash
# ตรวจความพร้อมของโมเดลทั้งฝั่งสร้างภาพและแก้ไขภาพ (รองรับ --json)
./imagegen status

# สร้างภาพเดี่ยว (รองรับ -a/--aspect-ratio, -s/--steps, --seed, -o/--output, --json, -q)
./imagegen generate "A quiet mountain lake at sunrise. Photorealistic photograph." -a 16:9 --seed 42

# แบบคุณภาพสูงตั้งแต่แรก (-Q/--quality quick | standard | high ถ้าไม่ใส่ = quick)
./imagegen generate "A quiet mountain lake at sunrise. Photorealistic photograph." -Q high -o ./lake.png

# ภาพด่วนออกมาดี ทำภาพนั้นต่อเป็นคุณภาพสูง (1-5 ภาพ)
./imagegen continue ./work/generated/<ชื่อ1>.png ./work/generated/<ชื่อ2>.png -o ./good/

# สร้างหลายแบบจาก prompt เดียว (-n/--count 1-5) หรือหลาย prompt (--prompts 1-5)
./imagegen generate "A quiet mountain lake at sunrise." -n 3 -o /tmp/lake_batch --json
./imagegen gen --prompts "A red cat on a wooden chair." --prompts "A blue bird on a branch."

# โหมดภาพอ้างอิง (รับภาพเดียวด้วย -r/--reference-image)
./imagegen generate "The same woman standing on a beach at sunset." -r ./portrait.png -a 9:16

# แก้ไขภาพเดิม
./imagegen edit ./photo.png "Change the shirt to red. Keep everything else unchanged." -o ./edited.png
```

## การติดตั้งและเชื่อมต่อ

ขั้นตอนเต็ม (สร้าง venv, ดาวน์โหลดและแปลง weights, ตั้งค่า MCP client) อยู่ใน [README.md](README.md) สรุป:

- weights ดาวน์โหลดจาก `mlx-community/Qwen-Image-2.1-MLX-4bit` แล้วแปลงด้วย `tools/convert_weights.py` (สร้างภาพ และ `--edit` สำหรับแก้ภาพ)
  โหมดด่วนใช้ไฟล์เสริม 67 MB จาก `lightx2v/Qwen-Image-2.1-Lightning` อีกหนึ่งไฟล์
  โปรแกรมไม่ดาวน์โหลดเอง ตรวจขนาดไฟล์ตามที่ pin ไว้ใน `image_runtime.py` ถ้าไม่ตรงจะคืน `model_not_ready`
  ที่เก็บเริ่มต้น `~/Models/ImageStudio/` (ชื่อโฟลเดอร์เดิม) เปลี่ยนได้ด้วย `MCP_IMAGEGEN_MODEL_DIR` / `MCP_IMAGEGEN_EDIT_MODEL_DIR`
- mflux 0.24.0 ติดตั้งด้วย `pip install --no-deps` (ไม่ขยับ mlx/torch/transformers เดิม) ดู `requirements.txt`
- เปิด server: `.venv/bin/python server.py`
- UI: `./run_ui.sh` (พอร์ต 7860) เลือกคุณภาพ อัตราส่วน จำนวนภาพ ภาพอ้างอิง ทำภาพต่อเป็นคุณภาพสูง และดูความคืบหน้าจาก SSE ต้อง restart UI เพื่อโหลดโค้ดใหม่

## วิธีเขียน prompt

- เขียนเป็นภาษาอังกฤษ 1–2 ประโยค: subject, ฉาก, มุมกล้อง, แสง, สไตล์ เช่น
  `A red ceramic teapot on a linen tablecloth, close-up product photograph, morning window light, soft shadows`
- ใส่รายละเอียดสำคัญก่อน เลือก subject เดียว
- ข้อความในภาพให้ใส่ในเครื่องหมายคำพูดตรง ๆ เช่น `a sign that reads "HAPPY BEAN COFFEE"`
- wallpaper/banner → `16:9`, โปสเตอร์มือถือ/portrait → `9:16`, ไม่ระบุ → `1:1`
- result มี `next_action` ให้ส่งไฟล์ภาพด้วย tool `send_file` ถ้า client ของคุณไม่มี tool นี้ ใช้ `output_path` ได้เลย

## การดำเนินงานที่ปลอดภัย

- worker ทำงานใน process แยก 1 ภาพต่อ 1 process จบแล้วคืน RAM ทั้งหมด timeout 10 นาที (โหมดสูง 20 นาที) ถูก terminate/kill เฉพาะ process ที่ตัวเองสร้าง
- ตั้ง `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` ไม่มี network ระหว่างสร้างภาพ
- ภาพที่สร้างอยู่ใน `work/` ซึ่ง `.gitignore` กันไว้ ไม่ถูก commit
