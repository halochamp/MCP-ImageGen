# คู่มือใช้งาน MCP-ImageGen (Qwen Image 2.1 แบบ low-RAM)

MCP-ImageGen สร้างและแก้ภาพ **ในเครื่อง Apple Silicon ล้วน** ด้วย Qwen Image 2.1 (4-bit, mflux) ไม่มี LLM ภายใน ไม่มีเบราว์เซอร์
และไม่เรียก API ภาพจากภายนอก ใช้ RAM จริงประมาณ **5.8 GiB** ตอนสร้างภาพ (6.7 GiB ตอนแก้ภาพ) จึงรันคู่กับโมเดล LLM ใหญ่ในเครื่อง
(~35 GB) ได้ ประวัติของ backend เดิม (SanaSprint) อยู่ใน git history ก่อน 2026-11-05 ของโปรเจกต์ต้นทาง

ติดตั้งและเชื่อมต่อ: ดู [README.md](README.md) (ภาษาอังกฤษ) เอกสารนี้เป็นคู่มือใช้งานและตัวเลขที่วัดได้

## ขอบเขตที่รองรับ

- tool สองตัว: `generate_image` สร้างภาพ **ทีละ 1 ภาพต่อครั้ง** และ `edit_image` แก้ภาพที่มีอยู่ ใช้เวลาประมาณ **3 นาที** ต่อภาพ (25 steps + CFG)
- `aspect_ratio` เลือกได้ 4 แบบ ถ้าไม่เลือกจะเป็น `1:1`:

| aspect_ratio | ขนาด |
|---|---|
| `1:1` (ค่าเริ่มต้น) | 1024×1024 |
| `4:3` | 1152×864 |
| `16:9` | 1280×720 |
| `9:16` | 720×1280 |

- `steps` 25–40 (ค่าเริ่มต้น 25 น้อยกว่านี้ภาพไม่คม ตามที่วัดไว้), `seed` เว้นว่าง = สุ่ม
  seed เดิม + prompt เดิม + aspect_ratio/steps เดิม ได้ภาพเดิม
- guidance (3.0) และ negative prompt ตายตัวฝั่ง server
- ภาพอยู่ใน `work/generated/` เก็บ 7 วัน และจำกัดรวม 1 GiB
- ไม่มี LoRA

## ความคืบหน้าระหว่างรอ

ระหว่างสร้างภาพ server ส่ง MCP progress เป็นข้อความไทยให้ผู้เรียกเห็นว่ากำลังทำอะไร:
`กำลังโหลดโมเดล Qwen Image` → `กำลังแปลง prompt` → `กำลังสร้างภาพ n/25` → `กำลังถอดรหัสเป็นภาพ` → `กำลังบันทึกไฟล์`
และถ้า worker เงียบเกิน 10 วินาที (เช่น โหลดโมเดลตอน cache เย็น) จะส่งซ้ำพร้อม `ผ่านไป N วินาที`

ค่า timeout ต่อ tool ของ MCP client ส่วนใหญ่ default อยู่ราว 60 วินาที ซึ่งสั้นเกินไปสำหรับภาพ 3 นาที ให้ตั้ง **อย่างน้อย 1200 วินาที**
และถ้า client รองรับ progress notification ให้ต่อไปแสดงผู้ใช้ด้วย

## ใช้ RAM เท่าไร และวิธีลด

วัดที่ 1024×1024 บนเครื่อง Apple Silicon 48 GB ด้วย `phys_footprint` ของ process จริง (ไม่ใช่แค่ `ru_maxrss` ที่ไม่นับหน่วยความจำ GPU):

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
(ขา มือ) ผลเป็นไฟล์ใหม่ ภาพต้นฉบับไม่ถูกแตะ ใช้เวลา 3–4 นาที มี progress เหมือน `generate_image`

- **รับ:** `image_path` เป็นไฟล์ PNG/JPEG/WebP หรือ `output_path` ของภาพที่เพิ่งสร้าง/แก้ (แก้ต่อเป็นทอด ๆ ได้)
  จำกัด 25 MB, 50 ล้านพิกเซล, สัดส่วนไม่เกิน 4:1 ระบบหมุนตาม EXIF, ลงพื้นขาวถ้ามีความโปร่งใส, ตัด metadata และย่อเป็น ~768 px ก่อนส่งให้ worker
- **ความละเอียดผลลัพธ์:** ~768 px ตามสัดส่วนเดิม (ย่อจากต้นฉบับเพื่อให้ RAM พอ: ภาพที่ใหญ่กว่านี้ใช้ RAM เกิน)
- **RAM (footprint รวม process tree, CFG เปิด):** **6.7 GiB** ที่ 768 px (1024 px = 7.9 GiB, mflux ปกติ = 14.7 GiB)
  วิธีลด 3 ข้อ: VAE encode ภาพอ้างอิงเป็น tile 256 px (เต็มภาพ +3.5 GiB), ปิด KV cache ของ token ภาพอ้างอิง (+4.4 GiB ที่ 768 px, +8 GiB ที่ 1024 px),
  และ `mx.eval` embeddings ของ prompt ฝั่ง negative (CFG) ก่อนปล่อย text encoder
- **โมเดล:** checkpoint ฝั่งแก้ไข `…-mflux-edit` (text encoder มี vision tower 5.1 GB, pin ขนาดไฟล์ไว้) ส่วน decode ใช้ VAE ของฝั่งสร้างภาพ (ไฟล์เหมือนกันทุกไบต์)
- **วิธีสั่งให้ได้ผลดี:** ประโยคเดียวบอก "เฉพาะสิ่งที่เปลี่ยน" แล้วลงท้าย `Keep everything else unchanged.` เช่น
  `Change the shirt to red. Keep everything else unchanged.` / `Change the clothes to a red raincoat. Keep the face, hair, pose and background unchanged.` /
  `Remove the vase from the table and fill the area naturally with the table and background. Keep everything else unchanged.` — ทีละ 1 การเปลี่ยนแปลงต่อครั้ง
- **ผลที่ตรวจด้วยตา (768², 25 steps, seed 5):** เปลี่ยนเสื้อชายชราเป็นสีแดง ใบหน้า ท่า และพื้นหลังคงเดิมเกือบทุกพิกเซล

## ข้อจำกัดที่ต้องรู้

- ใช้เวลาประมาณ 3 นาทีต่อภาพ (ขึ้นกับขนาดและว่า weights อยู่ใน page cache หรือไม่) ผู้เรียกต้องรอได้
- รัน 1 ภาพต่อครั้งทั้งเครื่อง (host lock) ถ้าอีกงานค้างอยู่จะรอสูงสุด 15 นาทีแล้วคืน `busy`
- prompt ยาวเกิน 512 tokens ถูกปฏิเสธ (วัดด้วย tokenizer ของ Qwen)
- ตัวอักษรในภาพ: ข้อความอังกฤษสั้น ๆ ที่ใส่เครื่องหมายคำพูดตรง ๆ มักได้ ส่วนข้อความไทยยังไม่ได้วัด
- กลุ่มคนหลายคนหรือมือ/นิ้ว อาจผิดสัดส่วน ใช้ subject เดียวให้ชัด

## การติดตั้งและเชื่อมต่อ

ขั้นตอนเต็ม (สร้าง venv, ดาวน์โหลดและแปลง weights, ตั้งค่า MCP client) อยู่ใน [README.md](README.md) สรุป:

- weights ดาวน์โหลดจาก `mlx-community/Qwen-Image-2.1-MLX-4bit` แล้วแปลงด้วย `tools/convert_weights.py` (สร้างภาพ และ `--edit` สำหรับแก้ภาพ)
  โปรแกรมไม่ดาวน์โหลดเอง ตรวจขนาดไฟล์ตามที่ pin ไว้ใน `image_runtime.py` ถ้าไม่ตรงจะคืน `model_not_ready`
  ที่เก็บเริ่มต้น `~/Models/ImageStudio/` (ชื่อโฟลเดอร์เดิม) เปลี่ยนได้ด้วย `MCP_IMAGEGEN_MODEL_DIR` / `MCP_IMAGEGEN_EDIT_MODEL_DIR`
- mflux 0.24.0 ติดตั้งด้วย `pip install --no-deps` (ไม่ขยับ mlx/torch/transformers เดิม) ดู `requirements.txt`
- เปิด server: `.venv/bin/python server.py`
- UI: `./run_ui.sh` (พอร์ต 7860) เลือกอัตราส่วน 4 แบบ สร้างทีละภาพ และดูความคืบหน้าจาก SSE ต้อง restart UI เพื่อโหลดโค้ดใหม่

## วิธีเขียน prompt

- เขียนเป็นภาษาอังกฤษ 1–2 ประโยค: subject, ฉาก, มุมกล้อง, แสง, สไตล์ เช่น
  `A red ceramic teapot on a linen tablecloth, close-up product photograph, morning window light, soft shadows`
- ใส่รายละเอียดสำคัญก่อน เลือก subject เดียว
- ข้อความในภาพให้ใส่ในเครื่องหมายคำพูดตรง ๆ เช่น `a sign that reads "HAPPY BEAN COFFEE"`
- wallpaper/banner → `16:9`, โปสเตอร์มือถือ/portrait → `9:16`, ไม่ระบุ → `1:1`
- result มี `next_action` ให้ส่งไฟล์ภาพด้วย tool `send_file` ถ้า client ของคุณไม่มี tool นี้ ใช้ `output_path` ได้เลย

## การดำเนินงานที่ปลอดภัย

- worker ทำงานใน process แยก 1 ภาพต่อ 1 process จบแล้วคืน RAM ทั้งหมด timeout 10 นาที ถูก terminate/kill เฉพาะ process ที่ตัวเองสร้าง
- ตั้ง `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` ไม่มี network ระหว่างสร้างภาพ
- ภาพที่สร้างอยู่ใน `work/` ซึ่ง `.gitignore` กันไว้ ไม่ถูก commit
