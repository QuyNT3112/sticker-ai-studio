# AI Sticker Studio

Ứng dụng web **chạy hoàn toàn local trên GPU** để tạo, chỉnh sửa, chuyển ảnh thành GIF/WebP động, tìm kiếm ảnh mẫu bằng AI và quản lý toàn bộ kho dữ liệu sticker thông qua **Data Catalog & ETL Pipeline** tích hợp sẵn.

---

## 1. Công nghệ sử dụng

| Lớp (Layer) | Công nghệ / Thư viện | Vai trò |
| :--- | :--- | :--- |
| **Backend & API** | Python 3.11, FastAPI, Uvicorn | REST API bất đồng bộ, phục vụ file tĩnh & xử lý tác vụ ML/ETL |
| **AI Generation (Tĩnh)** | PyTorch (CUDA 12.1), Diffusers, SDXL-Turbo, IP-Adapter-Plus, InstructPix2Pix, FLUX.1-Kontext (tuỳ chọn) | Tạo mới sticker & chỉnh sửa động tác giữ nguyên nhân vật |
| **AI Generation (Động)** | AnimateDiff-Lightning (8-step), DreamShaper-8 (`fp16`), `AnimateDiffVideoToVideoPipeline` | Tạo GIF/WebP chuyển động từ prompt hoặc từ ảnh tĩnh (offline) |
| **Computer Vision & Hậu kỳ** | OpenCV (`DISOpticalFlow`), Pillow, NumPy, SciPy, `rembg` (`isnet-general-use` / `u2net`) | Tách nền, chống rung biên alpha, nội suy quang học, phát hiện/sửa frame lỗi, đóng viền sticker |
| **AI Search & NLP** | SigLIP (`google/siglip-base-patch16-384`), Qwen2.5-VL-3B-Instruct, `deep-translator`, BeautifulSoup4, `httpx` | Mở rộng từ khoá, quét ảnh mẫu & xếp hạng độ tương đồng thị giác; tự dịch prompt Việt → Anh |
| **Data Engineering** | SQLite (chế độ `WAL`), `hashlib` (SHA-256), Perceptual `dHash` (64-bit), CSV/JSONL | Metadata Catalog, ETL idempotent, phát hiện trùng lặp, Data Quality & Lineage |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript | Giao diện 5 tab, xem trước nền caro trong suốt, báo cáo KPI & bảng tra cứu catalog |

---

## 2. Chức năng chính của dự án

1. **🎨 Sticker Studio (AI Diffusion)**
   - Tạo sticker mới từ prompt (Tiếng Việt hoặc Tiếng Anh — tự dịch & tối ưu cho giới hạn token CLIP).
   - Chỉnh sửa động tác/biểu cảm từ ảnh mẫu bằng **SDXL-Turbo + IP-Adapter-Plus**, **InstructPix2Pix** hoặc **FLUX.1-Kontext-dev**.
   - Tự tách nền trong suốt, thêm viền trắng die-cut, tăng độ nét (`UnsharpMask`), xuất nhiều kích thước (512px → 2048px) và tải `.ZIP`.

2. **🎬 Sticker Chuyển Động / Image-to-GIF (Offline AI)**
   - **📸 Ảnh → GIF mượt (Motion Preset, ~2s, 0 frame lỗi):** giữ 100% nét gốc với 7 chuyển động lặp vô tận (`bounce`, `sway`, `pulse`, `float`, `wave`, `wiggle`, `spin_pop`).
   - **🤖 Ảnh → GIF bằng AI (AnimateDiff Img2Img):** tải ảnh lên + mô tả chuyển động, điều chỉnh `Strength` để bám sát nhân vật gốc.
   - **✨ Chữ → GIF bằng AI (AnimateDiff Text2Video):** tạo sticker chuyển động mới từ prompt.
   - Tự xuất đồng thời **GIF động**, **WebP RGBA động**, **ZIP toàn bộ frame PNG**, và **Contact Sheet** soi keyframe.
   - Tên file tải về gắn kèm `preset/mode + batch_id + timestamp` để tải nhiều GIF liên tiếp không bị ghi đè.

3. **📐 2D Code Sticker (SVG Vector)**
   - Sinh mã SVG 2D từ mô tả hoặc chỉnh sửa trực tiếp mã code, render siêu nét ở mọi độ phân giải.

4. **🔍 AI Visual Search (Pinterest & Web)**
   - Tự động mở rộng từ khoá bằng AI, quét nhiều nguồn ảnh, so sánh độ tương đồng với ảnh mẫu bằng **SigLIP** và cho phép chuyển thẳng ảnh sang Studio để chỉnh sửa.

5. **📊 Data Pipeline & Catalog**
   - Bảng điều khiển KPI dữ liệu: tổng tài sản, số sticker động, dung lượng lưu trữ, số file trùng lặp (SHA-256), dung lượng có thể giải phóng, số file lỗi/hỏng.
   - Quét & lập chỉ mục ETL toàn bộ thư viện `stickers/` và `outputs/` chỉ với 1 nút bấm.
   - Tra cứu/lọc catalog theo loại tài sản, collection, tên file hoặc mã băm `SHA-256`.
   - Theo dõi nhật ký thực thi (`pipeline_runs`) và xuất dữ liệu chuẩn **CSV (UTF-8 BOM)**, **JSONL** và **Runs Log JSONL**.

---

## 3. Điểm nổi bật dưới góc nhìn Data Engineering

```mermaid
flowchart LR
    A["Nguồn dữ liệu: stickers/ & uploads"] --> B["ETL & Validation (Profile, Decode, SHA-256, dHash)"]
    C["AI Pipelines: Diffusion / AnimateDiff / Motion Preset"] --> D["Self-Healing QA (Phát hiện & sửa frame lỗi, DIS Optical Flow)"]
    D --> E["Post-Process & Output (GIF / WebP / PNG / ZIP)"]
    E --> B
    B --> F["SQLite Catalog (WAL Mode): assets & pipeline_runs"]
    F --> G["Dashboard KPI, Dedup Report & Export CSV / JSONL"]
```

- **Kiến trúc Metadata Catalog & Lineage chuẩn mực:**
  - Mô hình quan hệ gồm 2 bảng có index rõ ràng (`assets` & `pipeline_runs`) trên SQLite chế độ **`WAL`** — an toàn khi đọc/ghi đồng thời từ FastAPI và không cần dựng thêm DB server nặng nề.
  - Tự động ghi **Data Lineage** cho mọi lần sinh sticker: lưu lại `pipeline_name`, `model_key`, `prompt_raw`, `prompt_used`, `seed`, `params_json`, `elapsed_sec`, `smoothness_score`, `bad_frames_repaired` và liên kết trực tiếp với các file đầu ra.
- **ETL Idempotent & Quản trị vòng đời dữ liệu:**
  - Pipeline quét dùng cơ chế **`UPSERT (ON CONFLICT(rel_path) DO UPDATE)`** nên có thể chạy lại nhiều lần không sinh bản ghi trùng.
  - Tự động **pruning** các bản ghi mồ côi khi file gốc đã bị xoá khỏi ổ đĩa.
- **Phát hiện trùng lặp đa tầng (Deduplication):**
  - **`SHA-256`** để bắt trùng lặp chính xác byte-for-byte và tính toán chính xác dung lượng có thể thu hồi (`reclaimable_mb`).
  - **`dHash` 64-bit (Perceptual Hash)** sẵn sàng mở rộng cho bài toán phát hiện trùng lặp thị giác (near-duplicate) giữa các kích thước/định dạng khác nhau.
- **Data Quality & Self-Healing cho dữ liệu media động:**
  - Trước khi lưu sản phẩm GIF/WebP, mỗi frame đều được kiểm tra tự động: phát hiện `NaN/Inf`, frame trống/đen, frame chớp sáng bất thường (so với **baseline median toàn video** để tránh đánh dấu nhầm frame kề) và frame glitch nhảy đột ngột.
  - Frame lỗi được **tự sửa chữa bằng nội suy quang học `DISOpticalFlow`**, sau đó chấm điểm định lượng **`smoothness_score` (0–100)** và lưu vào bảng `pipeline_runs` để theo dõi chất lượng theo thời gian.
  - Chống rung biên alpha theo thời gian và khoá **unified bounding box** trên toàn bộ chuỗi frame để loại bỏ nhiễu hình học (spatial jitter).
- **Tối ưu hạ tầng & điều phối tài nguyên (Resource-Aware Engineering):**
  - **Model Cache Offloading:** tự động đặt `HF_HOME`, `TORCH_HOME`, `U2NET_HOME` sang ổ dung lượng lớn (`D:\Model LLM`).
  - **VRAM Orchestration:** `ModelManager` thread-safe đảm bảo tại một thời điểm chỉ giữ 1 model nặng trong VRAM (12GB), kết hợp `enable_model_cpu_offload()`, `enable_vae_slicing()` và `enable_vae_tiling()`.
  - **Tối ưu tốc độ pipeline:** tách nền `rembg` chỉ chạy trên các frame AI gốc thay vì chạy cả trên frame lặp/nội suy, giảm ~2–3.7× thời gian xử lý end-to-end.
- **Khả năng tích hợp & tái sử dụng dữ liệu (Data Portability):**
  - Xuất **CSV (UTF-8 BOM)** mở tốt trên Excel với dữ liệu tiếng Việt.
  - Xuất **JSONL** (`sticker_catalog.jsonl`, `pipeline_runs.jsonl`) sẵn sàng nạp vào các pipeline ML/fine-tuning hoặc công cụ BI (Power BI, Metabase, DuckDB).

---

## 4. Cấu trúc thư mục

```text
ai-sticker-studio/
├── backend/
│   ├── config.py                         # Cấu hình đường dẫn cache (ổ D:) & registry model
│   ├── main.py                           # FastAPI server, API endpoints & auto-lineage hooks
│   └── services/
│       ├── model_manager.py              # Quản lý VRAM & lazy load model
│       ├── sticker_service.py            # Tạo/sửa sticker tĩnh (SDXL-Turbo / IP-Adapter / Pix2Pix)
│       ├── animated_sticker_service.py   # Tạo GIF/WebP (Motion Preset, AnimateDiff, QA/Repair)
│       ├── data_catalog.py               # SQLite Catalog, ETL, SHA-256/dHash & Export CSV/JSONL
│       ├── postprocess.py                # Tách nền rembg, đóng viền sticker, UnsharpMask
│       ├── prompt_utils.py               # Dịch Việt→Anh & tối ưu prompt
│       ├── vector_sticker.py             # Tạo & render sticker SVG 2D
│       ├── search_ai.py                  # Mở rộng từ khoá & xếp hạng SigLIP
│       └── image_scraper.py              # Thu thập ảnh ứng viên từ Pinterest & Web
├── frontend/
│   ├── index.html                        # Giao diện 5 tab
│   ├── app.js                            # Xử lý tương tác UI & gọi API
│   └── styles.css                        # Dark theme hiện đại
├── requirements.txt
├── start.bat                             # Khởi chạy nhanh trên Windows
└── .gitignore                            # Loại trừ .env, outputs/, stickers/
```

---

## 5. Cài đặt & Chạy nhanh

```bash
# 1. Cài đặt thư viện (Python 3.11 + CUDA 12.1)
pip install -r requirements.txt

# 2. Chạy ứng dụng (tự thiết lập cache model sang ổ D:\Model LLM)
start.bat
```

Hoặc chạy thủ công:

```powershell
$env:HF_HOME="D:\Model LLM\hf_cache"
$env:TORCH_HOME="D:\Model LLM\torch_cache"
$env:U2NET_HOME="D:\Model LLM\u2net_cache"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Sau đó mở trình duyệt tại: **http://127.0.0.1:8000**

---

## 6. Kết quả thực nghiệm (mẫu đo trên RTX 3060 12GB)

| Hạng mục | Kết quả |
| :--- | :--- |
| Ảnh → GIF (`bounce`, 16 frame, 512×512) | **1.67s**, 0 frame lỗi, độ mượt **92.4/100** |
| Prompt → Sticker động (AnimateDiff-Lightning 8-step, 12→44 frame) | ~**13s** suy luận GPU, 0 frame lỗi, độ mượt **81.1/100** |
| ETL Scan thư viện thật (212 tài sản, 83.91 MB) | **4.1s**, phát hiện **18 nhóm trùng lặp (24 file, 8.46 MB có thể tiết kiệm)** |
