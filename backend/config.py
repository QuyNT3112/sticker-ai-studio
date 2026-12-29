import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(ENV_PATH)

# Ensure model caches are placed on D: drive before importing ML libraries
os.environ.setdefault("HF_HOME", r"D:\Model LLM\hf_cache")
os.environ.setdefault("TORCH_HOME", r"D:\Model LLM\torch_cache")
os.environ.setdefault("U2NET_HOME", r"D:\Model LLM\u2net_cache")

OUTPUT_DIR = BASE_DIR / "outputs"
STICKERS_DIR = OUTPUT_DIR / "stickers"
ANIMATED_STICKERS_DIR = OUTPUT_DIR / "animated_stickers"
VIDEO_DIR = OUTPUT_DIR / "videos"
RESIZED_DIR = OUTPUT_DIR / "resized"
EXTRACTED_FRAMES_DIR = OUTPUT_DIR / "extracted_frames"
SEARCH_CACHE_DIR = OUTPUT_DIR / "search_cache"
UPLOAD_DIR = OUTPUT_DIR / "uploads"

for d in (OUTPUT_DIR, STICKERS_DIR, ANIMATED_STICKERS_DIR, VIDEO_DIR, RESIZED_DIR, EXTRACTED_FRAMES_DIR, SEARCH_CACHE_DIR, UPLOAD_DIR):
    d.mkdir(parents=True, exist_ok=True)

HF_TOKEN = os.getenv("HF_TOKEN", "").strip() or None

# Model registry optimized for NVIDIA RTX 3060 12GB VRAM + 32GB RAM
MODEL_REGISTRY = {
    "sdxl-ip-adapter": {
        "id": "stabilityai/sdxl-turbo",
        "label": "SDXL-Turbo + IP-Adapter-Plus (Giữ đúng nhân vật & Đổi động tác, Khuyên dùng)",
        "type": "ip_adapter_edit",
        "gated": False,
        "vram_gb": 7.5,
    },
    "sdxl-turbo": {
        "id": "stabilityai/sdxl-turbo",
        "label": "SDXL-Turbo (Tạo sticker mới từ prompt, Nhanh, Không cần Token)",
        "type": "text_and_img2img",
        "gated": False,
        "vram_gb": 6.5,
    },
    "instruct-pix2pix": {
        "id": "timbrooks/instruct-pix2pix",
        "label": "InstructPix2Pix (Chỉnh sửa ảnh theo lệnh, Nhẹ)",
        "type": "edit",
        "gated": False,
        "vram_gb": 4.0,
    },
    "flux-kontext": {
        "id": "black-forest-labs/FLUX.1-Kontext-dev",
        "label": "FLUX.1-Kontext-dev 4-bit (Bám sát nhân vật nhất - Cần HF Token)",
        "type": "flux_edit",
        "gated": True,
        "vram_gb": 8.5,
    },
}

SEARCH_MODELS = {
    "siglip": "google/siglip-base-patch16-384",
    "vlm": "Qwen/Qwen2.5-VL-3B-Instruct",
}

ANIMATED_MODELS = {
    "animatediff-lightning-8step": {
        "base_id": "Lykon/dreamshaper-8",
        "adapter_config_repo": "guoyww/animatediff-motion-adapter-v1-5-2",
        "lightning_repo": "ByteDance/AnimateDiff-Lightning",
        "lightning_filename": "animatediff_lightning_8step_diffusers.safetensors",
        "steps": 8,
        "guidance_scale": 1.8,
        "label": "AnimateDiff-Lightning 8-step + DreamShaper-8 (Mượt, Offline, ~8-12s)",
        "vram_gb": 5.5,
    },
}

VIDEO_MODELS = {
    "svd-xt": {
        "id": "stabilityai/stable-video-diffusion-img2vid-xt",
        "label": "Stable Video Diffusion XT (Ảnh thật → MP4 mượt, giữ nét cao)",
        "default_frames": 25,
        "default_steps": 25,
        "vram_gb": 8.5,
    },
}
