from __future__ import annotations

import shutil
import subprocess
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from backend.config import VIDEO_DIR, VIDEO_MODELS
from backend.services.model_manager import model_manager


def _round_to_multiple(value: int, mult: int = 64) -> int:
    return max(mult, int(round(value / mult)) * mult)


def prepare_input_image(
    image: Image.Image,
    resolution: str = "hd",
) -> tuple[Image.Image, int, int]:
    """Center-crop and resize while preserving aspect ratio to multiples of 64.

    Presets:
      - "hd": ~1024x576 (16:9), ~768x768 (1:1), ~576x1024 (9:16)
      - "balanced": ~896x512 (16:9), ~640x640 (1:1), ~512x896 (9:16)
      - "fast": ~768x448 (16:9), ~576x576 (1:1), ~448x768 (9:16)
    """
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    src_w, src_h = rgb.size
    aspect = src_w / max(src_h, 1)

    target_area_map = {
        "hd": 1024 * 576,        # ~589k px (native SVD-XT)
        "balanced": 896 * 512,   # ~458k px
        "fast": 768 * 448,       # ~344k px
    }
    target_area = target_area_map.get(resolution, target_area_map["hd"])

    raw_h = (target_area / aspect) ** 0.5
    raw_w = raw_h * aspect

    # Clamp extreme aspect ratios so SVD stays stable
    target_w = _round_to_multiple(min(max(int(raw_w), 448), 1024), 64)
    target_h = _round_to_multiple(min(max(int(raw_h), 448), 1024), 64)

    # Fit cleanly with center crop so zero stretching occurs
    prepared = ImageOps.fit(rgb, (target_w, target_h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    return prepared, target_w, target_h


def _interpolate_pair_dis(
    dis: cv2.DISOpticalFlow,
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    t: float,
) -> np.ndarray:
    """Bidirectional DIS optical-flow frame interpolation for smooth motion."""
    gray_a = cv2.cvtColor(frame_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(frame_b, cv2.COLOR_RGB2GRAY)

    flow_ab = dis.calc(gray_a, gray_b, None)
    flow_ba = dis.calc(gray_b, gray_a, None)

    h, w = gray_a.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    # Forward warp A -> t
    map_ax = grid_x - flow_ab[..., 0] * t
    map_ay = grid_y - flow_ab[..., 1] * t
    warped_a = cv2.remap(frame_a, map_ax, map_ay, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Backward warp B -> t
    map_bx = grid_x - flow_ba[..., 0] * (1.0 - t)
    map_by = grid_y - flow_ba[..., 1] * (1.0 - t)
    warped_b = cv2.remap(frame_b, map_bx, map_by, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    blended = (1.0 - t) * warped_a.astype(np.float32) + t * warped_b.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def interpolate_frames_smooth(frames_rgb: list[np.ndarray], factor: int = 2) -> list[np.ndarray]:
    """Increase frame rate smoothly using bidirectional DIS optical flow."""
    if factor <= 1 or len(frames_rgb) < 2:
        return frames_rgb

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setUseMeanNormalization(True)

    out: list[np.ndarray] = []
    for i in range(len(frames_rgb) - 1):
        a = frames_rgb[i]
        b = frames_rgb[i + 1]
        out.append(a)
        for s in range(1, factor):
            t = s / float(factor)
            out.append(_interpolate_pair_dis(dis, a, b, t))
    out.append(frames_rgb[-1])
    return out


def _apply_subtle_sharpen(frames_rgb: list[np.ndarray], amount: float = 0.25) -> list[np.ndarray]:
    if amount <= 0:
        return frames_rgb
    sharpened: list[np.ndarray] = []
    for f in frames_rgb:
        blur = cv2.GaussianBlur(f, (0, 0), sigmaX=1.0)
        res = cv2.addWeighted(f, 1.0 + amount, blur, -amount, 0)
        sharpened.append(res)
    return sharpened


def _compute_smoothness_score(frames_rgb: list[np.ndarray]) -> float:
    """Estimate temporal smoothness (0-100) from frame-to-frame luminance delta stability."""
    if len(frames_rgb) < 3:
        return 100.0
    diffs = []
    for i in range(len(frames_rgb) - 1):
        a = frames_rgb[i].astype(np.float32)
        b = frames_rgb[i + 1].astype(np.float32)
        diffs.append(float(np.mean(np.abs(b - a))))
    arr = np.array(diffs, dtype=np.float32)
    med = float(np.median(arr)) + 1e-5
    jitter = float(np.std(arr)) / med
    score = max(0.0, min(100.0, 100.0 - jitter * 45.0))
    return round(score, 1)


def _find_ffmpeg_exe() -> str:
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("Không tìm thấy ffmpeg để xuất video MP4.") from exc


def encode_mp4_h264(
    frames_rgb: list[np.ndarray],
    output_path: Path,
    fps: float,
    crf: int = 17,
) -> Path:
    """Encode RGB numpy frames to high-quality browser-ready H.264 MP4."""
    ffmpeg_exe = _find_ffmpeg_exe()
    h, w, _ = frames_rgb[0].shape
    # H.264 yuv420p requires even dimensions
    even_w = w - (w % 2)
    even_h = h - (h % 2)

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{even_w}x{even_h}",
        "-r", f"{fps:.3f}",
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames_rgb:
            if frame.shape[1] != even_w or frame.shape[0] != even_h:
                frame = frame[:even_h, :even_w]
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait(timeout=180)
        if ret != 0:
            raise RuntimeError(f"ffmpeg encode lỗi (code {ret}): {stderr[-500:]}")
    finally:
        if proc.poll() is None:
            proc.kill()
    return output_path


def generate_video_from_image(
    image: Image.Image,
    model_key: str = "svd-xt",
    resolution: str = "hd",
    num_frames: int = 25,
    num_inference_steps: int = 25,
    motion_bucket_id: int = 110,
    noise_aug_strength: float = 0.02,
    interp_factor: int = 2,
    fps: float = 16.0,
    loop_mode: str = "forward",
    sharpen_amount: float = 0.2,
    decode_chunk_size: int = 4,
    crf: int = 17,
    seed: Optional[int] = -1,
) -> dict[str, Any]:
    """Generate a smooth, high-quality MP4 video from a static image using SVD-XT + DIS Optical Flow."""
    t0 = time.perf_counter()

    if model_key not in VIDEO_MODELS:
        model_key = "svd-xt"

    num_frames = max(14, min(25, int(num_frames)))
    num_inference_steps = max(12, min(40, int(num_inference_steps)))
    motion_bucket_id = max(20, min(220, int(motion_bucket_id)))
    noise_aug_strength = max(0.0, min(0.15, float(noise_aug_strength)))
    interp_factor = max(1, min(3, int(interp_factor)))
    fps = max(8.0, min(60.0, float(fps)))
    decode_chunk_size = max(1, min(8, int(decode_chunk_size)))

    if seed is None or seed < 0:
        seed = int(torch.seed() % (2**31 - 1))

    prepared_img, width, height = prepare_input_image(image, resolution=resolution)

    pipe = model_manager.get_svd_pipeline(model_key)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    # Set SVD conditioning fps proportional to raw motion pacing
    svd_cond_fps = 7

    with torch.inference_mode():
        result = pipe(
            prepared_img,
            width=width,
            height=height,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            motion_bucket_id=motion_bucket_id,
            noise_aug_strength=noise_aug_strength,
            fps=svd_cond_fps,
            decode_chunk_size=decode_chunk_size,
            generator=generator,
        )
    raw_pil_frames: list[Image.Image] = result.frames[0]
    frames_rgb = [np.array(f.convert("RGB"), dtype=np.uint8) for f in raw_pil_frames]

    # Seamless ping-pong loop if requested
    if loop_mode == "pingpong" and len(frames_rgb) > 2:
        frames_rgb = frames_rgb + list(reversed(frames_rgb[1:-1]))

    # Optical flow frame interpolation for silky-smooth motion without stutter
    if interp_factor > 1:
        frames_rgb = interpolate_frames_smooth(frames_rgb, factor=interp_factor)

    # Subtle sharpening to preserve original fur/feather/detail quality
    if sharpen_amount > 0:
        frames_rgb = _apply_subtle_sharpen(frames_rgb, amount=sharpen_amount)

    smoothness_score = _compute_smoothness_score(frames_rgb)

    batch_id = uuid.uuid4().hex[:8]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mp4_name = f"i2v_{model_key}_{batch_id}_{stamp}.mp4"
    preview_name = f"i2v_{model_key}_{batch_id}_{stamp}_preview.png"

    mp4_path = VIDEO_DIR / mp4_name
    preview_path = VIDEO_DIR / preview_name

    encode_mp4_h264(frames_rgb, mp4_path, fps=fps, crf=crf)
    Image.fromarray(frames_rgb[0]).save(preview_path, format="PNG")

    elapsed = round(time.perf_counter() - t0, 2)
    duration_sec = round(len(frames_rgb) / fps, 2)
    size_mb = round(mp4_path.stat().st_size / (1024 * 1024), 2)

    return {
        "batch_id": batch_id,
        "model": model_key,
        "model_id": VIDEO_MODELS[model_key]["id"],
        "seed": seed,
        "width": width,
        "height": height,
        "raw_frames": len(raw_pil_frames),
        "total_frames": len(frames_rgb),
        "interp_factor": interp_factor,
        "fps": fps,
        "duration_sec": duration_sec,
        "size_mb": size_mb,
        "loop_mode": loop_mode,
        "motion_bucket_id": motion_bucket_id,
        "noise_aug_strength": noise_aug_strength,
        "smoothness_score": smoothness_score,
        "elapsed_sec": elapsed,
        "files": {
            "mp4": f"/outputs/videos/{mp4_name}",
            "preview": f"/outputs/videos/{preview_name}",
        },
        "mp4_filename": mp4_name,
    }
