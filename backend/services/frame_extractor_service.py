import json
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import cv2
from PIL import Image

from backend.config import EXTRACTED_FRAMES_DIR
from backend.services.resize_service import _extract_animated_frames, sanitize_filename_part

_VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm"}


def _save_single_frame(im: Image.Image, out_path: Path, output_format: str) -> None:
    if output_format == "jpg":
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        bg.save(out_path, format="JPEG", quality=95)
    elif output_format == "webp":
        im.convert("RGBA").save(out_path, format="WEBP", quality=95, method=4)
    else:
        im.convert("RGBA").save(out_path, format="PNG")


def _extract_video_frames(
    raw_bytes: bytes,
    temp_path: Path,
    every_n: int,
    max_frames: int,
) -> tuple[list[Image.Image], int, int, float, int, float]:
    """Extract frames from an MP4/video file using OpenCV.

    Returns (frames, width, height, fps, total_source_frames, total_duration_sec).
    """
    temp_path.write_bytes(raw_bytes)
    cap = cv2.VideoCapture(str(temp_path))
    try:
        if not cap.isOpened():
            raise ValueError("Không thể mở file video MP4. Vui lòng kiểm tra định dạng/codec.")

        fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = fps_raw if fps_raw > 0.1 else 24.0
        reported_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        frames: list[Image.Image] = []
        width = 0
        height = 0
        read_idx = 0

        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if read_idx % every_n == 0 and len(frames) < max_frames:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                im = Image.fromarray(rgb, mode="RGB").convert("RGBA")
                if width == 0:
                    width, height = im.size
                frames.append(im)
            read_idx += 1

        total_source = max(reported_total, read_idx)
        duration_sec = round(read_idx / fps, 2) if fps > 0 else 0.0
        if not frames:
            raise ValueError("Không đọc được frame nào từ file video.")
        return frames, width, height, round(fps, 2), total_source, duration_sec
    finally:
        cap.release()
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def extract_frames_to_zip(
    filename: str,
    raw_bytes: bytes,
    output_format: str = "png",
    every_n: int = 1,
    max_frames: int = 300,
    name_prefix: str = "",
) -> dict[str, Any]:
    """Extract frames from an animated GIF, animated WebP, or MP4 video and package as ZIP."""
    if not raw_bytes:
        raise ValueError("File tải lên rỗng.")

    t0 = time.time()
    ext_in = Path(filename or "").suffix.lower()
    output_format = (output_format or "png").strip().lower()
    if output_format not in ("png", "webp", "jpg"):
        output_format = "png"

    every_n = max(1, min(60, int(every_n)))
    max_frames = max(1, min(1000, int(max_frames)))

    orig_stem = Path(filename or "frames").stem
    prefix = sanitize_filename_part(name_prefix.strip() or orig_stem, fallback="frame")

    batch_id = uuid.uuid4().hex[:10]
    batch_dir = EXTRACTED_FRAMES_DIR / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    if ext_in in _VIDEO_EXTS:
        temp_video = batch_dir / f"_tmp_input{ext_in or '.mp4'}"
        frames, width, height, fps, total_source, duration_sec = _extract_video_frames(
            raw_bytes=raw_bytes,
            temp_path=temp_video,
            every_n=every_n,
            max_frames=max_frames,
        )
        source_format = ext_in.lstrip(".") or "mp4"
    else:
        meta = _extract_animated_frames(raw_bytes)
        all_frames = meta["frames"]
        durations = meta["durations"]
        width = meta["orig_w"]
        height = meta["orig_h"]
        total_source = len(all_frames)
        total_ms = sum(durations)
        duration_sec = round(total_ms / 1000.0, 2)
        fps = round((total_source / (total_ms / 1000.0)), 2) if total_ms > 0 else 0.0
        source_format = meta["format"]
        frames = [all_frames[i] for i in range(0, total_source, every_n)][:max_frames]

    if not frames:
        raise ValueError("Không có frame nào được tách ra.")

    pad = max(3, len(str(len(frames))))
    frame_items: list[dict[str, Any]] = []
    zip_filename = f"{prefix}_frames.zip"
    zip_path = batch_dir / zip_filename

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, im in enumerate(frames, start=1):
            fname = f"{prefix}_{idx:0{pad}d}.{output_format}"
            fpath = batch_dir / fname
            _save_single_frame(im, fpath, output_format)
            zf.write(fpath, arcname=fname)
            frame_items.append(
                {
                    "index": idx,
                    "filename": fname,
                    "url": f"/outputs/extracted_frames/{batch_id}/{fname}",
                    "size_bytes": fpath.stat().st_size,
                }
            )

    manifest = {
        "batch_id": batch_id,
        "zip_filename": zip_filename,
        "files": [f["filename"] for f in frame_items],
    }
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    elapsed = round(time.time() - t0, 2)
    return {
        "batch_id": batch_id,
        "source_filename": filename,
        "source_format": source_format,
        "output_format": output_format,
        "width": width,
        "height": height,
        "fps": fps,
        "duration_sec": duration_sec,
        "total_source_frames": total_source,
        "extracted_count": len(frame_items),
        "every_n": every_n,
        "elapsed_sec": elapsed,
        "zip_filename": zip_filename,
        "zip_bytes": zip_path.stat().st_size,
        "zip_url": f"/api/frames/download-zip/{batch_id}",
        "frames": frame_items,
    }
