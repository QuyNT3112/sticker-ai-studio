import io
import math
import time
import uuid
import zipfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

from backend.config import ANIMATED_MODELS, ANIMATED_STICKERS_DIR
from backend.services.aura_effects import generate_aura_frames
from backend.services.model_manager import model_manager
from backend.services.postprocess import _get_rembg_session
from backend.services.prompt_utils import optimize_prompt_for_diffusion


ANIMATED_STYLE_SUFFIX = (
    ", cute kawaii cartoon sticker animation, single centered character, "
    "clean bold outlines, vibrant flat colors, isolated on solid pure white background, "
    "smooth gentle loopable motion, static locked camera, sharp clean illustration"
)

ANIMATED_NEGATIVE_PROMPT = (
    "camera pan, camera zoom, camera shake, flickering, flashing, glitch, frame jump, "
    "corrupted, static noise, blurry, low quality, watermark, text, signature, "
    "multiple characters, sprite sheet, inset icon, floating head, duplicate, "
    "complex background, busy background, dark background, "
    "ground shadow, cropped, deformed, extra limbs, morphing face"
)


def _make_generator(seed: Optional[int]) -> tuple[torch.Generator, int]:
    used_seed = seed if (seed is not None and seed >= 0) else int(torch.randint(0, 2**31 - 1, (1,)).item())
    gen = torch.Generator(device="cpu").manual_seed(used_seed)
    return gen, used_seed


def _pil_to_rgb_np(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def _rgb_np_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _dis_interpolate_pair(frame_a: np.ndarray, frame_b: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Motion-compensated frame interpolation using OpenCV DISOpticalFlow.
    Falls back cleanly to linear blending where flow looks unreliable/warped.
    """
    try:
        a_u8 = np.clip(frame_a, 0, 255).astype(np.uint8)
        b_u8 = np.clip(frame_b, 0, 255).astype(np.uint8)
        gray_a = cv2.cvtColor(a_u8, cv2.COLOR_RGB2GRAY)
        gray_b = cv2.cvtColor(b_u8, cv2.COLOR_RGB2GRAY)

        h, w = gray_a.shape
        dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        flow_ab = dis.calc(gray_a, gray_b, np.zeros((h, w, 2), dtype=np.float32))
        flow_ba = dis.calc(gray_b, gray_a, np.zeros((h, w, 2), dtype=np.float32))

        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

        map_a_x = grid_x - alpha * flow_ba[..., 0]
        map_a_y = grid_y - alpha * flow_ba[..., 1]
        map_b_x = grid_x - (1.0 - alpha) * flow_ab[..., 0]
        map_b_y = grid_y - (1.0 - alpha) * flow_ab[..., 1]

        warp_a = cv2.remap(a_u8, map_a_x, map_a_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warp_b = cv2.remap(b_u8, map_b_x, map_b_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        warped = (1.0 - alpha) * warp_a.astype(np.float32) + alpha * warp_b.astype(np.float32)
        blended = (1.0 - alpha) * frame_a + alpha * frame_b

        # Safety mask: if flow magnitude is extreme (> 35px) or warped pixels diverge too far,
        # smoothly fall back to linear blend to avoid tearing/ghost artifacts.
        mag_ab = np.sqrt(flow_ab[..., 0] ** 2 + flow_ab[..., 1] ** 2)
        mag_ba = np.sqrt(flow_ba[..., 0] ** 2 + flow_ba[..., 1] ** 2)
        max_mag = np.maximum(mag_ab, mag_ba)
        warp_diff = np.mean(np.abs(warp_a.astype(np.float32) - warp_b.astype(np.float32)), axis=2)

        conf = np.ones((h, w), dtype=np.float32)
        conf *= np.clip(1.0 - (max_mag - 28.0) / 18.0, 0.0, 1.0)
        conf *= np.clip(1.0 - (warp_diff - 45.0) / 40.0, 0.0, 1.0)
        conf = cv2.GaussianBlur(conf, (5, 5), 1.0)[..., None]

        return conf * warped + (1.0 - conf) * blended
    except Exception:
        return (1.0 - alpha) * frame_a + alpha * frame_b


def detect_and_repair_bad_frames(frames: list[np.ndarray]) -> tuple[list[np.ndarray], dict]:
    """Detect corrupted, blank, flashing, or glitch-spike frames and repair them
    using optical-flow interpolation from valid neighboring frames.
    """
    n = len(frames)
    if n < 3:
        return frames, {
            "bad_frames_detected": [],
            "bad_frames_repaired": 0,
            "mean_frame_diff": 0.0,
            "max_frame_diff": 0.0,
            "smoothness_score": 100.0,
        }

    bad_set: set[int] = set()
    means = np.zeros(n, dtype=np.float32)
    stds = np.zeros(n, dtype=np.float32)

    for i, f in enumerate(frames):
        if not np.isfinite(f).all():
            bad_set.add(i)
            continue
        gray = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
        m = float(np.mean(gray))
        s = float(np.std(gray))
        means[i] = m
        stds[i] = s
        # Blank/flat/black/white corrupted frame
        if s < 3.0:
            bad_set.add(i)

    # Frame-to-frame absolute differences
    adj_diffs = []
    for i in range(n - 1):
        if i in bad_set or (i + 1) in bad_set:
            adj_diffs.append(np.nan)
        else:
            adj_diffs.append(float(np.mean(np.abs(frames[i + 1] - frames[i]))))

    valid_diffs = [d for d in adj_diffs if not math.isnan(d)]
    median_diff = float(np.median(valid_diffs)) if valid_diffs else 1.0
    median_diff = max(median_diff, 1.5)

    # Robust baseline brightness across valid frames so a flash frame never drags its neighbor
    valid_means = [float(means[i]) for i in range(n) if i not in bad_set]
    baseline_mean = float(np.median(valid_means)) if valid_means else 128.0

    # Detect sudden brightness flash or isolated glitch/pop frames
    for i in range(1, n - 1):
        if i in bad_set:
            continue
        is_flash = abs(float(means[i]) - baseline_mean) > 40.0
        if is_flash:
            bad_set.add(i)
            continue

        if (i - 1) in bad_set or (i + 1) in bad_set:
            continue
        prev_d = float(np.mean(np.abs(frames[i] - frames[i - 1])))
        next_d = float(np.mean(np.abs(frames[i + 1] - frames[i])))
        skip_d = float(np.mean(np.abs(frames[i + 1] - frames[i - 1])))

        is_glitch_spike = (
            prev_d > max(2.4 * median_diff, 18.0)
            and next_d > max(2.4 * median_diff, 18.0)
            and skip_d < 0.78 * min(prev_d, next_d)
        )
        if is_glitch_spike:
            bad_set.add(i)

    # Repair flagged frames
    repaired = [f.copy() for f in frames]
    for i in sorted(bad_set):
        prev_idx = next((j for j in range(i - 1, -1, -1) if j not in bad_set), None)
        next_idx = next((j for j in range(i + 1, n) if j not in bad_set), None)

        if prev_idx is not None and next_idx is not None:
            alpha = (i - prev_idx) / float(next_idx - prev_idx)
            repaired[i] = _dis_interpolate_pair(repaired[prev_idx], repaired[next_idx], alpha=alpha)
        elif prev_idx is not None:
            repaired[i] = repaired[prev_idx].copy()
        elif next_idx is not None:
            repaired[i] = repaired[next_idx].copy()
        else:
            repaired[i] = np.full_like(frames[i], 255.0)

    # Compute final smoothness metrics after repair
    final_diffs = [
        float(np.mean(np.abs(repaired[i + 1] - repaired[i])))
        for i in range(n - 1)
    ]
    mean_d = float(np.mean(final_diffs)) if final_diffs else 0.0
    max_d = float(np.max(final_diffs)) if final_diffs else 0.0
    std_d = float(np.std(final_diffs)) if final_diffs else 0.0

    # Smoothness score penalizes jerky variance relative to mean motion
    cv_ratio = std_d / max(mean_d, 1.0)
    spike_ratio = max(0.0, (max_d / max(mean_d, 1.0)) - 1.6)
    smoothness = max(0.0, min(100.0, 100.0 - cv_ratio * 28.0 - spike_ratio * 18.0))

    return repaired, {
        "bad_frames_detected": sorted(bad_set),
        "bad_frames_repaired": len(bad_set),
        "mean_frame_diff": round(mean_d, 2),
        "max_frame_diff": round(max_d, 2),
        "smoothness_score": round(smoothness, 1),
    }


def apply_loop_mode(frames: list[np.ndarray], loop_mode: str = "pingpong") -> list[np.ndarray]:
    """Ensure the animated sticker loops smoothly without a jarring jump."""
    n = len(frames)
    if n < 3:
        return frames

    if loop_mode == "pingpong":
        # Exclude duplicate endpoints so motion doesn't pause at turnaround
        return frames + frames[-2:0:-1]

    if loop_mode == "crossfade":
        k = max(2, min(4, n // 4))
        core = [f.copy() for f in frames[:-k]]
        tail = frames[-k:]
        head = frames[:k]
        for i in range(k):
            # Cosine easing for buttery loop wrap
            t = (i + 1) / float(k + 1)
            w = 0.5 - 0.5 * math.cos(math.pi * t)
            core[i] = (1.0 - w) * tail[i] + w * head[i]
        return core

    return frames


def interpolate_frames_smooth(frames: list[np.ndarray], closed_loop: bool = True) -> list[np.ndarray]:
    """Double temporal smoothness by inserting 1 DIS optical-flow frame between neighbors."""
    n = len(frames)
    if n < 2:
        return frames
    out: list[np.ndarray] = []
    for i in range(n - 1):
        out.append(frames[i])
        out.append(_dis_interpolate_pair(frames[i], frames[i + 1], alpha=0.5))
    out.append(frames[-1])
    if closed_loop:
        out.append(_dis_interpolate_pair(frames[-1], frames[0], alpha=0.5))
    return out


def _remove_bg_raw_alpha(
    rgb_frames: list[np.ndarray],
    remove_bg: bool = True,
) -> list[np.ndarray]:
    """Run rembg ONLY on the raw AI frames and apply temporal alpha smoothing.
    Returns list of RGBA float32 arrays (H, W, 4).
    """
    n = len(rgb_frames)
    if not remove_bg:
        return [
            np.dstack([np.clip(f, 0, 255).astype(np.float32), np.full(f.shape[:2], 255.0, dtype=np.float32)])
            for f in rgb_frames
        ]

    from rembg import remove

    session = _get_rembg_session()
    rgba_list: list[np.ndarray] = []
    for f in rgb_frames:
        pil_rgb = _rgb_np_to_pil(f)
        buf = io.BytesIO()
        pil_rgb.save(buf, format="PNG")
        out_bytes = remove(buf.getvalue(), session=session)
        if isinstance(out_bytes, bytes):
            rgba_img = Image.open(io.BytesIO(out_bytes)).convert("RGBA")
        elif isinstance(out_bytes, Image.Image):
            rgba_img = out_bytes.convert("RGBA")
        else:
            rgba_img = Image.fromarray(np.asarray(out_bytes, dtype=np.uint8)).convert("RGBA")
        rgba_list.append(np.asarray(rgba_img, dtype=np.float32))

    # Temporal alpha smoothing across neighbors to eliminate edge shimmer/flicker
    out: list[np.ndarray] = []
    for i in range(n):
        prev_a = rgba_list[max(0, i - 1)][..., 3]
        curr_a = rgba_list[i][..., 3]
        next_a = rgba_list[min(n - 1, i + 1)][..., 3]
        avg_a = 0.2 * prev_a + 0.6 * curr_a + 0.2 * next_a
        avg_u8 = np.clip(avg_a, 0, 255).astype(np.uint8)
        avg_u8 = cv2.GaussianBlur(avg_u8, (3, 3), 0.6)
        merged = rgba_list[i].copy()
        merged[..., 3] = avg_u8.astype(np.float32)
        out.append(merged)
    return out


def _stabilize_and_style_rgba(
    rgba_frames: list[np.ndarray],
    remove_bg: bool = True,
    border_px: int = 12,
    output_size: int = 512,
    sharpen: bool = True,
) -> list[Image.Image]:
    """Stabilize framing using a single unified bounding box across all RGBA frames,
    add crisp white die-cut border, and resize cleanly to output_size x output_size.
    """
    n = len(rgba_frames)
    if not remove_bg:
        results = []
        for f in rgba_frames:
            im = Image.fromarray(np.clip(f, 0, 255).astype(np.uint8), mode="RGBA").resize(
                (output_size, output_size), Image.Resampling.LANCZOS
            )
            if sharpen:
                r, g, b, a = im.split()
                rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=1.0, percent=105, threshold=2))
                r2, g2, b2 = rgb.split()
                im = Image.merge("RGBA", (r2, g2, b2, a))
            results.append(im)
        return results

    # Unified bounding box across ALL frames so the sticker never jumps or shakes
    h, w = rgba_frames[0].shape[:2]
    min_x, min_y, max_x, max_y = w, h, 0, 0
    found_any = False
    for f in rgba_frames:
        ys, xs = np.where(f[..., 3] > 20)
        if xs.size > 0 and ys.size > 0:
            found_any = True
            min_x = min(min_x, int(xs.min()))
            min_y = min(min_y, int(ys.min()))
            max_x = max(max_x, int(xs.max()))
            max_y = max(max_y, int(ys.max()))

    if not found_any:
        min_x, min_y, max_x, max_y = 0, 0, w - 1, h - 1

    pad_margin = max(border_px + 10, 16)
    crop_x0 = max(0, min_x - pad_margin)
    crop_y0 = max(0, min_y - pad_margin)
    crop_x1 = min(w, max_x + pad_margin + 1)
    crop_y1 = min(h, max_y + pad_margin + 1)

    crop_w = crop_x1 - crop_x0
    crop_h = crop_y1 - crop_y0
    square_side = max(crop_w, crop_h)
    offset_x = (square_side - crop_w) // 2
    offset_y = (square_side - crop_h) // 2

    final_frames: list[Image.Image] = []
    for i in range(n):
        u8 = np.clip(rgba_frames[i], 0, 255).astype(np.uint8)
        pil_frame = Image.fromarray(u8, mode="RGBA").crop((crop_x0, crop_y0, crop_x1, crop_y1))

        canvas = Image.new("RGBA", (square_side, square_side), (0, 0, 0, 0))
        canvas.paste(pil_frame, (offset_x, offset_y), pil_frame)

        if border_px > 0:
            alpha_ch = canvas.split()[3]
            kernel = border_px * 2 + 1
            dilated = alpha_ch.filter(ImageFilter.MaxFilter(kernel))
            dilated = dilated.filter(ImageFilter.GaussianBlur(radius=1.2))
            border_layer = Image.new("RGBA", canvas.size, (255, 255, 255, 255))
            border_layer.putalpha(dilated)
            canvas = Image.alpha_composite(border_layer, canvas)

        resized = canvas.resize((output_size, output_size), Image.Resampling.LANCZOS)
        if sharpen:
            r, g, b, a = resized.split()
            rgb_s = Image.merge("RGB", (r, g, b)).filter(
                ImageFilter.UnsharpMask(radius=1.0, percent=108, threshold=2)
            )
            r2, g2, b2 = rgb_s.split()
            resized = Image.merge("RGBA", (r2, g2, b2, a))
        final_frames.append(resized)

    return final_frames


def _interpolate_rgba_pair(frame_a: np.ndarray, frame_b: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Interpolate both RGB and Alpha smoothly for seamless animated stickers."""
    rgb_mid = _dis_interpolate_pair(frame_a[..., :3], frame_b[..., :3], alpha=alpha)
    a_mid = (1.0 - alpha) * frame_a[..., 3] + alpha * frame_b[..., 3]
    return np.dstack([rgb_mid, a_mid])


def interpolate_rgba_frames_smooth(frames: list[np.ndarray], closed_loop: bool = True) -> list[np.ndarray]:
    """Double temporal smoothness for RGBA frames without re-running rembg."""
    n = len(frames)
    if n < 2:
        return frames
    out: list[np.ndarray] = []
    for i in range(n - 1):
        out.append(frames[i])
        out.append(_interpolate_rgba_pair(frames[i], frames[i + 1], alpha=0.5))
    out.append(frames[-1])
    if closed_loop:
        out.append(_interpolate_rgba_pair(frames[-1], frames[0], alpha=0.5))
    return out


def _save_animated_webp(frames: list[Image.Image], path: Path, fps: float) -> None:
    duration_ms = max(20, round(1000.0 / max(1.0, fps)))
    frames[0].save(
        path,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        quality=90,
        method=4,
        background=(0, 0, 0, 0),
    )


def _save_animated_gif(frames: list[Image.Image], path: Path, fps: float) -> None:
    """Save crisp transparent animated GIF with disposal=2 (no ghosting trails)."""
    duration_ms = max(20, round(1000.0 / max(1.0, fps)))
    gif_frames: list[Image.Image] = []
    for im in frames:
        rgba = im.convert("RGBA")
        alpha = rgba.split()[3]
        # Convert RGB to 255-color palette, reserve index 255 for transparency
        rgb = rgba.convert("RGB")
        quant = rgb.quantize(colors=255, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        mask = Image.eval(alpha, lambda a: 255 if a <= 96 else 0)
        quant.paste(255, mask)
        quant.info["transparency"] = 255
        quant.info["disposal"] = 2
        gif_frames.append(quant)

    gif_frames[0].save(
        path,
        format="GIF",
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
        transparency=255,
        optimize=False,
    )


def _save_frames_zip(frames: list[Image.Image], path: Path) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, im in enumerate(frames, start=1):
            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=True)
            zf.writestr(f"frame_{idx:03d}.png", buf.getvalue())


def _save_contact_sheet(frames: list[Image.Image], path: Path, max_cols: int = 6) -> None:
    """Create a compact preview strip of keyframes for visual inspection."""
    step = max(1, len(frames) // 12)
    sample = frames[::step][:12]
    if not sample:
        return
    tw = 160
    th = 160
    cols = min(max_cols, len(sample))
    rows = math.ceil(len(sample) / cols)
    sheet = Image.new("RGBA", (cols * tw, rows * th), (30, 34, 46, 255))
    for i, im in enumerate(sample):
        thumb = im.resize((tw, th), Image.Resampling.LANCZOS)
        x = (i % cols) * tw
        y = (i // cols) * th
        sheet.paste(thumb, (x, y), thumb)
    sheet.save(path, format="PNG")


def generate_animated_sticker(
    prompt: str,
    model_key: str = "animatediff-lightning-8step",
    num_frames: int = 12,
    fps: float = 12.0,
    output_size: int = 512,
    loop_mode: str = "pingpong",
    smooth_interp: bool = True,
    remove_bg: bool = True,
    border_px: int = 12,
    sharpen: bool = True,
    enhance_prompt: bool = True,
    guidance_scale: Optional[float] = None,
    seed: Optional[int] = -1,
) -> dict:
    """Generate a smooth, seamless, QA-checked offline animated sticker from a prompt."""
    t0 = time.time()
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("Vui lòng nhập prompt mô tả sticker chuyển động.")

    if model_key not in ANIMATED_MODELS:
        raise ValueError(f"Model không hợp lệ: {model_key}")

    cfg = ANIMATED_MODELS[model_key]
    num_frames = max(8, min(24, num_frames))
    fps = max(4.0, min(24.0, fps))
    output_size = max(128, min(768, output_size))
    border_px = max(0, min(28, border_px))
    eff_guidance = guidance_scale if guidance_scale is not None else float(cfg["guidance_scale"])
    loop_mode = loop_mode if loop_mode in ("pingpong", "crossfade", "forward") else "pingpong"

    gen, used_seed = _make_generator(seed)
    condensed, extra_neg = optimize_prompt_for_diffusion(prompt, is_edit=False)
    final_prompt = condensed
    if enhance_prompt and "sticker" not in final_prompt.lower():
        final_prompt = final_prompt + ANIMATED_STYLE_SUFFIX
    neg_prompt = f"{ANIMATED_NEGATIVE_PROMPT}, {extra_neg}" if extra_neg else ANIMATED_NEGATIVE_PROMPT

    pipe = model_manager.get_animated_pipeline(model_key)

    out = pipe(
        prompt=final_prompt,
        negative_prompt=neg_prompt,
        num_frames=num_frames,
        num_inference_steps=cfg["steps"],
        guidance_scale=eff_guidance,
        width=512,
        height=512,
        generator=gen,
    )
    raw_pil_frames: list[Image.Image] = out.frames[0]
    raw_np_frames = [_pil_to_rgb_np(im) for im in raw_pil_frames]

    # QA & auto-repair corrupted / blank / flashing / glitch frames
    qa_frames, qa_report = detect_and_repair_bad_frames(raw_np_frames)

    # FAST PATH: run rembg + temporal alpha smoothing ONLY on the N raw AI frames
    raw_rgba_frames = _remove_bg_raw_alpha(qa_frames, remove_bg=remove_bg)

    # Apply seamless loop mode on RGBA frames (zero redundant rembg calls!)
    looped_rgba = apply_loop_mode(raw_rgba_frames, loop_mode=loop_mode)

    # Optional optical-flow interpolation for silky smooth motion
    if smooth_interp:
        final_rgba_np = interpolate_rgba_frames_smooth(
            looped_rgba,
            closed_loop=(loop_mode != "forward"),
        )
        effective_fps = min(24.0, fps * 2.0) if fps <= 12.0 else fps
    else:
        final_rgba_np = looped_rgba
        effective_fps = fps

    # Unified bounding box stabilization, crisp die-cut border & resize
    rgba_frames = _stabilize_and_style_rgba(
        final_rgba_np,
        remove_bg=remove_bg,
        border_px=border_px,
        output_size=output_size,
        sharpen=sharpen,
    )

    batch_id = uuid.uuid4().hex[:10]
    webp_name = f"anim_{batch_id}.webp"
    gif_name = f"anim_{batch_id}.gif"
    zip_name = f"anim_{batch_id}_frames.zip"
    sheet_name = f"anim_{batch_id}_preview.png"

    _save_animated_webp(rgba_frames, ANIMATED_STICKERS_DIR / webp_name, fps=effective_fps)
    _save_animated_gif(rgba_frames, ANIMATED_STICKERS_DIR / gif_name, fps=effective_fps)
    _save_frames_zip(rgba_frames, ANIMATED_STICKERS_DIR / zip_name)
    _save_contact_sheet(rgba_frames, ANIMATED_STICKERS_DIR / sheet_name)

    elapsed = round(time.time() - t0, 2)
    return {
        "batch_id": batch_id,
        "mode": "text",
        "model": model_key,
        "seed": used_seed,
        "prompt_used": final_prompt,
        "raw_frames": num_frames,
        "total_frames": len(rgba_frames),
        "fps": round(effective_fps, 1),
        "loop_mode": loop_mode,
        "smooth_interp": smooth_interp,
        "output_size": output_size,
        "elapsed_sec": elapsed,
        "qa": qa_report,
        "files": {
            "webp": f"/outputs/animated_stickers/{webp_name}",
            "gif": f"/outputs/animated_stickers/{gif_name}",
            "frames_zip": f"/outputs/animated_stickers/{zip_name}",
            "contact_sheet": f"/outputs/animated_stickers/{sheet_name}",
        },
    }


def _tight_alpha_bbox(rgba: Image.Image, alpha_threshold: int = 40) -> Optional[tuple[int, int, int, int]]:
    """Compute tight bounding box ignoring faint halo/dust pixels (alpha <= threshold)."""
    alpha = np.asarray(rgba.split()[3], dtype=np.uint8)
    ys, xs = np.where(alpha > alpha_threshold)
    if xs.size == 0 or ys.size == 0:
        return rgba.getbbox()
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _prepare_rgba_sticker_subject(
    image: Image.Image,
    remove_bg: bool = True,
    border_px: int = 12,
    canvas_size: int = 512,
    padding_ratio: float = 0.06,
) -> Image.Image:
    """Prepare a single crisp transparent RGBA sticker centered with balanced breathing room
    so the character stays large & bold while motion transforms never clip at edges.
    """
    # If uploaded image already has genuine transparency, preserve its clean original alpha
    rgba = image.convert("RGBA")
    has_existing_alpha = False
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        alpha_arr = np.asarray(rgba.split()[3], dtype=np.uint8)
        transparent_ratio = float(np.mean(alpha_arr < 245))
        if transparent_ratio > 0.05:
            has_existing_alpha = True

    if not has_existing_alpha and remove_bg:
        from rembg import remove

        session = _get_rembg_session()
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        out_bytes = remove(buf.getvalue(), session=session)
        if isinstance(out_bytes, bytes):
            rgba = Image.open(io.BytesIO(out_bytes)).convert("RGBA")
        elif isinstance(out_bytes, Image.Image):
            rgba = out_bytes.convert("RGBA")
        else:
            rgba = Image.fromarray(np.asarray(out_bytes, dtype=np.uint8)).convert("RGBA")

    bbox = _tight_alpha_bbox(rgba, alpha_threshold=40)
    if bbox:
        rgba = rgba.crop(bbox)

    # Add white die-cut sticker border BEFORE centering into motion canvas
    if border_px > 0 and remove_bg and not has_existing_alpha:
        pad = border_px + 6
        w, h = rgba.size
        tmp = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
        tmp.paste(rgba, (pad, pad), rgba)
        alpha = tmp.split()[3]
        dilated = alpha.filter(ImageFilter.MaxFilter(border_px * 2 + 1))
        dilated = dilated.filter(ImageFilter.GaussianBlur(radius=1.2))
        border_layer = Image.new("RGBA", tmp.size, (255, 255, 255, 255))
        border_layer.putalpha(dilated)
        rgba = Image.alpha_composite(border_layer, tmp)
        b2 = _tight_alpha_bbox(rgba, alpha_threshold=40)
        if b2:
            rgba = rgba.crop(b2)

    # Fit inside canvas_size tightly while keeping safe margin for motion (extra top headroom for bounce)
    inner = max(64, round(canvas_size * (1.0 - 2.0 * padding_ratio)))
    w, h = rgba.size
    scale = inner / float(max(w, h, 1))
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    resized = rgba.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    y_offset = min(canvas_size - new_h, (canvas_size - new_h) // 2 + round(canvas_size * 0.03))
    canvas.paste(resized, ((canvas_size - new_w) // 2, max(0, y_offset)), resized)
    return canvas


def _apply_sticker_transform(
    base_rgba: Image.Image,
    dx: float = 0.0,
    dy: float = 0.0,
    angle_deg: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    pivot_y_ratio: float = 0.5,
    sharpen: bool = True,
) -> Image.Image:
    """Apply ultra-clean anti-aliased affine transform around a chosen pivot point."""
    w, h = base_rgba.size
    arr = np.asarray(base_rgba, dtype=np.uint8)
    cx = w * 0.5
    cy = h * pivot_y_ratio

    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    # Compose scale -> rotate -> translate about (cx, cy)
    a11 = cos_a * scale_x
    a12 = -sin_a * scale_y
    a21 = sin_a * scale_x
    a22 = cos_a * scale_y
    tx = (cx + dx) - (a11 * cx + a12 * cy)
    ty = (cy + dy) - (a21 * cx + a22 * cy)
    mat = np.array([[a11, a12, tx], [a21, a22, ty]], dtype=np.float32)

    warped = cv2.warpAffine(
        arr,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    im = Image.fromarray(warped, mode="RGBA")
    if sharpen:
        r, g, b, a = im.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.8, percent=104, threshold=2))
        r2, g2, b2 = rgb.split()
        im = Image.merge("RGBA", (r2, g2, b2, a))
    return im


def generate_animated_from_image_preset(
    image: Image.Image,
    motion_preset: str = "bounce",
    intensity: float = 1.0,
    num_frames: int = 16,
    fps: float = 16.0,
    output_size: int = 512,
    remove_bg: bool = True,
    border_px: int = 12,
    sharpen: bool = True,
    aura_color: str = "gold",
) -> dict:
    """Create a buttery-smooth, 100% seamless, zero-glitch GIF/WebP from a static image
    using physics-inspired closed-loop motion presets or energy aura effects.
    """
    t0 = time.time()
    num_frames = max(8, min(32, num_frames))
    fps = max(6.0, min(30.0, fps))
    output_size = max(128, min(768, output_size))
    border_px = max(0, min(28, border_px))
    k = max(0.3, min(1.8, intensity))

    is_aura = motion_preset in (
        "aura_saiyan",
        "aura_electric",
        "aura_sphere",
        "aura_magic",
        "aura_shockwave",
        "aura_sparkle",
        "aura_rainbow",
        "aura_water",
        "aura_saiyan_blink",
        "aura_electric_blink",
        "aura_sphere_blink",
        "aura_magic_blink",
        "aura_shockwave_blink",
        "aura_sparkle_blink",
        "aura_rainbow_blink",
        "aura_water_blink",
    )
    subject = _prepare_rgba_sticker_subject(
        image=image,
        remove_bg=remove_bg,
        border_px=border_px,
        canvas_size=output_size,
        padding_ratio=0.145 if is_aura else 0.095,
    )

    if is_aura:
        frames = generate_aura_frames(
            subject=subject,
            aura_type=motion_preset,
            aura_color=aura_color,
            num_frames=num_frames,
            intensity=k,
            sharpen=sharpen,
        )
    else:
        frames = []
        for i in range(num_frames):
            # Closed-loop phase t in [0, 2*pi) -> guaranteed 100% seamless loop
            theta = 2.0 * math.pi * (i / float(num_frames))
            s = math.sin(theta)
            c = math.cos(theta)
            s2 = math.sin(2.0 * theta)

            dx = dy = angle = 0.0
            sx = sy = 1.0
            pivot_y = 0.5

            if motion_preset == "bounce":
                # Smooth squash & stretch parabolic bounce anchored near feet
                hop = abs(s)
                dy = -output_size * 0.075 * k * hop
                squash = 0.06 * k * (1.0 - 2.0 * hop)
                sx = 1.0 + squash
                sy = 1.0 - squash
                pivot_y = 0.85
            elif motion_preset == "sway":
                angle = 8.5 * k * s
                dx = output_size * 0.025 * k * s
                dy = -output_size * 0.012 * k * (1.0 - c)
                pivot_y = 0.82
            elif motion_preset == "pulse":
                scale = 1.0 + 0.08 * k * (0.5 - 0.5 * c) + 0.03 * k * max(0.0, s2)
                sx = sy = scale
                pivot_y = 0.5
            elif motion_preset == "float":
                dy = -output_size * 0.045 * k * s
                angle = 3.2 * k * math.sin(theta + math.pi * 0.25)
                pivot_y = 0.5
            elif motion_preset == "wiggle":
                angle = 7.0 * k * s2
                dx = output_size * 0.018 * k * s
                sx = 1.0 + 0.025 * k * c
                sy = 1.0 - 0.025 * k * c
                pivot_y = 0.72
            elif motion_preset == "wave":
                # Cute waving tilt pivoted at the bottom center
                angle = 11.0 * k * s
                sx = 1.0 + 0.02 * k * abs(s)
                sy = 1.0 - 0.015 * k * abs(s)
                pivot_y = 0.90
            elif motion_preset == "spin_pop":
                angle = 10.0 * k * s
                pop = 1.0 + 0.07 * k * (0.5 - 0.5 * math.cos(2.0 * theta))
                sx = sy = pop
                dy = -output_size * 0.035 * k * abs(s)
                pivot_y = 0.6
            else:
                # Default fallback: gentle float
                dy = -output_size * 0.045 * k * s
                angle = 3.0 * k * c

            frames.append(
                _apply_sticker_transform(
                    subject,
                    dx=dx,
                    dy=dy,
                    angle_deg=angle,
                    scale_x=sx,
                    scale_y=sy,
                    pivot_y_ratio=pivot_y,
                    sharpen=sharpen,
                )
            )

    # Measure smoothness score for transparent QA reporting
    np_frames = [_pil_to_rgb_np(im.convert("RGB")) for im in frames]
    diffs = [float(np.mean(np.abs(np_frames[(i + 1) % num_frames] - np_frames[i]))) for i in range(num_frames)]
    mean_d = float(np.mean(diffs)) if diffs else 0.0
    max_d = float(np.max(diffs)) if diffs else 0.0
    std_d = float(np.std(diffs)) if diffs else 0.0
    cv_ratio = std_d / max(mean_d, 1.0)
    smoothness = max(0.0, min(100.0, 100.0 - cv_ratio * 22.0))

    batch_id = uuid.uuid4().hex[:10]
    webp_name = f"anim_{batch_id}.webp"
    gif_name = f"anim_{batch_id}.gif"
    zip_name = f"anim_{batch_id}_frames.zip"
    sheet_name = f"anim_{batch_id}_preview.png"

    _save_animated_webp(frames, ANIMATED_STICKERS_DIR / webp_name, fps=fps)
    _save_animated_gif(frames, ANIMATED_STICKERS_DIR / gif_name, fps=fps)
    _save_frames_zip(frames, ANIMATED_STICKERS_DIR / zip_name)
    _save_contact_sheet(frames, ANIMATED_STICKERS_DIR / sheet_name)

    elapsed = round(time.time() - t0, 2)
    return {
        "batch_id": batch_id,
        "mode": "preset",
        "motion_preset": motion_preset,
        "model": f"motion-preset:{motion_preset}",
        "seed": 0,
        "prompt_used": f"Preset chuyển động: {motion_preset} (cường độ {k:.1f}x)",
        "raw_frames": num_frames,
        "total_frames": len(frames),
        "fps": round(fps, 1),
        "loop_mode": "seamless_cycle",
        "smooth_interp": False,
        "output_size": output_size,
        "elapsed_sec": elapsed,
        "qa": {
            "bad_frames_detected": [],
            "bad_frames_repaired": 0,
            "mean_frame_diff": round(mean_d, 2),
            "max_frame_diff": round(max_d, 2),
            "smoothness_score": round(smoothness, 1),
        },
        "files": {
            "webp": f"/outputs/animated_stickers/{webp_name}",
            "gif": f"/outputs/animated_stickers/{gif_name}",
            "frames_zip": f"/outputs/animated_stickers/{zip_name}",
            "contact_sheet": f"/outputs/animated_stickers/{sheet_name}",
        },
    }


def generate_animated_from_image_ai(
    image: Image.Image,
    prompt: str = "",
    model_key: str = "animatediff-lightning-8step",
    strength: float = 0.50,
    num_frames: int = 12,
    fps: float = 10.0,
    output_size: int = 512,
    loop_mode: str = "pingpong",
    smooth_interp: bool = True,
    remove_bg: bool = True,
    border_px: int = 12,
    sharpen: bool = True,
    enhance_prompt: bool = True,
    guidance_scale: Optional[float] = None,
    seed: Optional[int] = -1,
) -> dict:
    """Animate an uploaded static image using offline AnimateDiff-Lightning V2V/Img2Img."""
    t0 = time.time()
    if model_key not in ANIMATED_MODELS:
        raise ValueError(f"Model không hợp lệ: {model_key}")

    cfg = ANIMATED_MODELS[model_key]
    num_frames = max(8, min(20, num_frames))
    fps = max(4.0, min(24.0, fps))
    output_size = max(128, min(768, output_size))
    border_px = max(0, min(28, border_px))
    strength = max(0.30, min(0.85, strength))
    eff_guidance = guidance_scale if guidance_scale is not None else float(cfg["guidance_scale"])
    loop_mode = loop_mode if loop_mode in ("pingpong", "crossfade", "forward") else "pingpong"

    # Composite transparent PNG onto pure white background for clean V2V diffusion
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        init_rgb = bg.convert("RGB")
    else:
        init_rgb = image.convert("RGB")

    # Fit squarely inside 512x512 without squashing aspect ratio
    w, h = init_rgb.size
    side = max(w, h)
    sq = Image.new("RGB", (side, side), (255, 255, 255))
    sq.paste(init_rgb, ((side - w) // 2, (side - h) // 2))
    init_512 = sq.resize((512, 512), Image.Resampling.LANCZOS)

    # Seed gentle micro-motion across input frames so AnimateDiff has a motion cue
    init_video: list[Image.Image] = []
    init_arr = np.asarray(init_512, dtype=np.uint8)
    for i in range(num_frames):
        theta = 2.0 * math.pi * (i / float(num_frames))
        ang = 2.2 * math.sin(theta)
        dy = -4.0 * math.sin(theta)
        mat = cv2.getRotationMatrix2D((256.0, 320.0), ang, 1.0)
        mat[1, 2] += dy
        warped = cv2.warpAffine(
            init_arr,
            mat,
            (512, 512),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        init_video.append(Image.fromarray(warped, mode="RGB"))

    raw_prompt = (prompt or "gentle cute waving animation, blinking, smiling").strip()
    condensed, extra_neg = optimize_prompt_for_diffusion(raw_prompt, is_edit=True)
    final_prompt = condensed
    if enhance_prompt and "sticker" not in final_prompt.lower():
        final_prompt = final_prompt + ANIMATED_STYLE_SUFFIX
    neg_prompt = f"{ANIMATED_NEGATIVE_PROMPT}, {extra_neg}" if extra_neg else ANIMATED_NEGATIVE_PROMPT

    gen, used_seed = _make_generator(seed)
    pipe = model_manager.get_animated_v2v_pipeline(model_key)

    # Ensure enough effective denoising steps after strength scaling
    eff_steps = max(8, round(cfg["steps"] / max(0.35, strength)))
    eff_steps = min(eff_steps, 16)

    out = pipe(
        video=init_video,
        prompt=final_prompt,
        negative_prompt=neg_prompt,
        strength=strength,
        num_inference_steps=eff_steps,
        guidance_scale=eff_guidance,
        generator=gen,
    )
    raw_pil_frames: list[Image.Image] = out.frames[0]
    raw_np_frames = [_pil_to_rgb_np(im) for im in raw_pil_frames]

    qa_frames, qa_report = detect_and_repair_bad_frames(raw_np_frames)
    raw_rgba_frames = _remove_bg_raw_alpha(qa_frames, remove_bg=remove_bg)
    looped_rgba = apply_loop_mode(raw_rgba_frames, loop_mode=loop_mode)

    if smooth_interp:
        final_rgba_np = interpolate_rgba_frames_smooth(
            looped_rgba,
            closed_loop=(loop_mode != "forward"),
        )
        effective_fps = min(24.0, fps * 2.0) if fps <= 12.0 else fps
    else:
        final_rgba_np = looped_rgba
        effective_fps = fps

    rgba_frames = _stabilize_and_style_rgba(
        final_rgba_np,
        remove_bg=remove_bg,
        border_px=border_px,
        output_size=output_size,
        sharpen=sharpen,
    )

    batch_id = uuid.uuid4().hex[:10]
    webp_name = f"anim_{batch_id}.webp"
    gif_name = f"anim_{batch_id}.gif"
    zip_name = f"anim_{batch_id}_frames.zip"
    sheet_name = f"anim_{batch_id}_preview.png"

    _save_animated_webp(rgba_frames, ANIMATED_STICKERS_DIR / webp_name, fps=effective_fps)
    _save_animated_gif(rgba_frames, ANIMATED_STICKERS_DIR / gif_name, fps=effective_fps)
    _save_frames_zip(rgba_frames, ANIMATED_STICKERS_DIR / zip_name)
    _save_contact_sheet(rgba_frames, ANIMATED_STICKERS_DIR / sheet_name)

    elapsed = round(time.time() - t0, 2)
    return {
        "batch_id": batch_id,
        "mode": "ai_img2img",
        "model": model_key,
        "seed": used_seed,
        "prompt_used": final_prompt,
        "raw_frames": num_frames,
        "total_frames": len(rgba_frames),
        "fps": round(effective_fps, 1),
        "loop_mode": loop_mode,
        "smooth_interp": smooth_interp,
        "output_size": output_size,
        "elapsed_sec": elapsed,
        "qa": qa_report,
        "files": {
            "webp": f"/outputs/animated_stickers/{webp_name}",
            "gif": f"/outputs/animated_stickers/{gif_name}",
            "frames_zip": f"/outputs/animated_stickers/{zip_name}",
            "contact_sheet": f"/outputs/animated_stickers/{sheet_name}",
        },
    }
