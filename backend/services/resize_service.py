import io
import json
import re
import time
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, TypedDict

import numpy as np
from PIL import Image, ImageFilter, ImageSequence

from backend.config import RESIZED_DIR

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_FORMAT_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_]+)(?::([^{}]+))?\}")


def sanitize_filename_part(name: str, fallback: str = "sticker") -> str:
    """Remove characters illegal in Windows/ZIP filenames and strip whitespace/dots."""
    cleaned = _INVALID_FILENAME_CHARS.sub("_", name).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._ ")
    return cleaned or fallback


def format_output_filename(
    pattern: str,
    orig_stem: str,
    index: int,
    width: int,
    height: int,
    orig_w: int,
    orig_h: int,
    ext: str,
    used_names: set[str],
    date_str: Optional[str] = None,
) -> str:
    """Render a safe, unique output filename from a user pattern.

    Supported placeholders:
      {name}            Original filename without extension
      {n}, {n:02d}      Sequence index (1-based or custom start_index)
      {w}, {h}          Output width & height
      {orig_w},{orig_h} Original width & height
      {date}            YYYYMMDD
      {ext}             Extension without dot (gif / webp)
    """
    ext = ext.lower().lstrip(".") or "gif"
    pat = (pattern or "").strip() or "{name}_{w}x{h}"
    date_val = date_str or datetime.now().strftime("%Y%m%d")
    safe_orig = sanitize_filename_part(orig_stem, fallback=f"sticker_{index}")

    context = {
        "name": safe_orig,
        "n": index,
        "w": width,
        "h": height,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "date": date_val,
        "ext": ext,
    }

    has_ext_placeholder = "{ext}" in pat

    def _replace(match: re.Match) -> str:
        key = match.group(1)
        fmt = match.group(2)
        if key not in context:
            return match.group(0)
        val = context[key]
        if fmt:
            try:
                return format(val, fmt)
            except (ValueError, TypeError):
                return str(val)
        return str(val)

    rendered = _FORMAT_PLACEHOLDER_RE.sub(_replace, pat)
    # Strip trailing extension if user typed it literally (e.g. .gif / .webp)
    rendered = re.sub(r"\.(gif|webp)$", "", rendered, flags=re.IGNORECASE)
    if has_ext_placeholder and rendered.lower().endswith(f"_{ext}"):
        pass
    safe_stem = sanitize_filename_part(rendered, fallback=f"sticker_{index}")

    candidate = f"{safe_stem}.{ext}"
    counter = 2
    while candidate.lower() in used_names:
        candidate = f"{safe_stem}_{counter}.{ext}"
        counter += 1
    used_names.add(candidate.lower())
    return candidate


class _ExtractedAnimation(TypedDict):
    format: str
    orig_w: int
    orig_h: int
    loop: int
    frames: list[Image.Image]
    durations: list[int]
    has_alpha: bool


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or isinstance(value, bool):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _extract_animated_frames(raw_bytes: bytes) -> _ExtractedAnimation:
    """Extract every composited RGBA frame + timing & metadata from GIF or WebP."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        fmt = (im.format or "GIF").upper()
        if fmt not in ("GIF", "WEBP"):
            raise ValueError(f"Định dạng không hỗ trợ: {fmt}. Chỉ hỗ trợ GIF hoặc WebP.")

        orig_w, orig_h = im.size
        loop = _as_int(im.info.get("loop"), 0)
        n_frames = _as_int(getattr(im, "n_frames", 1), 1)
        default_duration = _as_int(im.info.get("duration"), 100)

        frames: list[Image.Image] = []
        durations: list[int] = []
        has_alpha = False

        if fmt == "GIF" and n_frames > 1:
            # Properly composite partial/delta GIF frames honoring disposal methods
            canvas = Image.new("RGBA", (orig_w, orig_h), (0, 0, 0, 0))
            prev_canvas: Optional[Image.Image] = None

            for frame in ImageSequence.Iterator(im):
                duration = max(20, _as_int(frame.info.get("duration"), default_duration))
                disposal = _as_int(
                    getattr(frame, "disposal_method", None),
                    _as_int(frame.info.get("disposal"), 0),
                )

                if disposal == 3:
                    prev_canvas = canvas.copy()

                tile_rgba = frame.convert("RGBA")
                alpha_arr = np.asarray(tile_rgba.split()[3], dtype=np.uint8)
                if not has_alpha and bool(np.any(alpha_arr < 250)):
                    has_alpha = True

                if tile_rgba.size == (orig_w, orig_h):
                    composed = Image.alpha_composite(canvas, tile_rgba)
                else:
                    tiles: Any = getattr(frame, "tile", None)
                    bbox = (
                        tiles[0][1]
                        if tiles
                        else (0, 0, tile_rgba.width, tile_rgba.height)
                    )
                    composed = canvas.copy()
                    composed.paste(tile_rgba, (int(bbox[0]), int(bbox[1])), tile_rgba)

                frames.append(composed)
                durations.append(duration)

                if disposal == 2:
                    canvas = Image.new("RGBA", (orig_w, orig_h), (0, 0, 0, 0))
                elif disposal == 3 and prev_canvas is not None:
                    canvas = prev_canvas
                else:
                    canvas = composed
        else:
            for frame in ImageSequence.Iterator(im):
                duration = max(20, _as_int(frame.info.get("duration"), default_duration))
                rgba = frame.convert("RGBA")
                if rgba.size != (orig_w, orig_h):
                    canvas = Image.new("RGBA", (orig_w, orig_h), (0, 0, 0, 0))
                    canvas.paste(rgba, (0, 0), rgba)
                    rgba = canvas
                alpha_arr = np.asarray(rgba.split()[3], dtype=np.uint8)
                if not has_alpha and bool(np.any(alpha_arr < 250)):
                    has_alpha = True
                frames.append(rgba)
                durations.append(duration)

        if not frames:
            raise ValueError("Không thể đọc frame nào từ file ảnh.")

        if not has_alpha:
            alpha_arr = np.asarray(frames[0].split()[3], dtype=np.uint8)
            has_alpha = bool(np.any(alpha_arr < 250))

        return {
            "format": fmt.lower(),
            "orig_w": orig_w,
            "orig_h": orig_h,
            "loop": loop,
            "frames": frames,
            "durations": durations,
            "has_alpha": has_alpha,
        }


def compute_target_size(
    orig_w: int,
    orig_h: int,
    target_w: int,
    target_h: int,
    fit_mode: str,
) -> tuple[int, int]:
    """Return final output (width, height) based on fit_mode."""
    if fit_mode == "fit_width":
        scale = target_w / float(max(1, orig_w))
        return max(1, target_w), max(1, round(orig_h * scale))
    if fit_mode == "fit_height":
        scale = target_h / float(max(1, orig_h))
        return max(1, round(orig_w * scale)), max(1, target_h)
    return max(1, target_w), max(1, target_h)


def _resize_frame(
    frame: Image.Image,
    target_w: int,
    target_h: int,
    fit_mode: str = "contain",
    sharpen: bool = False,
) -> Image.Image:
    orig_w, orig_h = frame.size

    if fit_mode == "stretch" or fit_mode == "fit_width" or fit_mode == "fit_height":
        out_w, out_h = compute_target_size(orig_w, orig_h, target_w, target_h, fit_mode)
        resized = frame.resize((out_w, out_h), Image.Resampling.LANCZOS)
    elif fit_mode == "cover":
        scale = max(target_w / float(max(1, orig_w)), target_h / float(max(1, orig_h)))
        new_w = max(target_w, round(orig_w * scale))
        new_h = max(target_h, round(orig_h * scale))
        scaled = frame.resize((new_w, new_h), Image.Resampling.LANCZOS)
        left = max(0, (new_w - target_w) // 2)
        top = max(0, (new_h - target_h) // 2)
        resized = scaled.crop((left, top, left + target_w, top + target_h))
    else:
        # "contain" (default): keep aspect ratio, center on transparent canvas
        scale = min(target_w / float(max(1, orig_w)), target_h / float(max(1, orig_h)))
        new_w = max(1, round(orig_w * scale))
        new_h = max(1, round(orig_h * scale))
        scaled = frame.resize((new_w, new_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
        x = (target_w - new_w) // 2
        y = (target_h - new_h) // 2
        canvas.paste(scaled, (x, y), scaled)
        resized = canvas

    if sharpen:
        r, g, b, a = resized.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(
            ImageFilter.UnsharpMask(radius=0.8, percent=105, threshold=2)
        )
        r2, g2, b2 = rgb.split()
        resized = Image.merge("RGBA", (r2, g2, b2, a))

    return resized


def _save_gif(
    frames: list[Image.Image],
    durations: list[int],
    loop: int,
    has_alpha: bool,
    path: Path,
) -> None:
    dur: int | list[int] = durations[0] if len(frames) == 1 else durations

    if has_alpha:
        gif_frames: list[Image.Image] = []
        for im in frames:
            rgba = im.convert("RGBA")
            alpha = rgba.split()[3]
            rgb = rgba.convert("RGB")
            quant = rgb.quantize(
                colors=255,
                method=Image.Quantize.FASTOCTREE,
                dither=Image.Dither.NONE,
            )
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
            duration=dur,
            loop=loop,
            disposal=2,
            transparency=255,
            optimize=False,
        )
    else:
        gif_frames = [
            im.convert("RGB").quantize(colors=256, method=Image.Quantize.FASTOCTREE)
            for im in frames
        ]
        gif_frames[0].save(
            path,
            format="GIF",
            save_all=True,
            append_images=gif_frames[1:],
            duration=dur,
            loop=loop,
            disposal=2,
            optimize=True,
        )


def _save_webp(
    frames: list[Image.Image],
    durations: list[int],
    loop: int,
    quality: int,
    path: Path,
) -> None:
    dur: int | list[int] = durations[0] if len(frames) == 1 else durations
    frames[0].save(
        path,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=dur,
        loop=loop,
        quality=max(10, min(100, quality)),
        method=4,
        background=(0, 0, 0, 0),
    )


def batch_resize_animated(
    files: list[tuple[str, bytes]],
    width: int = 240,
    height: int = 240,
    fit_mode: str = "contain",
    output_format: str = "keep",
    rename_pattern: str = "{name}_{w}x{h}",
    start_index: int = 1,
    webp_quality: int = 90,
    sharpen: bool = False,
    zip_name: str = "",
) -> dict[str, Any]:
    """Resize multiple animated GIF / WebP files preserving full animation & timing,
    rename according to pattern, and package into a downloadable ZIP.
    """
    if not files:
        raise ValueError("Vui lòng chọn ít nhất 1 file GIF hoặc WebP.")

    t0 = time.time()
    width = max(16, min(2048, int(width)))
    height = max(16, min(2048, int(height)))
    fit_mode = fit_mode if fit_mode in ("contain", "cover", "stretch", "fit_width", "fit_height") else "contain"
    output_format = output_format if output_format in ("keep", "gif", "webp") else "keep"
    start_index = int(start_index)
    webp_quality = max(10, min(100, int(webp_quality)))

    batch_id = uuid.uuid4().hex[:10]
    batch_dir = RESIZED_DIR / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    date_str = datetime.now().strftime("%Y%m%d")
    used_names: set[str] = set()
    results: list[dict] = []
    errors: list[dict] = []
    output_paths: list[Path] = []

    for offset, (orig_filename, raw_bytes) in enumerate(files):
        seq_idx = start_index + offset
        orig_stem = Path(orig_filename or f"sticker_{seq_idx}").stem
        try:
            meta = _extract_animated_frames(raw_bytes)
            orig_w, orig_h = meta["orig_w"], meta["orig_h"]
            orig_fmt = meta["format"]
            frames = meta["frames"]
            durations = meta["durations"]
            loop = meta["loop"]
            has_alpha = meta["has_alpha"]

            out_ext = orig_fmt if output_format == "keep" else output_format
            out_w, out_h = compute_target_size(orig_w, orig_h, width, height, fit_mode)

            # Check if contain adds transparent padding around the image
            if fit_mode == "contain":
                scale = min(width / float(max(1, orig_w)), height / float(max(1, orig_h)))
                scaled_w = round(orig_w * scale)
                scaled_h = round(orig_h * scale)
                if scaled_w < width or scaled_h < height:
                    has_alpha = True

            resized_frames = [
                _resize_frame(f, width, height, fit_mode=fit_mode, sharpen=sharpen)
                for f in frames
            ]

            new_filename = format_output_filename(
                pattern=rename_pattern,
                orig_stem=orig_stem,
                index=seq_idx,
                width=out_w,
                height=out_h,
                orig_w=orig_w,
                orig_h=orig_h,
                ext=out_ext,
                used_names=used_names,
                date_str=date_str,
            )

            out_path = batch_dir / new_filename
            if out_ext == "webp":
                _save_webp(resized_frames, durations, loop, webp_quality, out_path)
            else:
                _save_gif(resized_frames, durations, loop, has_alpha, out_path)

            out_size_bytes = out_path.stat().st_size
            output_paths.append(out_path)

            results.append(
                {
                    "orig_filename": orig_filename,
                    "new_filename": new_filename,
                    "url": f"/outputs/resized/{batch_id}/{new_filename}",
                    "format": out_ext,
                    "orig_w": orig_w,
                    "orig_h": orig_h,
                    "width": out_w,
                    "height": out_h,
                    "n_frames": len(resized_frames),
                    "total_duration_ms": sum(durations),
                    "loop": loop,
                    "orig_bytes": len(raw_bytes),
                    "size_bytes": out_size_bytes,
                }
            )
        except Exception as exc:
            errors.append({"filename": orig_filename, "error": str(exc)})

    if not results:
        raise ValueError(
            "Không xử lý được file nào: "
            + "; ".join(f"{e['filename']}: {e['error']}" for e in errors)
        )

    clean_zip_stem = sanitize_filename_part(
        re.sub(r"\.zip$", "", (zip_name or "").strip(), flags=re.IGNORECASE),
        fallback=f"stickers_resized_{batch_id}",
    )
    zip_filename = f"{clean_zip_stem}.zip"

    manifest = {
        "batch_id": batch_id,
        "zip_filename": zip_filename,
        "files": [r["new_filename"] for r in results],
    }
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    # Also write the zip on disk for quick download & streaming
    zip_path = batch_dir / zip_filename
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for r in results:
            fpath = batch_dir / r["new_filename"]
            if fpath.exists():
                zf.write(fpath, arcname=r["new_filename"])

    elapsed = round(time.time() - t0, 2)
    return {
        "batch_id": batch_id,
        "elapsed_sec": elapsed,
        "total_input": len(files),
        "success_count": len(results),
        "error_count": len(errors),
        "errors": errors,
        "zip_filename": zip_filename,
        "zip_url": f"/api/resize/download-zip/{batch_id}",
        "results": results,
        "_output_paths": output_paths,
    }
