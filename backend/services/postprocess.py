import io
from typing import Sequence, Tuple
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from rembg import remove, new_session

_REMBG_SESSION = None


def _get_rembg_session():
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        try:
            _REMBG_SESSION = new_session("isnet-general-use")
        except Exception:
            _REMBG_SESSION = new_session("u2net")
    return _REMBG_SESSION


def prepare_input_for_diffusion(img: Image.Image) -> Image.Image:
    """Composite transparent PNG onto pure white background for clean diffusion editing."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        return bg.convert("RGB")
    return img.convert("RGB")


def remove_background(img: Image.Image) -> Image.Image:
    """Remove background cleanly using rembg and crop-pad to square."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    out_bytes = remove(buf.getvalue(), session=_get_rembg_session())
    return Image.open(io.BytesIO(out_bytes)).convert("RGBA")


def add_sticker_border(img: Image.Image, border_px: int = 16, border_color: Tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Add a smooth die-cut white outline around a transparent RGBA sticker."""
    if border_px <= 0:
        return img.convert("RGBA")

    rgba = img.convert("RGBA")
    # Pad canvas so the border never gets clipped at the edges
    pad = border_px + 8
    w, h = rgba.size
    canvas = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    canvas.paste(rgba, (pad, pad), rgba)

    alpha = canvas.split()[3]
    # Odd kernel size for MaxFilter
    kernel = border_px * 2 + 1
    dilated = alpha.filter(ImageFilter.MaxFilter(kernel))
    # Slight blur + threshold-like contrast for smooth anti-aliased edge
    dilated = dilated.filter(ImageFilter.GaussianBlur(radius=1.5))

    border_layer = Image.new("RGBA", canvas.size, (*border_color, 255))
    border_layer.putalpha(dilated)

    # Composite original sticker on top of white border
    result = Image.alpha_composite(border_layer, canvas)
    # Trim excess transparent margin while keeping small padding
    bbox = result.getbbox()
    if bbox:
        result = result.crop(bbox)
        result = ImageOps.expand(result, border=8, fill=(0, 0, 0, 0))
    return result


def resize_and_sharpen(img: Image.Image, size: int, sharpen: bool = True) -> Image.Image:
    """Fit sticker squarely into size x size canvas with sharp Lanczos resampling."""
    rgba = img.convert("RGBA")
    w, h = rgba.size
    max_side = max(w, h)
    # Center on square canvas
    square = Image.new("RGBA", (max_side, max_side), (0, 0, 0, 0))
    square.paste(rgba, ((max_side - w) // 2, (max_side - h) // 2), rgba)

    resized = square.resize((size, size), Image.Resampling.LANCZOS)
    if sharpen:
        # Sharpen RGB channels only so alpha stays smooth
        r, g, b, a = resized.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(
            ImageFilter.UnsharpMask(radius=1.2, percent=115, threshold=2)
        )
        r2, g2, b2 = rgb.split()
        resized = Image.merge("RGBA", (r2, g2, b2, a))
    return resized


def postprocess_sticker(
    raw_img: Image.Image,
    remove_bg: bool = True,
    border_px: int = 16,
    sizes: Sequence[int] = (512, 1024),
    sharpen: bool = True,
) -> dict[int, Image.Image]:
    """Full sticker post-processing pipeline returning {size: PIL.Image}."""
    working = remove_background(raw_img) if remove_bg else raw_img.convert("RGBA")
    if border_px > 0 and remove_bg:
        working = add_sticker_border(working, border_px=border_px)

    outputs: dict[int, Image.Image] = {}
    for s in sorted(set(sizes)):
        outputs[int(s)] = resize_and_sharpen(working, int(s), sharpen=sharpen)
    return outputs
