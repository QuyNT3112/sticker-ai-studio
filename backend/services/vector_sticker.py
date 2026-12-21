import io
import time
import uuid
from typing import Sequence
from PIL import Image
import resvg_py  # type: ignore[import-not-found]

from backend.config import STICKERS_DIR
from backend.services.postprocess import add_sticker_border, resize_and_sharpen


def _detect_pose(p: str) -> str:
    p = p.lower()
    if any(k in p for k in ("swing", "rope", "đu dây", "giơ một tay", "raise one arm", "reaching upward", "treo")):
        return "swing"
    if any(k in p for k in ("wave", "vẫy tay", "chào", "hi", "hello")):
        return "wave"
    if any(k in p for k in ("jump", "nhảy", "vui", "happy", "cheer", "excited")):
        return "jump"
    if any(k in p for k in ("cry", "khóc", "sad", "buồn", "tear")):
        return "cry"
    if any(k in p for k in ("boba", "trà sữa", "milk tea", "cup", "drink")):
        return "boba"
    return "default"


def _gingerbread_svg(pose: str) -> str:
    tilt = "-12" if pose == "swing" else ("-6" if pose == "jump" else "0")
    left_arm = (
        '<path d="M 192 278 C 165 215, 172 135, 198 102 C 212 85, 236 96, 228 118 '
        'C 214 150, 214 215, 222 268 Z" fill="#D9823B" stroke="#2D1606" stroke-width="10" stroke-linejoin="round"/>'
        if pose == "swing"
        else '<path d="M 190 278 C 145 262, 128 292, 152 314 C 170 328, 192 312, 206 300 Z" '
        'fill="#D9823B" stroke="#2D1606" stroke-width="10" stroke-linejoin="round"/>'
    )
    right_arm = (
        '<path d="M 320 278 C 355 245, 388 220, 396 244 C 402 265, 372 292, 326 304 Z" '
        'fill="#D9823B" stroke="#2D1606" stroke-width="10" stroke-linejoin="round"/>'
        if pose in ("wave", "jump")
        else '<path d="M 318 282 C 355 302, 372 332, 350 348 C 330 360, 310 330, 304 306 Z" '
        'fill="#D9823B" stroke="#2D1606" stroke-width="10" stroke-linejoin="round"/>'
    )
    mouth = (
        '<path d="M 232 238 Q 256 218 280 238" fill="none" stroke="#2D1606" stroke-width="8" stroke-linecap="round"/>'
        if pose == "cry"
        else '<path d="M 228 222 Q 256 250 284 222" fill="none" stroke="#2D1606" stroke-width="8" stroke-linecap="round"/>'
    )
    tears = (
        '<ellipse cx="222" cy="222" rx="7" ry="14" fill="#60A5FA" stroke="#1D4ED8" stroke-width="3"/>'
        '<ellipse cx="290" cy="222" rx="7" ry="14" fill="#60A5FA" stroke="#1D4ED8" stroke-width="3"/>'
        if pose == "cry"
        else ""
    )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <g transform="rotate({tilt} 256 270)">
    <!-- Legs -->
    <path d="M 218 355 C 202 405, 185 442, 212 454 C 238 464, 248 422, 252 372 Z" fill="#D9823B" stroke="#2D1606" stroke-width="10" stroke-linejoin="round"/>
    <path d="M 294 355 C 310 405, 327 442, 300 454 C 274 464, 264 422, 260 372 Z" fill="#D9823B" stroke="#2D1606" stroke-width="10" stroke-linejoin="round"/>
    <!-- Arms -->
    {left_arm}
    {right_arm}
    <!-- Torso -->
    <rect x="204" y="256" width="104" height="122" rx="44" fill="#D9823B" stroke="#2D1606" stroke-width="10"/>
    <!-- Head -->
    <circle cx="256" cy="200" r="76" fill="#D9823B" stroke="#2D1606" stroke-width="10"/>
    <!-- Santa Hat -->
    <path d="M 184 166 C 192 98, 286 78, 336 132 C 350 148, 344 176, 328 176 C 282 142, 224 146, 184 166 Z" fill="#EF4444" stroke="#2D1606" stroke-width="9" stroke-linejoin="round"/>
    <rect x="176" y="150" width="160" height="28" rx="14" fill="#FFFFFF" stroke="#2D1606" stroke-width="8"/>
    <circle cx="344" cy="158" r="18" fill="#FFFFFF" stroke="#2D1606" stroke-width="8"/>
    <!-- Face -->
    <circle cx="226" cy="198" r="11" fill="#1F1209"/>
    <circle cx="222" cy="194" r="4" fill="#FFFFFF"/>
    <circle cx="286" cy="198" r="11" fill="#1F1209"/>
    <circle cx="282" cy="194" r="4" fill="#FFFFFF"/>
    <ellipse cx="206" cy="214" rx="12" ry="7" fill="#FB7185" opacity="0.75"/>
    <ellipse cx="306" cy="214" rx="12" ry="7" fill="#FB7185" opacity="0.75"/>
    {mouth}
    {tears}
    <!-- Green Bow Tie -->
    <polygon points="256,274 222,256 222,292" fill="#22C55E" stroke="#2D1606" stroke-width="7" stroke-linejoin="round"/>
    <polygon points="256,274 290,256 290,292" fill="#22C55E" stroke="#2D1606" stroke-width="7" stroke-linejoin="round"/>
    <circle cx="256" cy="274" r="10" fill="#16A34A" stroke="#2D1606" stroke-width="6"/>
    <!-- Buttons -->
    <circle cx="256" cy="312" r="11" fill="#EF4444" stroke="#2D1606" stroke-width="6"/>
    <circle cx="256" cy="346" r="11" fill="#EF4444" stroke="#2D1606" stroke-width="6"/>
  </g>
</svg>'''


def _cat_svg(pose: str) -> str:
    tilt = "-8" if pose in ("swing", "jump") else "0"
    wave_paw = (
        '<ellipse cx="348" cy="238" rx="22" ry="30" transform="rotate(24 348 238)" fill="#FFF7ED" stroke="#27272A" stroke-width="9"/>'
        if pose in ("wave", "jump", "swing")
        else '<ellipse cx="332" cy="310" rx="20" ry="26" fill="#FFF7ED" stroke="#27272A" stroke-width="9"/>'
    )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <g transform="rotate({tilt} 256 270)">
    <!-- Tail -->
    <path d="M 326 378 C 398 378, 412 308, 376 292" fill="none" stroke="#27272A" stroke-width="26" stroke-linecap="round"/>
    <path d="M 326 378 C 398 378, 412 308, 376 292" fill="none" stroke="#FDBA74" stroke-width="12" stroke-linecap="round"/>
    <!-- Body -->
    <ellipse cx="256" cy="336" rx="82" ry="88" fill="#FFF7ED" stroke="#27272A" stroke-width="10"/>
    <!-- Ears -->
    <polygon points="172,175 156,88 228,136" fill="#FFF7ED" stroke="#27272A" stroke-width="10" stroke-linejoin="round"/>
    <polygon points="340,175 356,88 284,136" fill="#FFF7ED" stroke="#27272A" stroke-width="10" stroke-linejoin="round"/>
    <polygon points="178,162 168,108 214,138" fill="#FDA4AF"/>
    <polygon points="334,162 344,108 298,138" fill="#FDA4AF"/>
    <!-- Head -->
    <ellipse cx="256" cy="204" rx="98" ry="84" fill="#FFF7ED" stroke="#27272A" stroke-width="10"/>
    <!-- Eyes & Blush -->
    <circle cx="218" cy="202" r="13" fill="#18181B"/>
    <circle cx="213" cy="197" r="4.5" fill="#FFFFFF"/>
    <circle cx="294" cy="202" r="13" fill="#18181B"/>
    <circle cx="289" cy="197" r="4.5" fill="#FFFFFF"/>
    <ellipse cx="192" cy="222" rx="15" ry="9" fill="#FDA4AF" opacity="0.8"/>
    <ellipse cx="320" cy="222" rx="15" ry="9" fill="#FDA4AF" opacity="0.8"/>
    <!-- Nose & Mouth -->
    <polygon points="256,216 247,206 265,206" fill="#FB7185"/>
    <path d="M 238 226 Q 247 238 256 224 Q 265 238 274 226" fill="none" stroke="#27272A" stroke-width="7" stroke-linecap="round"/>
    <!-- Paws -->
    <ellipse cx="182" cy="310" rx="20" ry="26" fill="#FFF7ED" stroke="#27272A" stroke-width="9"/>
    {wave_paw}
  </g>
</svg>'''


def _badge_svg(text: str) -> str:
    label = (text or "COOL!").strip()[:18].upper()
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#8B5CF6"/>
      <stop offset="100%" stop-color="#EC4899"/>
    </linearGradient>
  </defs>
  <path d="M 86 150 L 426 126 C 452 124, 466 144, 462 170 L 444 316 C 440 342, 422 356, 396 358 L 198 370 L 138 424 L 146 372 L 104 374 C 78 376, 62 356, 64 330 L 70 176 C 72 158, 78 152, 86 150 Z"
        fill="url(#bgGrad)" stroke="#1E1B4B" stroke-width="12" stroke-linejoin="round"/>
  <circle cx="420" cy="108" r="14" fill="#FACC15" stroke="#1E1B4B" stroke-width="6"/>
  <circle cx="96" cy="118" r="10" fill="#22D3EE" stroke="#1E1B4B" stroke-width="5"/>
  <text x="262" y="268" text-anchor="middle" font-family="Arial, sans-serif" font-weight="900" font-size="54" fill="#FFFFFF" stroke="#1E1B4B" stroke-width="6" paint-order="stroke">{label}</text>
</svg>'''


def generate_svg_from_prompt(prompt: str) -> str:
    """Generate clean 2D vector SVG sticker code from a Vietnamese or English prompt."""
    low = (prompt or "").lower()
    pose = _detect_pose(low)
    if any(k in low for k in ("bánh gừng", "gingerbread", "cookie", "noel", "santa")):
        return _gingerbread_svg(pose)
    if any(k in low for k in ("mèo", "cat", "kitten", "kitty", "neko")):
        return _cat_svg(pose)
    return _badge_svg(prompt)


def render_svg_sticker(
    svg_code: str,
    sizes: Sequence[int] = (512, 1024),
    border_px: int = 16,
    sharpen: bool = True,
    output_format: str = "png",
) -> dict:
    """Rasterize SVG 2D graphic code into sharp multi-size transparent stickers."""
    t0 = time.time()
    base_size = max(1024, max(sizes) if sizes else 1024)
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_code, width=base_size, height=base_size)
    raw_rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")

    working = add_sticker_border(raw_rgba, border_px=border_px) if border_px > 0 else raw_rgba

    batch_id = uuid.uuid4().hex[:10]
    ext = "webp" if output_format.lower() == "webp" else "png"
    files = []
    for s in sorted(set(sizes)):
        im = resize_and_sharpen(working, int(s), sharpen=sharpen)
        fname = f"sticker_{batch_id}_{s}x{s}.{ext}"
        fpath = STICKERS_DIR / fname
        if ext == "webp":
            im.save(fpath, format="WEBP", quality=95, lossless=True)
        else:
            im.save(fpath, format="PNG", optimize=True)
        files.append({"size": int(s), "filename": fname, "url": f"/outputs/stickers/{fname}"})

    return {
        "batch_id": batch_id,
        "elapsed_sec": round(time.time() - t0, 3),
        "svg_code": svg_code,
        "files": files,
    }
