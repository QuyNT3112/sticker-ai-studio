import math
import random
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageFilter

AURA_PALETTES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    # name -> (outer_rgb, mid_rgb, core_rgb)
    "gold": ((255, 145, 0), (255, 222, 35), (255, 253, 225)),
    "blue": ((0, 105, 255), (0, 225, 255), (235, 253, 255)),
    "purple": ((125, 20, 255), (205, 95, 255), (248, 228, 255)),
    "red": ((215, 15, 15), (255, 85, 40), (255, 228, 210)),
    "green": ((10, 185, 45), (90, 255, 85), (235, 255, 225)),
    "silver": ((110, 165, 255), (205, 230, 255), (255, 255, 255)),
}


def _resolve_palette(color: str) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    return AURA_PALETTES.get((color or "gold").strip().lower(), AURA_PALETTES["gold"])


def _extract_contour_points(alpha_u8: np.ndarray, max_points: int = 120) -> list[tuple[float, float]]:
    """Sample ordered points along the character's outer silhouette contour."""
    mask = (alpha_u8 > 50).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        h, w = alpha_u8.shape
        cx, cy = w * 0.5, h * 0.5
        rx, ry = w * 0.25, h * 0.3
        return [
            (cx + rx * math.cos(2.0 * math.pi * i / 32.0), cy + ry * math.sin(2.0 * math.pi * i / 32.0))
            for i in range(32)
        ]

    largest = max(contours, key=cv2.contourArea)
    pts = largest.reshape(-1, 2)
    step = max(1, len(pts) // max_points)
    sampled = pts[::step]
    return [(float(p[0]), float(p[1])) for p in sampled]


def _midpoint_bolt(
    p0: tuple[float, float],
    p1: tuple[float, float],
    rng: random.Random,
    jaggedness: float = 0.22,
    depth: int = 4,
) -> list[tuple[float, float]]:
    """Generate a jagged lightning polyline between p0 and p1 via midpoint displacement."""
    points = [p0, p1]
    dx0 = p1[0] - p0[0]
    dy0 = p1[1] - p0[1]
    length = max(1.0, math.hypot(dx0, dy0))
    disp = length * jaggedness

    for _ in range(depth):
        new_pts: list[tuple[float, float]] = [points[0]]
        for i in range(len(points) - 1):
            ax, ay = points[i]
            bx, by = points[i + 1]
            mx = (ax + bx) * 0.5
            my = (ay + by) * 0.5
            seg_dx = bx - ax
            seg_dy = by - ay
            seg_len = max(1e-3, math.hypot(seg_dx, seg_dy))
            nx = -seg_dy / seg_len
            ny = seg_dx / seg_len
            offset = rng.uniform(-disp, disp)
            new_pts.append((mx + nx * offset, my + ny * offset))
            new_pts.append((bx, by))
        points = new_pts
        disp *= 0.52
    return points


def _stamp_polyline(
    glow_layer: np.ndarray,
    core_layer: np.ndarray,
    pts: list[tuple[float, float]],
    glow_thickness: int,
    core_thickness: int,
) -> None:
    if len(pts) < 2:
        return
    arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(glow_layer, [arr], isClosed=False, color=255, thickness=max(1, glow_thickness), lineType=cv2.LINE_AA)
    cv2.polylines(core_layer, [arr], isClosed=False, color=255, thickness=max(1, core_thickness), lineType=cv2.LINE_AA)


def _draw_bolt_with_branch(
    glow_layer: np.ndarray,
    core_layer: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    rng: random.Random,
    base_thick: int,
    jaggedness: float = 0.24,
    branch_prob: float = 0.55,
) -> None:
    main_pts = _midpoint_bolt(p0, p1, rng, jaggedness=jaggedness, depth=4)
    _stamp_polyline(glow_layer, core_layer, main_pts, base_thick + 3, max(1, base_thick))

    if len(main_pts) > 6 and rng.random() < branch_prob:
        idx = rng.randint(len(main_pts) // 4, (len(main_pts) * 3) // 4)
        bx0, by0 = main_pts[idx]
        angle = rng.uniform(0.0, 2.0 * math.pi)
        blen = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * rng.uniform(0.28, 0.52)
        bx1 = bx0 + math.cos(angle) * blen
        by1 = by0 + math.sin(angle) * blen
        b_pts = _midpoint_bolt((bx0, by0), (bx1, by1), rng, jaggedness=0.28, depth=3)
        _stamp_polyline(glow_layer, core_layer, b_pts, max(2, base_thick + 1), max(1, base_thick - 1))


def _colorize_intensity_layer(
    intensity_f: np.ndarray,
    outer_rgb: tuple[int, int, int],
    mid_rgb: tuple[int, int, int],
    core_rgb: tuple[int, int, int],
    alpha_scale: float = 1.0,
) -> np.ndarray:
    """Convert a [0..1] energy intensity mask into a vibrant RGBA uint8 image."""
    v = np.clip(intensity_f, 0.0, 1.0)
    # 3-stop color ramp: 0..0.45 outer -> mid, 0.45..1.0 mid -> core
    t1 = np.clip(v / 0.45, 0.0, 1.0)
    t2 = np.clip((v - 0.45) / 0.55, 0.0, 1.0)

    out_c = np.zeros((*v.shape, 3), dtype=np.float32)
    for ch in range(3):
        c_low = outer_rgb[ch] * (1.0 - t1) + mid_rgb[ch] * t1
        out_c[..., ch] = c_low * (1.0 - t2) + core_rgb[ch] * t2

    # Boost alpha slightly so energy reads vividly on both WebP and thresholded GIF
    alpha = np.clip((v ** 0.72) * 255.0 * alpha_scale, 0.0, 255.0)
    rgba = np.dstack([np.clip(out_c, 0.0, 255.0), alpha]).astype(np.uint8)
    return rgba


def _composite_rgba(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """Standard Porter-Duff src-over RGBA compositing (uint8)."""
    sa = src[..., 3:4].astype(np.float32) / 255.0
    da = dst[..., 3:4].astype(np.float32) / 255.0
    out_a = sa + da * (1.0 - sa)
    safe_a = np.where(out_a > 1e-5, out_a, 1.0)
    out_rgb = (
        src[..., :3].astype(np.float32) * sa
        + dst[..., :3].astype(np.float32) * da * (1.0 - sa)
    ) / safe_a
    return np.dstack([np.clip(out_rgb, 0, 255), np.clip(out_a * 255.0, 0, 255)]).astype(np.uint8)


def _additive_rgba(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """Bright additive glow blend for front sparks & energy arcs over a transparent canvas."""
    sa = src[..., 3:4].astype(np.float32) / 255.0
    da = dst[..., 3:4].astype(np.float32) / 255.0
    out_rgb = np.clip(dst[..., :3].astype(np.float32) + src[..., :3].astype(np.float32) * sa, 0, 255)
    out_a = np.clip((da + sa - da * sa) * 255.0, 0, 255)
    return np.dstack([out_rgb, out_a]).astype(np.uint8)


def _apply_micro_shift(rgba: np.ndarray, dx: float, dy: float, scale: float = 1.0) -> np.ndarray:
    h, w = rgba.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    tx = (cx + dx) - scale * cx
    ty = (cy + dy) - scale * cy
    mat = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
    return cv2.warpAffine(
        rgba,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def _build_silhouette_glow(
    alpha_u8: np.ndarray,
    dilate_px: int,
    blur_sigma: float,
) -> np.ndarray:
    ksize = max(3, dilate_px * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilated = cv2.dilate(alpha_u8, kernel, iterations=1)
    blurred = cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    return np.clip(blurred, 0.0, 1.0)


def _render_saiyan_frame(
    subject_rgba: np.ndarray,
    contour_pts: list[tuple[float, float]],
    bbox: tuple[int, int, int, int],
    frame_idx: int,
    num_frames: int,
    palette: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    intensity: float,
    sharpen: bool,
) -> Image.Image:
    h, w = subject_rgba.shape[:2]
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) * 0.5
    char_w = max(32.0, float(x1 - x0))
    char_h = max(32.0, float(y1 - y0))

    theta = 2.0 * math.pi * (frame_idx / float(num_frames))
    pulse = 0.5 + 0.5 * math.sin(theta * 2.0)

    outer_rgb, mid_rgb, core_rgb = palette
    alpha_u8 = subject_rgba[..., 3]

    # 1. Contour-hugging glowing base aura
    dilate_px = max(6, round(w * 0.028 * (0.85 + 0.25 * intensity)))
    sigma = max(6.0, w * 0.032)
    glow_base = _build_silhouette_glow(alpha_u8, dilate_px, sigma) * (0.78 + 0.22 * pulse)

    # 2. Upward Dragon Ball Ki Flame tongues behind the character
    flame_mask = np.zeros((h, w), dtype=np.float32)
    flame_core = np.zeros((h, w), dtype=np.float32)

    num_flames = 14
    for j in range(num_flames):
        # Evenly spread around character width with subtle phase wave
        t = (j + 0.5) / float(num_flames)
        phase = theta + j * 1.73
        wave_h = 0.5 + 0.5 * math.sin(phase)
        wave_x = math.sin(phase * 1.5 + j)

        base_x = x0 + (t - 0.06) * (char_w * 1.12) + wave_x * (char_w * 0.04)
        base_y = y1 - char_h * (0.04 + 0.16 * abs(t - 0.5) * 2.0)
        peak_h = char_h * (0.78 + 0.36 * wave_h * intensity)
        # Center tongues taller like Super Saiyan flame crown
        center_boost = 1.0 - abs(t - 0.5) * 0.55
        peak_h *= (0.78 + 0.42 * center_boost)
        tip_x = base_x + (base_x - cx) * (0.14 + 0.08 * wave_x)
        tip_y = max(4.0, base_y - peak_h)

        half_w = char_w * (0.095 + 0.045 * wave_h) * (0.8 + 0.25 * intensity)
        mid_y = base_y - peak_h * 0.48
        mid_sway = math.sin(phase * 2.0) * half_w * 0.42

        poly = np.array(
            [
                [base_x - half_w, base_y],
                [base_x - half_w * 0.85 + mid_sway, mid_y],
                [tip_x, tip_y],
                [base_x + half_w * 0.85 + mid_sway, mid_y],
                [base_x + half_w, base_y],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(flame_mask, [poly], 0.85 + 0.15 * wave_h)

        inner_poly = np.array(
            [
                [base_x - half_w * 0.48, base_y],
                [base_x - half_w * 0.38 + mid_sway * 0.6, base_y - peak_h * 0.42],
                [tip_x, max(6.0, base_y - peak_h * 0.78)],
                [base_x + half_w * 0.38 + mid_sway * 0.6, base_y - peak_h * 0.42],
                [base_x + half_w * 0.48, base_y],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(flame_core, [inner_poly], 0.92)

    flame_soft = cv2.GaussianBlur(flame_mask, (0, 0), sigmaX=max(4.0, w * 0.016), sigmaY=max(6.0, w * 0.022))
    core_soft = cv2.GaussianBlur(flame_core, (0, 0), sigmaX=max(2.5, w * 0.010), sigmaY=max(4.0, w * 0.014))

    back_energy = np.clip(glow_base * 0.92 + flame_soft * 0.72 + core_soft * 0.55, 0.0, 1.0)
    # Apply subtle vertical flicker waves for Dragon Ball anime energy texture
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    flicker = 0.86 + 0.14 * np.sin((yy * 18.0 - theta * 2.0) * math.pi * 0.5)
    back_energy = np.clip(back_energy * flicker, 0.0, 1.0)

    back_rgba = _colorize_intensity_layer(back_energy, outer_rgb, mid_rgb, core_rgb, alpha_scale=1.0)

    # 3. Subtle foreground ki wisps + rising sparks + SSJ2 electric crackle
    front_glow = np.zeros((h, w), dtype=np.uint8)
    front_core = np.zeros((h, w), dtype=np.uint8)

    # 18 rising energy particles with seamless vertical wrap
    rng_static = random.Random(42)
    for _ in range(18):
        px_norm = rng_static.uniform(-0.56, 0.56)
        phase_off = rng_static.uniform(0.0, 1.0)
        radius = max(1, round(w * rng_static.uniform(0.005, 0.011)))
        life = ((frame_idx / float(num_frames)) + phase_off) % 1.0
        px = int(cx + px_norm * char_w * 1.15)
        py = int(y1 - life * (char_h * 1.18))
        fade = math.sin(life * math.pi)
        if 2 <= px < w - 2 and 2 <= py < h - 2 and fade > 0.15:
            val = int(255 * fade)
            cv2.circle(front_glow, (px, py), radius + 2, val, -1, lineType=cv2.LINE_AA)
            cv2.circle(front_core, (px, py), max(1, radius), val, -1, lineType=cv2.LINE_AA)

    # Small SSJ2-style electric arcs around the outer silhouette
    rng_arc = random.Random(1000 + frame_idx * 37)
    num_arcs = 2 if intensity < 1.1 else 3
    n_pts = len(contour_pts)
    if n_pts >= 8:
        for _ in range(num_arcs):
            i0 = rng_arc.randrange(n_pts)
            span = rng_arc.randint(max(2, n_pts // 14), max(4, n_pts // 7))
            i1 = (i0 + span) % n_pts
            p0 = contour_pts[i0]
            p1 = contour_pts[i1]
            # Push arc slightly outward from center
            ox0 = p0[0] + (p0[0] - cx) * 0.12
            oy0 = p0[1] + (p0[1] - (y0 + y1) * 0.5) * 0.10
            ox1 = p1[0] + (p1[0] - cx) * 0.12
            oy1 = p1[1] + (p1[1] - (y0 + y1) * 0.5) * 0.10
            _draw_bolt_with_branch(
                front_glow,
                front_core,
                (ox0, oy0),
                (ox1, oy1),
                rng_arc,
                base_thick=max(1, round(w * 0.004)),
                jaggedness=0.25,
                branch_prob=0.45,
            )

    fg_energy = np.clip(
        cv2.GaussianBlur(front_glow.astype(np.float32) / 255.0, (0, 0), sigmaX=max(2.0, w * 0.008)) * 0.85
        + (front_core.astype(np.float32) / 255.0) * 1.0,
        0.0,
        1.0,
    )
    fg_rgba = _colorize_intensity_layer(fg_energy, outer_rgb, mid_rgb, core_rgb, alpha_scale=0.95)

    # Subtle power-up float + micro tremor
    dy = -h * 0.018 * intensity * math.sin(theta)
    dx = math.sin(theta * 6.0) * w * 0.003 * intensity
    scale = 1.0 + 0.016 * intensity * (0.5 - 0.5 * math.cos(theta * 2.0))
    shifted_subject = _apply_micro_shift(subject_rgba, dx=dx, dy=dy, scale=scale)

    combined = _composite_rgba(back_rgba, shifted_subject)
    combined = _additive_rgba(combined, fg_rgba)

    out_im = Image.fromarray(combined, mode="RGBA")
    if sharpen:
        r, g, b, a = out_im.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.7, percent=104, threshold=2))
        r2, g2, b2 = rgb.split()
        out_im = Image.merge("RGBA", (r2, g2, b2, a))
    return out_im


def _render_electric_frame(
    subject_rgba: np.ndarray,
    contour_pts: list[tuple[float, float]],
    bbox: tuple[int, int, int, int],
    frame_idx: int,
    num_frames: int,
    palette: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    intensity: float,
    sharpen: bool,
) -> Image.Image:
    h, w = subject_rgba.shape[:2]
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5

    theta = 2.0 * math.pi * (frame_idx / float(num_frames))
    pulse = 0.5 + 0.5 * math.sin(theta * 3.0)
    outer_rgb, mid_rgb, core_rgb = palette
    alpha_u8 = subject_rgba[..., 3]

    # 1. Tight electric contour halo
    dilate_px = max(5, round(w * 0.020 * (0.85 + 0.2 * intensity)))
    sigma = max(5.0, w * 0.026)
    glow_base = _build_silhouette_glow(alpha_u8, dilate_px, sigma) * (0.68 + 0.30 * pulse)

    back_glow = np.zeros((h, w), dtype=np.uint8)
    back_core = np.zeros((h, w), dtype=np.uint8)
    front_glow = np.zeros((h, w), dtype=np.uint8)
    front_core = np.zeros((h, w), dtype=np.uint8)

    rng = random.Random(2026 + frame_idx * 97)
    n_pts = len(contour_pts)
    thick = max(2, round(w * 0.006 * (0.85 + 0.2 * intensity)))

    # 2. Back crackling lightning bolts jumping around the character silhouette
    if n_pts >= 6:
        num_back_bolts = max(4, round(6 * (0.75 + 0.25 * intensity)))
        for _ in range(num_back_bolts):
            i0 = rng.randrange(n_pts)
            span = rng.randint(max(3, n_pts // 10), max(6, n_pts // 4))
            i1 = (i0 + span) % n_pts
            p0 = contour_pts[i0]
            p1 = contour_pts[i1]
            # Push outward slightly so bolts frame the character clearly
            push = rng.uniform(0.10, 0.28)
            op0 = (p0[0] + (p0[0] - cx) * push, p0[1] + (p0[1] - cy) * push)
            op1 = (p1[0] + (p1[0] - cx) * push, p1[1] + (p1[1] - cy) * push)
            _draw_bolt_with_branch(
                back_glow,
                back_core,
                op0,
                op1,
                rng,
                base_thick=thick,
                jaggedness=0.28,
                branch_prob=0.65,
            )

        # 3. 2 thinner sharp bolts crossing slightly in front to wrap the character
        for _ in range(2):
            i0 = rng.randrange(n_pts)
            span = rng.randint(max(2, n_pts // 12), max(5, n_pts // 6))
            i1 = (i0 + span) % n_pts
            _draw_bolt_with_branch(
                front_glow,
                front_core,
                contour_pts[i0],
                contour_pts[i1],
                rng,
                base_thick=max(1, thick - 1),
                jaggedness=0.26,
                branch_prob=0.40,
            )

        # 4. Crisp electric static sparks
        for _ in range(14):
            pt = contour_pts[rng.randrange(n_pts)]
            dist = rng.uniform(1.06, 1.32)
            sx = int(cx + (pt[0] - cx) * dist)
            sy = int(cy + (pt[1] - cy) * dist)
            rad = max(1, round(w * rng.uniform(0.004, 0.008)))
            if 2 <= sx < w - 2 and 2 <= sy < h - 2:
                cv2.circle(front_glow, (sx, sy), rad + 2, 255, -1, lineType=cv2.LINE_AA)
                cv2.circle(front_core, (sx, sy), rad, 255, -1, lineType=cv2.LINE_AA)

    back_energy = np.clip(
        glow_base * 0.80
        + cv2.GaussianBlur(back_glow.astype(np.float32) / 255.0, (0, 0), sigmaX=max(2.5, w * 0.011)) * 0.95
        + (back_core.astype(np.float32) / 255.0),
        0.0,
        1.0,
    )
    fg_energy = np.clip(
        cv2.GaussianBlur(front_glow.astype(np.float32) / 255.0, (0, 0), sigmaX=max(2.0, w * 0.008)) * 0.85
        + (front_core.astype(np.float32) / 255.0),
        0.0,
        1.0,
    )

    back_rgba = _colorize_intensity_layer(back_energy, outer_rgb, mid_rgb, core_rgb, alpha_scale=1.0)
    fg_rgba = _colorize_intensity_layer(fg_energy, outer_rgb, mid_rgb, core_rgb, alpha_scale=0.95)

    # Tiny energetic vibration
    dx = math.sin(theta * 5.0) * w * 0.0045 * intensity
    dy = math.cos(theta * 7.0) * h * 0.0035 * intensity
    shifted_subject = _apply_micro_shift(subject_rgba, dx=dx, dy=dy, scale=1.0)

    combined = _composite_rgba(back_rgba, shifted_subject)
    combined = _additive_rgba(combined, fg_rgba)

    out_im = Image.fromarray(combined, mode="RGBA")
    if sharpen:
        r, g, b, a = out_im.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.7, percent=104, threshold=2))
        r2, g2, b2 = rgb.split()
        out_im = Image.merge("RGBA", (r2, g2, b2, a))
    return out_im


def _render_sphere_frame(
    subject_rgba: np.ndarray,
    bbox: tuple[int, int, int, int],
    frame_idx: int,
    num_frames: int,
    palette: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    intensity: float,
    sharpen: bool,
) -> Image.Image:
    h, w = subject_rgba.shape[:2]
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    char_w = max(32.0, float(x1 - x0))
    char_h = max(32.0, float(y1 - y0))

    theta = 2.0 * math.pi * (frame_idx / float(num_frames))
    pulse = 0.5 + 0.5 * math.sin(theta * 2.0)
    outer_rgb, mid_rgb, core_rgb = palette

    # Sphere radius comfortably enclosing character while staying inside canvas
    base_r = max(char_w, char_h) * 0.56
    max_r = min(cx, cy, w - cx, h - cy) - 6.0
    radius = max(24.0, min(base_r, max_r)) * (0.97 + 0.04 * intensity * pulse)

    yy, xx = np.ogrid[:h, :w]
    dx_g = xx.astype(np.float32) - cx
    dy_g = yy.astype(np.float32) - cy
    dist = np.sqrt(dx_g * dx_g + dy_g * dy_g)
    r_norm = dist / max(1.0, radius)

    # 1. Translucent spherical energy dome (Fresnel rim + soft inner haze + subtle energy swirl)
    inside = np.clip((1.0 - r_norm) * 4.5, 0.0, 1.0)
    rim_ring = np.exp(-((r_norm - 0.96) ** 2) / (2.0 * 0.055 * 0.055))
    outer_halo = np.exp(-((np.maximum(0.0, r_norm - 0.96)) ** 2) / (2.0 * 0.10 * 0.10)) * (r_norm >= 0.90)
    angle_grid = np.arctan2(dy_g, dx_g)
    swirl = 0.80 + 0.20 * np.sin(angle_grid * 3.0 + theta * 2.0 + r_norm * 5.0)

    back_energy = np.clip(
        inside * 0.24 * (0.85 + 0.15 * intensity)
        + rim_ring * 0.88 * swirl
        + outer_halo * 0.52,
        0.0,
        1.0,
    )
    back_rgba = _colorize_intensity_layer(back_energy, outer_rgb, mid_rgb, core_rgb, alpha_scale=0.95)

    # 2. Orbiting tilted energy rings (back & front halves) + orbiting sparks
    back_ring_g = np.zeros((h, w), dtype=np.uint8)
    back_ring_c = np.zeros((h, w), dtype=np.uint8)
    front_ring_g = np.zeros((h, w), dtype=np.uint8)
    front_ring_c = np.zeros((h, w), dtype=np.uint8)

    ring_thick = max(2, round(w * 0.0055 * (0.85 + 0.2 * intensity)))
    for ring_idx, (tilt_deg, rx_mul, ry_mul, speed_mul) in enumerate(((-22.0, 1.12, 0.36, 1.0), (24.0, 1.06, 0.32, -1.0))):
        tilt = math.radians(tilt_deg)
        cos_t, sin_t = math.cos(tilt), math.sin(tilt)
        rx = min(max_r + 2.0, radius * rx_mul)
        ry = radius * ry_mul
        segs = 48
        pts_back: list[tuple[float, float]] = []
        pts_front: list[tuple[float, float]] = []
        for s_i in range(segs + 1):
            a = (2.0 * math.pi * s_i / segs) + theta * speed_mul
            lx = rx * math.cos(a)
            ly = ry * math.sin(a)
            px = cx + lx * cos_t - ly * sin_t
            py = cy + lx * sin_t + ly * cos_t
            if math.sin(a) >= 0.0:
                pts_front.append((px, py))
                if len(pts_back) >= 2:
                    _stamp_polyline(back_ring_g, back_ring_c, pts_back, ring_thick + 2, max(1, ring_thick - 1))
                pts_back = []
            else:
                pts_back.append((px, py))
                if len(pts_front) >= 2:
                    _stamp_polyline(front_ring_g, front_ring_c, pts_front, ring_thick + 2, max(1, ring_thick - 1))
                pts_front = []
        if len(pts_back) >= 2:
            _stamp_polyline(back_ring_g, back_ring_c, pts_back, ring_thick + 2, max(1, ring_thick - 1))
        if len(pts_front) >= 2:
            _stamp_polyline(front_ring_g, front_ring_c, pts_front, ring_thick + 2, max(1, ring_thick - 1))

        # Orbiting energy motes along each ring
        for m_i in range(3):
            a = theta * speed_mul + (2.0 * math.pi * m_i / 3.0) + ring_idx * 0.9
            lx = rx * math.cos(a)
            ly = ry * math.sin(a)
            mx = int(cx + lx * cos_t - ly * sin_t)
            my = int(cy + lx * sin_t + ly * cos_t)
            mrad = max(2, round(w * 0.010))
            if 2 <= mx < w - 2 and 2 <= my < h - 2:
                tg = front_ring_g if math.sin(a) >= 0.0 else back_ring_g
                tc = front_ring_c if math.sin(a) >= 0.0 else back_ring_c
                cv2.circle(tg, (mx, my), mrad + 2, 255, -1, lineType=cv2.LINE_AA)
                cv2.circle(tc, (mx, my), mrad, 255, -1, lineType=cv2.LINE_AA)

    back_ring_e = np.clip(
        cv2.GaussianBlur(back_ring_g.astype(np.float32) / 255.0, (0, 0), sigmaX=max(2.0, w * 0.008)) * 0.85
        + (back_ring_c.astype(np.float32) / 255.0),
        0.0,
        1.0,
    )
    back_ring_rgba = _colorize_intensity_layer(back_ring_e, outer_rgb, mid_rgb, core_rgb, alpha_scale=0.9)

    # 3. Foreground subtle crisp rim arc + upper-left energy specular sheen
    rim_front = np.exp(-((r_norm - 0.97) ** 2) / (2.0 * 0.025 * 0.025)) * 0.72
    spec_mask = np.exp(-((dx_g + radius * 0.38) ** 2 + (dy_g + radius * 0.42) ** 2) / (2.0 * (radius * 0.24) ** 2))
    spec_mask *= np.clip((1.0 - r_norm) * 5.0, 0.0, 1.0) * 0.28

    front_ring_e = np.clip(
        cv2.GaussianBlur(front_ring_g.astype(np.float32) / 255.0, (0, 0), sigmaX=max(2.0, w * 0.008)) * 0.88
        + (front_ring_c.astype(np.float32) / 255.0)
        + rim_front * 0.55
        + spec_mask,
        0.0,
        1.0,
    )
    front_rgba = _colorize_intensity_layer(front_ring_e, outer_rgb, mid_rgb, core_rgb, alpha_scale=0.88)

    # Gentle hover inside the energy orb
    dy = -h * 0.015 * intensity * math.sin(theta)
    shifted_subject = _apply_micro_shift(subject_rgba, dx=0.0, dy=dy, scale=1.0)

    combined = _additive_rgba(back_rgba, back_ring_rgba)
    combined = _composite_rgba(combined, shifted_subject)
    combined = _additive_rgba(combined, front_rgba)

    out_im = Image.fromarray(combined, mode="RGBA")
    if sharpen:
        r, g, b, a = out_im.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.7, percent=104, threshold=2))
        r2, g2, b2 = rgb.split()
        out_im = Image.merge("RGBA", (r2, g2, b2, a))
    return out_im


def _render_magic_circle_frame(
    subject_rgba: np.ndarray,
    bbox: tuple[int, int, int, int],
    frame_idx: int,
    num_frames: int,
    palette: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    intensity: float,
    sharpen: bool,
) -> Image.Image:
    h, w = subject_rgba.shape[:2]
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    char_w = max(32.0, float(x1 - x0))
    char_h = max(32.0, float(y1 - y0))

    theta = 2.0 * math.pi * (frame_idx / float(num_frames))
    pulse = 0.5 + 0.5 * math.sin(theta * 2.0)
    outer_rgb, mid_rgb, core_rgb = palette

    max_r = min(cx, cy, w - cx, h - cy) - 6.0
    r_outer = max(28.0, min(max(char_w, char_h) * 0.58, max_r))
    r_mid = r_outer * 0.84
    r_inner = r_outer * 0.56

    glow = np.zeros((h, w), dtype=np.uint8)
    core = np.zeros((h, w), dtype=np.uint8)
    thick = max(2, round(w * 0.005 * (0.85 + 0.2 * intensity)))
    icx, icy = int(round(cx)), int(round(cy))

    # Concentric magic rings
    for r in (r_outer, r_mid, r_inner):
        cv2.circle(glow, (icx, icy), int(round(r)), 255, thick + 2, lineType=cv2.LINE_AA)
        cv2.circle(core, (icx, icy), int(round(r)), 255, max(1, thick - 1), lineType=cv2.LINE_AA)

    # Rotating inscribed hexagram (two opposing equilateral triangles)
    for base_off in (0.0, math.pi / 3.0):
        tri: list[tuple[float, float]] = []
        for k_i in range(4):
            a = theta + base_off + (2.0 * math.pi * k_i / 3.0)
            tri.append((cx + r_mid * math.cos(a), cy + r_mid * math.sin(a)))
        _stamp_polyline(glow, core, tri, thick + 2, max(1, thick - 1))

    # Counter-rotating inner square & rune ticks between outer and mid ring
    sq: list[tuple[float, float]] = []
    for k_i in range(5):
        a = -theta + (2.0 * math.pi * k_i / 4.0)
        sq.append((cx + r_inner * math.cos(a), cy + r_inner * math.sin(a)))
    _stamp_polyline(glow, core, sq, thick + 1, max(1, thick - 1))

    num_ticks = 16
    for t_i in range(num_ticks):
        a = -theta * 0.5 + (2.0 * math.pi * t_i / num_ticks)
        p0 = (cx + r_mid * 1.02 * math.cos(a), cy + r_mid * 1.02 * math.sin(a))
        p1 = (cx + r_outer * 0.98 * math.cos(a), cy + r_outer * 0.98 * math.sin(a))
        _stamp_polyline(glow, core, [p0, p1], max(2, thick), max(1, thick - 1))

    # Glowing gem nodes on outer circle vertices
    for k_i in range(6):
        a = theta + (2.0 * math.pi * k_i / 6.0)
        gx = int(round(cx + r_mid * math.cos(a)))
        gy = int(round(cy + r_mid * math.sin(a)))
        gr = max(2, round(w * 0.011))
        if 2 <= gx < w - 2 and 2 <= gy < h - 2:
            cv2.circle(glow, (gx, gy), gr + 2, 255, -1, lineType=cv2.LINE_AA)
            cv2.circle(core, (gx, gy), gr, 255, -1, lineType=cv2.LINE_AA)

    alpha_u8 = subject_rgba[..., 3]
    sil_glow = _build_silhouette_glow(alpha_u8, max(5, round(w * 0.018)), max(5.0, w * 0.025)) * (0.55 + 0.25 * pulse)

    back_e = np.clip(
        sil_glow * 0.72
        + cv2.GaussianBlur(glow.astype(np.float32) / 255.0, (0, 0), sigmaX=max(2.5, w * 0.011)) * 0.90
        + (core.astype(np.float32) / 255.0),
        0.0,
        1.0,
    )
    back_rgba = _colorize_intensity_layer(back_e, outer_rgb, mid_rgb, core_rgb, alpha_scale=0.96)

    dy = -h * 0.014 * intensity * math.sin(theta)
    shifted = _apply_micro_shift(subject_rgba, dx=0.0, dy=dy, scale=1.0)
    combined = _composite_rgba(back_rgba, shifted)

    out_im = Image.fromarray(combined, mode="RGBA")
    if sharpen:
        r, g, b, a = out_im.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.7, percent=104, threshold=2))
        r2, g2, b2 = rgb.split()
        out_im = Image.merge("RGBA", (r2, g2, b2, a))
    return out_im


def _render_shockwave_frame(
    subject_rgba: np.ndarray,
    bbox: tuple[int, int, int, int],
    frame_idx: int,
    num_frames: int,
    palette: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    intensity: float,
    sharpen: bool,
) -> Image.Image:
    h, w = subject_rgba.shape[:2]
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    char_w = max(32.0, float(x1 - x0))
    char_h = max(32.0, float(y1 - y0))

    theta = 2.0 * math.pi * (frame_idx / float(num_frames))
    outer_rgb, mid_rgb, core_rgb = palette

    max_r = min(cx, cy, w - cx, h - cy) - 4.0
    min_r = max(14.0, min(char_w, char_h) * 0.24)

    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx.astype(np.float32) - cx) ** 2 + (yy.astype(np.float32) - cy) ** 2)

    wave_e = np.zeros((h, w), dtype=np.float32)
    # 3 staggered concentric expanding shockwave rings
    for ring_i in range(3):
        life = ((frame_idx / float(num_frames)) + ring_i / 3.0) % 1.0
        r_curr = min_r + (max_r - min_r) * (life ** 0.85)
        sigma_r = max(3.5, w * (0.016 + 0.020 * (1.0 - life)))
        fade = math.sin(life * math.pi) ** 0.85
        ring = np.exp(-((dist - r_curr) ** 2) / (2.0 * sigma_r * sigma_r)) * fade
        wave_e += ring * (0.85 + 0.25 * intensity)

    alpha_u8 = subject_rgba[..., 3]
    sil_glow = _build_silhouette_glow(alpha_u8, max(5, round(w * 0.018)), max(5.0, w * 0.024)) * (0.55 + 0.35 * (0.5 + 0.5 * math.sin(theta * 3.0)))
    back_e = np.clip(wave_e + sil_glow * 0.72, 0.0, 1.0)
    back_rgba = _colorize_intensity_layer(back_e, outer_rgb, mid_rgb, core_rgb, alpha_scale=0.96)

    scale = 1.0 + 0.032 * intensity * max(0.0, math.sin(theta * 3.0))
    shifted = _apply_micro_shift(subject_rgba, dx=0.0, dy=0.0, scale=scale)
    combined = _composite_rgba(back_rgba, shifted)

    out_im = Image.fromarray(combined, mode="RGBA")
    if sharpen:
        r, g, b, a = out_im.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.7, percent=104, threshold=2))
        r2, g2, b2 = rgb.split()
        out_im = Image.merge("RGBA", (r2, g2, b2, a))
    return out_im


def _draw_four_point_star(
    glow: np.ndarray,
    core: np.ndarray,
    sx: float,
    sy: float,
    size: float,
) -> None:
    if size < 2.0:
        return
    inner = size * 0.24
    pts = np.array(
        [
            [sx, sy - size],
            [sx + inner, sy - inner],
            [sx + size, sy],
            [sx + inner, sy + inner],
            [sx, sy + size],
            [sx - inner, sy + inner],
            [sx - size, sy],
            [sx - inner, sy - inner],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(glow, [pts], 255, lineType=cv2.LINE_AA)
    inner_pts = np.array(
        [
            [sx, sy - size * 0.68],
            [sx + inner * 0.7, sy - inner * 0.7],
            [sx + size * 0.68, sy],
            [sx + inner * 0.7, sy + inner * 0.7],
            [sx, sy + size * 0.68],
            [sx - inner * 0.7, sy + inner * 0.7],
            [sx - size * 0.68, sy],
            [sx - inner * 0.7, sy - inner * 0.7],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(core, [inner_pts], 255, lineType=cv2.LINE_AA)


def _render_sparkle_frame(
    subject_rgba: np.ndarray,
    contour_pts: list[tuple[float, float]],
    bbox: tuple[int, int, int, int],
    frame_idx: int,
    num_frames: int,
    palette: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    intensity: float,
    sharpen: bool,
) -> Image.Image:
    h, w = subject_rgba.shape[:2]
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    outer_rgb, mid_rgb, core_rgb = palette
    theta = 2.0 * math.pi * (frame_idx / float(num_frames))

    alpha_u8 = subject_rgba[..., 3]
    sil_glow = _build_silhouette_glow(alpha_u8, max(5, round(w * 0.020)), max(5.0, w * 0.026)) * (0.60 + 0.25 * (0.5 + 0.5 * math.sin(theta * 2.0)))
    back_rgba = _colorize_intensity_layer(np.clip(sil_glow, 0.0, 1.0), outer_rgb, mid_rgb, core_rgb, alpha_scale=0.92)

    fg_glow = np.zeros((h, w), dtype=np.uint8)
    fg_core = np.zeros((h, w), dtype=np.uint8)

    # Deterministic twinkling 4-point stars hugging the outer silhouette
    rng = random.Random(777)
    n_pts = max(1, len(contour_pts))
    num_stars = 16
    for s_i in range(num_stars):
        pt = contour_pts[rng.randrange(n_pts)]
        push = rng.uniform(1.06, 1.38)
        sx = cx + (pt[0] - cx) * push
        sy = cy + (pt[1] - cy) * push
        phase_off = rng.uniform(0.0, 1.0)
        base_sz = w * rng.uniform(0.026, 0.056) * (0.8 + 0.25 * intensity)
        twinkle = 0.5 + 0.5 * math.sin(theta * 2.0 + phase_off * 2.0 * math.pi)
        sz = base_sz * (0.2 + 0.8 * (twinkle ** 1.4))
        if 4 <= sx < w - 4 and 4 <= sy < h - 4:
            _draw_four_point_star(fg_glow, fg_core, sx, sy, sz)

    fg_e = np.clip(
        cv2.GaussianBlur(fg_glow.astype(np.float32) / 255.0, (0, 0), sigmaX=max(2.0, w * 0.010)) * 0.85
        + (fg_core.astype(np.float32) / 255.0),
        0.0,
        1.0,
    )
    fg_rgba = _colorize_intensity_layer(fg_e, outer_rgb, mid_rgb, core_rgb, alpha_scale=0.98)

    dy = -h * 0.012 * intensity * math.sin(theta)
    shifted = _apply_micro_shift(subject_rgba, dx=0.0, dy=dy, scale=1.0)
    combined = _composite_rgba(back_rgba, shifted)
    combined = _additive_rgba(combined, fg_rgba)

    out_im = Image.fromarray(combined, mode="RGBA")
    if sharpen:
        r, g, b, a = out_im.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.7, percent=104, threshold=2))
        r2, g2, b2 = rgb.split()
        out_im = Image.merge("RGBA", (r2, g2, b2, a))
    return out_im


def _render_rainbow_frame(
    subject_rgba: np.ndarray,
    bbox: tuple[int, int, int, int],
    frame_idx: int,
    num_frames: int,
    intensity: float,
    sharpen: bool,
) -> Image.Image:
    h, w = subject_rgba.shape[:2]
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    theta = 2.0 * math.pi * (frame_idx / float(num_frames))

    alpha_u8 = subject_rgba[..., 3]
    dilate_px = max(7, round(w * 0.028 * (0.85 + 0.25 * intensity)))
    sigma = max(6.0, w * 0.032)
    sil_glow = _build_silhouette_glow(alpha_u8, dilate_px, sigma)

    yy, xx = np.ogrid[:h, :w]
    angle_grid = np.arctan2(yy.astype(np.float32) - cy, xx.astype(np.float32) - cx)
    # Full 0..179 OpenCV HSV hue sweep rotating smoothly over the loop
    hue = (((angle_grid + math.pi) / (2.0 * math.pi) + (frame_idx / float(num_frames))) % 1.0) * 179.0
    sat = np.full((h, w), 235, dtype=np.uint8)
    val = np.clip((sil_glow ** 0.65) * 255.0, 0, 255).astype(np.uint8)
    hsv = np.dstack([hue.astype(np.uint8), sat, val])
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    alpha = np.clip((sil_glow ** 0.68) * 255.0, 0, 255).astype(np.uint8)
    back_rgba = np.dstack([rgb, alpha])

    # Subtle pulsing float
    dy = -h * 0.015 * intensity * math.sin(theta)
    scale = 1.0 + 0.015 * intensity * (0.5 - 0.5 * math.cos(theta * 2.0))
    shifted = _apply_micro_shift(subject_rgba, dx=0.0, dy=dy, scale=scale)
    combined = _composite_rgba(back_rgba, shifted)

    out_im = Image.fromarray(combined, mode="RGBA")
    if sharpen:
        r, g, b, a = out_im.split()
        rgb_s = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.7, percent=104, threshold=2))
        r2, g2, b2 = rgb_s.split()
        out_im = Image.merge("RGBA", (r2, g2, b2, a))
    return out_im


def _render_water_frame(
    subject_rgba: np.ndarray,
    bbox: tuple[int, int, int, int],
    frame_idx: int,
    num_frames: int,
    palette: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    intensity: float,
    sharpen: bool,
) -> Image.Image:
    h, w = subject_rgba.shape[:2]
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) * 0.5
    char_w = max(32.0, float(x1 - x0))
    char_h = max(32.0, float(y1 - y0))

    theta = 2.0 * math.pi * (frame_idx / float(num_frames))
    outer_rgb, mid_rgb, core_rgb = palette
    alpha_u8 = subject_rgba[..., 3]

    # Soft aquatic mist halo behind character
    sil_glow = _build_silhouette_glow(alpha_u8, max(6, round(w * 0.022)), max(5.0, w * 0.028)) * 0.62

    # Build a smooth circular/rounded water basin mask spanning lower half around character
    wave_left = max(4.0, cx - char_w * 0.80)
    wave_right = min(w - 5.0, cx + char_w * 0.80)
    xs = np.arange(w, dtype=np.float32)
    u = np.clip((xs - wave_left) / max(1.0, wave_right - wave_left), 0.0, 1.0)
    edge_taper = np.maximum(0.0, np.sin(u * math.pi)) ** 0.75

    # Back rolling wave curve (slightly higher)
    amp_b = max(4.0, char_h * 0.048 * (0.75 + 0.35 * intensity))
    y_base_b = y1 - char_h * 0.24
    crest_b = y_base_b - edge_taper * amp_b * (0.55 + 0.45 * np.sin(u * 4.0 * math.pi - theta))

    # Front rolling wave curve (lower, sweeping opposite phase)
    amp_f = max(4.0, char_h * 0.055 * (0.75 + 0.35 * intensity))
    y_base_f = y1 - char_h * 0.14
    crest_f = y_base_f - edge_taper * amp_f * (0.55 + 0.45 * np.sin(u * 4.0 * math.pi + theta + 1.2))

    # Rounded bottom boundary of wave splash envelope
    bottom_curve = y1 + char_h * 0.07 * edge_taper

    yy_grid = np.arange(h, dtype=np.float32)[:, None]
    x_in = ((xs >= wave_left) & (xs <= wave_right))[None, :]

    # Back wave body & bright foam line
    in_back = x_in & (yy_grid >= crest_b[None, :]) & (yy_grid <= bottom_curve[None, :])
    depth_b = np.clip((yy_grid - crest_b[None, :]) / max(1.0, char_h * 0.26), 0.0, 1.0)
    foam_b = np.exp(-((yy_grid - crest_b[None, :]) ** 2) / (2.0 * max(1.6, w * 0.008) ** 2)) * x_in * edge_taper[None, :]
    back_wave_e = np.where(in_back, (0.38 + 0.30 * (1.0 - depth_b)) * edge_taper[None, :], 0.0)
    back_e = np.clip(sil_glow * 0.72 + back_wave_e + foam_b * 0.85, 0.0, 1.0)
    back_rgba = _colorize_intensity_layer(back_e, outer_rgb, mid_rgb, core_rgb, alpha_scale=0.94)

    # Front wave body + crisp shimmering foam crest + water droplets/bubbles
    in_front = x_in & (yy_grid >= crest_f[None, :]) & (yy_grid <= bottom_curve[None, :])
    depth_f = np.clip((yy_grid - crest_f[None, :]) / max(1.0, char_h * 0.20), 0.0, 1.0)
    foam_f = np.exp(-((yy_grid - crest_f[None, :]) ** 2) / (2.0 * max(1.5, w * 0.007) ** 2)) * x_in * edge_taper[None, :]
    front_wave_e = np.where(in_front, (0.28 + 0.32 * (1.0 - depth_f)) * edge_taper[None, :], 0.0)

    drop_glow = np.zeros((h, w), dtype=np.uint8)
    drop_core = np.zeros((h, w), dtype=np.uint8)
    rng = random.Random(314)
    for _ in range(14):
        px_norm = rng.uniform(-0.62, 0.62)
        phase_off = rng.uniform(0.0, 1.0)
        rad = max(2, round(w * rng.uniform(0.007, 0.015)))
        life = ((frame_idx / float(num_frames)) + phase_off) % 1.0
        px = int(cx + px_norm * char_w * 1.15 + math.sin(life * 2.0 * math.pi + px_norm * 5.0) * w * 0.012)
        py = int(y1 - life * (char_h * 0.92))
        fade = math.sin(life * math.pi)
        if 3 <= px < w - 3 and 3 <= py < h - 3 and fade > 0.15:
            val = int(255 * fade)
            cv2.circle(drop_glow, (px, py), rad + 2, val, -1, lineType=cv2.LINE_AA)
            cv2.circle(drop_core, (px, py), rad, int(val * 0.9), max(1, rad // 2), lineType=cv2.LINE_AA)

    front_e = np.clip(
        front_wave_e
        + foam_f * 0.96
        + cv2.GaussianBlur(drop_glow.astype(np.float32) / 255.0, (0, 0), sigmaX=max(1.8, w * 0.007)) * 0.65
        + (drop_core.astype(np.float32) / 255.0) * 0.9,
        0.0,
        1.0,
    )
    front_rgba = _colorize_intensity_layer(front_e, outer_rgb, mid_rgb, core_rgb, alpha_scale=0.86)

    # Gentle bobbing motion on the waves
    dy = -h * 0.016 * intensity * math.sin(theta)
    dx = w * 0.010 * intensity * math.cos(theta)
    shifted = _apply_micro_shift(subject_rgba, dx=dx, dy=dy, scale=1.0)

    combined = _composite_rgba(back_rgba, shifted)
    combined = _composite_rgba(combined, front_rgba)

    out_im = Image.fromarray(combined, mode="RGBA")
    if sharpen:
        r, g, b, a = out_im.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.7, percent=104, threshold=2))
        r2, g2, b2 = rgb.split()
        out_im = Image.merge("RGBA", (r2, g2, b2, a))
    return out_im


def generate_aura_frames(
    subject: Image.Image,
    aura_type: str = "aura_saiyan",
    aura_color: str = "gold",
    num_frames: int = 16,
    intensity: float = 1.0,
    sharpen: bool = True,
) -> list[Image.Image]:
    """Generate seamless animated frames with Dragon Ball ki aura or electric lightning wrapping the subject."""
    rgba = np.asarray(subject.convert("RGBA"), dtype=np.uint8)
    alpha_u8 = rgba[..., 3]
    ys, xs = np.where(alpha_u8 > 40)
    h, w = alpha_u8.shape
    if xs.size == 0 or ys.size == 0:
        bbox = (w // 4, h // 4, (w * 3) // 4, (h * 3) // 4)
    else:
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    contour_pts = _extract_contour_points(alpha_u8, max_points=120)
    palette = _resolve_palette(aura_color)

    base_aura = aura_type.replace("_blink", "")
    is_blink = aura_type.endswith("_blink")

    frames: list[Image.Image] = []
    for i in range(num_frames):
        if is_blink:
            # Rhythmic seamless on/off strobe: 2–3 crisp flashes per loop cycle
            # Even cycles ON (aura bursting), odd cycles OFF (clean character)
            phase = (i / float(num_frames)) * 3.0
            is_on = (phase % 1.0) < 0.5
            if not is_on:
                off_im = subject.convert("RGBA").copy()
                frames.append(off_im)
                continue

        if base_aura == "aura_electric":
            frames.append(
                _render_electric_frame(
                    subject_rgba=rgba,
                    contour_pts=contour_pts,
                    bbox=bbox,
                    frame_idx=i,
                    num_frames=num_frames,
                    palette=palette,
                    intensity=intensity,
                    sharpen=sharpen,
                )
            )
        elif base_aura == "aura_sphere":
            frames.append(
                _render_sphere_frame(
                    subject_rgba=rgba,
                    bbox=bbox,
                    frame_idx=i,
                    num_frames=num_frames,
                    palette=palette,
                    intensity=intensity,
                    sharpen=sharpen,
                )
            )
        elif base_aura == "aura_magic":
            frames.append(
                _render_magic_circle_frame(
                    subject_rgba=rgba,
                    bbox=bbox,
                    frame_idx=i,
                    num_frames=num_frames,
                    palette=palette,
                    intensity=intensity,
                    sharpen=sharpen,
                )
            )
        elif base_aura == "aura_shockwave":
            frames.append(
                _render_shockwave_frame(
                    subject_rgba=rgba,
                    bbox=bbox,
                    frame_idx=i,
                    num_frames=num_frames,
                    palette=palette,
                    intensity=intensity,
                    sharpen=sharpen,
                )
            )
        elif base_aura == "aura_sparkle":
            frames.append(
                _render_sparkle_frame(
                    subject_rgba=rgba,
                    contour_pts=contour_pts,
                    bbox=bbox,
                    frame_idx=i,
                    num_frames=num_frames,
                    palette=palette,
                    intensity=intensity,
                    sharpen=sharpen,
                )
            )
        elif base_aura == "aura_rainbow":
            frames.append(
                _render_rainbow_frame(
                    subject_rgba=rgba,
                    bbox=bbox,
                    frame_idx=i,
                    num_frames=num_frames,
                    intensity=intensity,
                    sharpen=sharpen,
                )
            )
        elif base_aura == "aura_water":
            frames.append(
                _render_water_frame(
                    subject_rgba=rgba,
                    bbox=bbox,
                    frame_idx=i,
                    num_frames=num_frames,
                    palette=palette,
                    intensity=intensity,
                    sharpen=sharpen,
                )
            )
        else:
            frames.append(
                _render_saiyan_frame(
                    subject_rgba=rgba,
                    contour_pts=contour_pts,
                    bbox=bbox,
                    frame_idx=i,
                    num_frames=num_frames,
                    palette=palette,
                    intensity=intensity,
                    sharpen=sharpen,
                )
            )
    return frames
