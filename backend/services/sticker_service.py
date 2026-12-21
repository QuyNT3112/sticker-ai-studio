import time
import uuid
from pathlib import Path
from typing import Optional, Sequence
import torch
from PIL import Image

from backend.config import STICKERS_DIR
from backend.services.model_manager import model_manager
from backend.services.postprocess import postprocess_sticker, prepare_input_for_diffusion
from backend.services.prompt_utils import optimize_prompt_for_diffusion, translate_vi_to_en


STICKER_STYLE_SUFFIX = (
    ", die-cut vinyl sticker, clean bold outlines, vibrant flat colors, "
    "isolated on solid pure white background, sharp focus, high quality illustration"
)
NEGATIVE_PROMPT = (
    "blurry, low quality, noisy, watermark, text, signature, complex background, "
    "photorealistic clutter, cropped, deformed, extra limbs"
)


def _make_generator(seed: Optional[int]) -> tuple[torch.Generator, int]:
    used_seed = seed if (seed is not None and seed >= 0) else int(torch.randint(0, 2**31 - 1, (1,)).item())
    gen = torch.Generator(device="cpu").manual_seed(used_seed)
    return gen, used_seed


def generate_or_edit_sticker(
    prompt: str,
    model_key: str = "sdxl-ip-adapter",
    reference_image: Optional[Image.Image] = None,
    sizes: Sequence[int] = (512, 1024),
    remove_bg: bool = True,
    border_px: int = 16,
    sharpen: bool = True,
    enhance_prompt: bool = True,
    strength: float = 0.65,
    ip_adapter_scale: float = 0.55,
    guidance_scale: float = 7.5,
    image_guidance_scale: float = 1.5,
    steps: Optional[int] = None,
    seed: Optional[int] = None,
    output_format: str = "png",
) -> dict:
    """Generate a new sticker or edit an existing sticker's pose/action."""
    t0 = time.time()
    gen, used_seed = _make_generator(seed)

    # Auto-translate Vietnamese prompt & condense verbose text for CLIP 77-token limit
    if model_key == "flux-kontext":
        final_prompt = translate_vi_to_en(prompt.strip())
        neg_prompt = NEGATIVE_PROMPT
    else:
        condensed, extra_neg = optimize_prompt_for_diffusion(prompt, is_edit=(reference_image is not None))
        final_prompt = condensed
        neg_prompt = f"{NEGATIVE_PROMPT}, {extra_neg}" if extra_neg else NEGATIVE_PROMPT

    if enhance_prompt and reference_image is None and "sticker" not in final_prompt.lower():
        final_prompt = final_prompt + STICKER_STYLE_SUFFIX

    pipe_obj = model_manager.get_diffusion_pipeline(model_key)

    # Run inference depending on selected model and mode
    if model_key == "sdxl-ip-adapter":
        num_steps = steps or 6
        if reference_image is not None:
            ref_rgb = prepare_input_for_diffusion(reference_image).resize((512, 512), Image.Resampling.LANCZOS)
            pipe_obj.set_ip_adapter_scale(max(0.1, min(1.0, ip_adapter_scale)))
            raw_img = pipe_obj(
                prompt=final_prompt,
                negative_prompt=neg_prompt,
                ip_adapter_image=ref_rgb,
                num_inference_steps=num_steps,
                guidance_scale=0.0,
                width=512,
                height=512,
                generator=gen,
            ).images[0]
        else:
            pipe_obj.set_ip_adapter_scale(0.0)
            dummy_img = Image.new("RGB", (512, 512), (255, 255, 255))
            raw_img = pipe_obj(
                prompt=final_prompt,
                negative_prompt=neg_prompt,
                ip_adapter_image=dummy_img,
                num_inference_steps=num_steps,
                guidance_scale=0.0,
                width=512,
                height=512,
                generator=gen,
            ).images[0]

    elif model_key == "sdxl-turbo":
        if reference_image is None:
            num_steps = steps or 4
            raw_img = pipe_obj["t2i"](
                prompt=final_prompt,
                negative_prompt=neg_prompt,
                num_inference_steps=num_steps,
                guidance_scale=0.0,
                width=512,
                height=512,
                generator=gen,
            ).images[0]
        else:
            init_img = prepare_input_for_diffusion(reference_image).resize((512, 512), Image.Resampling.LANCZOS)
            # Ensure enough denoising steps (at least 8) so strength actually modifies pose
            eff_steps = max(8, steps or 8)
            raw_img = pipe_obj["i2i"](
                prompt=final_prompt,
                negative_prompt=neg_prompt,
                image=init_img,
                strength=max(0.35, min(0.95, strength)),
                num_inference_steps=eff_steps,
                guidance_scale=0.0,
                generator=gen,
            ).images[0]

    elif model_key == "instruct-pix2pix":
        if reference_image is None:
            raise ValueError("InstructPix2Pix yêu cầu tải lên 1 ảnh sticker mẫu để chỉnh sửa.")
        init_img = prepare_input_for_diffusion(reference_image).resize((512, 512), Image.Resampling.LANCZOS)
        num_steps = steps or 25
        raw_img = pipe_obj(
            prompt=final_prompt,
            image=init_img,
            num_inference_steps=num_steps,
            image_guidance_scale=image_guidance_scale,
            guidance_scale=guidance_scale,
            generator=gen,
        ).images[0]

    elif model_key == "flux-kontext":
        num_steps = steps or 24
        if reference_image is not None:
            init_img = prepare_input_for_diffusion(reference_image).resize((1024, 1024), Image.Resampling.LANCZOS)
            raw_img = pipe_obj(
                image=init_img,
                prompt=final_prompt,
                guidance_scale=2.5,
                num_inference_steps=num_steps,
                generator=gen,
            ).images[0]
        else:
            raw_img = pipe_obj(
                prompt=final_prompt,
                guidance_scale=2.5,
                num_inference_steps=num_steps,
                width=1024,
                height=1024,
                generator=gen,
            ).images[0]
    else:
        raise ValueError(f"Unsupported model: {model_key}")

    # Post-process into multiple sharp sizes
    processed_map = postprocess_sticker(
        raw_img=raw_img,
        remove_bg=remove_bg,
        border_px=border_px,
        sizes=sizes,
        sharpen=sharpen,
    )

    batch_id = uuid.uuid4().hex[:10]
    ext = "webp" if output_format.lower() == "webp" else "png"
    files = []
    for s, im in processed_map.items():
        fname = f"sticker_{batch_id}_{s}x{s}.{ext}"
        fpath = STICKERS_DIR / fname
        if ext == "webp":
            im.save(fpath, format="WEBP", quality=95, lossless=True)
        else:
            im.save(fpath, format="PNG", optimize=True)
        files.append({
            "size": s,
            "filename": fname,
            "url": f"/outputs/stickers/{fname}",
        })

    elapsed = round(time.time() - t0, 2)
    return {
        "batch_id": batch_id,
        "model": model_key,
        "seed": used_seed,
        "prompt_used": final_prompt,
        "elapsed_sec": elapsed,
        "files": files,
    }
