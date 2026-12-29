import io
import json
import uuid
import zipfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from backend.config import ANIMATED_STICKERS_DIR, BASE_DIR, EXTRACTED_FRAMES_DIR, OUTPUT_DIR, RESIZED_DIR, SEARCH_CACHE_DIR, STICKERS_DIR, VIDEO_DIR
from backend.services.animated_sticker_service import (
    generate_animated_from_image_ai,
    generate_animated_from_image_preset,
    generate_animated_sticker,
)
from backend.services.data_catalog import (
    export_assets_csv,
    export_assets_jsonl,
    export_runs_jsonl,
    get_analytics_summary,
    get_exact_duplicates,
    query_assets,
    record_pipeline_run,
    scan_and_ingest_library,
)
from backend.services.frame_extractor_service import extract_frames_to_zip
from backend.services.image_scraper import search_and_download_candidates
from backend.services.image_to_video_service import generate_video_from_image
from backend.services.model_manager import model_manager
from backend.services.resize_service import batch_resize_animated
from backend.services.search_ai import expand_keywords_fast, expand_keywords_vlm, rank_similar_images
from backend.services.sticker_service import generate_or_edit_sticker
from backend.services.vector_sticker import generate_svg_from_prompt, render_svg_sticker

FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="AI Sticker Studio", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/")
async def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/system-info")
async def system_info():
    return model_manager.get_system_info()


@app.post("/api/model/unload")
async def unload_model():
    model_manager.unload_heavy_model()
    return {"status": "ok", "system": model_manager.get_system_info()}


@app.post("/api/sticker/generate")
async def api_sticker_generate(
    prompt: str = Form(...),
    model_key: str = Form("sdxl-ip-adapter"),
    sizes: str = Form("512,1024"),
    remove_bg: bool = Form(True),
    border_px: int = Form(16),
    sharpen: bool = Form(True),
    enhance_prompt: bool = Form(True),
    strength: float = Form(0.65),
    ip_adapter_scale: float = Form(0.65),
    guidance_scale: float = Form(7.5),
    image_guidance_scale: float = Form(1.5),
    steps: Optional[int] = Form(None),
    seed: Optional[int] = Form(-1),
    output_format: str = Form("png"),
    reference_image: Optional[UploadFile] = File(None),
    reference_local_url: Optional[str] = Form(None),
):
    ref_pil: Optional[Image.Image] = None
    if reference_image is not None and reference_image.filename:
        raw = await reference_image.read()
        ref_pil = Image.open(io.BytesIO(raw))
    elif reference_local_url:
        # Allow loading an image directly from outputs/search_cache/...
        rel = reference_local_url.lstrip("/")
        if rel.startswith("outputs/"):
            candidate_path = (BASE_DIR / rel).resolve()
            if OUTPUT_DIR.resolve() in candidate_path.parents and candidate_path.exists():
                ref_pil = Image.open(candidate_path)

    parsed_sizes = []
    for part in sizes.split(","):
        part = part.strip()
        if part.isdigit():
            val = int(part)
            if 128 <= val <= 4096:
                parsed_sizes.append(val)
    if not parsed_sizes:
        parsed_sizes = [512, 1024]

    try:
        result = generate_or_edit_sticker(
            prompt=prompt,
            model_key=model_key,
            reference_image=ref_pil,
            sizes=parsed_sizes,
            remove_bg=remove_bg,
            border_px=border_px,
            sharpen=sharpen,
            enhance_prompt=enhance_prompt,
            strength=strength,
            ip_adapter_scale=ip_adapter_scale,
            guidance_scale=guidance_scale,
            image_guidance_scale=image_guidance_scale,
            steps=steps if (steps and steps > 0) else None,
            seed=seed,
            output_format=output_format,
        )
        out_paths = [BASE_DIR / f["url"].lstrip("/") for f in result.get("files", [])]
        record_pipeline_run(
            pipeline_name="sticker_generate",
            model_key=model_key,
            prompt_raw=prompt,
            prompt_used=result.get("prompt_used"),
            seed=result.get("seed"),
            params={"sizes": parsed_sizes, "remove_bg": remove_bg, "border_px": border_px, "format": output_format},
            status="success",
            elapsed_sec=result.get("elapsed_sec"),
            output_count=len(out_paths),
            output_files=out_paths,
            asset_type="static_sticker",
            collection="stickers",
            batch_id=result.get("batch_id"),
        )
        return result
    except Exception as exc:
        record_pipeline_run(
            pipeline_name="sticker_generate",
            model_key=model_key,
            prompt_raw=prompt,
            status="failed",
            error_message=str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/animated/generate")
async def api_animated_generate(
    anim_mode: str = Form("preset"),
    prompt: str = Form(""),
    motion_preset: str = Form("bounce"),
    aura_color: str = Form("gold"),
    intensity: float = Form(1.0),
    strength: float = Form(0.50),
    model_key: str = Form("animatediff-lightning-8step"),
    num_frames: int = Form(12),
    fps: float = Form(12.0),
    output_size: int = Form(512),
    loop_mode: str = Form("pingpong"),
    smooth_interp: bool = Form(True),
    remove_bg: bool = Form(True),
    border_px: int = Form(12),
    sharpen: bool = Form(True),
    enhance_prompt: bool = Form(True),
    guidance_scale: Optional[float] = Form(None),
    seed: Optional[int] = Form(-1),
    reference_image: Optional[UploadFile] = File(None),
    reference_local_url: Optional[str] = Form(None),
):
    ref_pil: Optional[Image.Image] = None
    if reference_image is not None and reference_image.filename:
        raw = await reference_image.read()
        ref_pil = Image.open(io.BytesIO(raw))
    elif reference_local_url:
        rel = reference_local_url.lstrip("/")
        if rel.startswith("outputs/"):
            candidate_path = (BASE_DIR / rel).resolve()
            if OUTPUT_DIR.resolve() in candidate_path.parents and candidate_path.exists():
                ref_pil = Image.open(candidate_path)

    try:
        if anim_mode == "preset":
            if ref_pil is None:
                raise ValueError("Vui lòng tải lên 1 ảnh sticker để chuyển thành GIF/WebP.")
            result = generate_animated_from_image_preset(
                image=ref_pil,
                motion_preset=motion_preset,
                intensity=intensity,
                num_frames=num_frames,
                fps=fps,
                output_size=output_size,
                remove_bg=remove_bg,
                border_px=border_px,
                sharpen=sharpen,
                aura_color=aura_color,
            )
        elif anim_mode == "ai_img2img":
            if ref_pil is None:
                raise ValueError("Vui lòng tải lên 1 ảnh mẫu để AI tạo chuyển động GIF.")
            result = generate_animated_from_image_ai(
                image=ref_pil,
                prompt=prompt,
                model_key=model_key,
                strength=strength,
                num_frames=num_frames,
                fps=fps,
                output_size=output_size,
                loop_mode=loop_mode,
                smooth_interp=smooth_interp,
                remove_bg=remove_bg,
                border_px=border_px,
                sharpen=sharpen,
                enhance_prompt=enhance_prompt,
                guidance_scale=guidance_scale,
                seed=seed,
            )
        else:
            result = generate_animated_sticker(
                prompt=prompt,
                model_key=model_key,
                num_frames=num_frames,
                fps=fps,
                output_size=output_size,
                loop_mode=loop_mode,
                smooth_interp=smooth_interp,
                remove_bg=remove_bg,
                border_px=border_px,
                sharpen=sharpen,
                enhance_prompt=enhance_prompt,
                guidance_scale=guidance_scale,
                seed=seed,
            )

        qa = result.get("qa", {})
        out_paths = [
            BASE_DIR / result["files"][k].lstrip("/")
            for k in ("gif", "webp", "contact_sheet")
            if k in result.get("files", {})
        ]
        record_pipeline_run(
            pipeline_name=f"animated_{result.get('mode', anim_mode)}",
            model_key=result.get("model"),
            prompt_raw=prompt or f"preset:{motion_preset}",
            prompt_used=result.get("prompt_used"),
            seed=result.get("seed"),
            params={
                "motion_preset": motion_preset,
                "intensity": intensity,
                "strength": strength,
                "loop_mode": loop_mode,
                "output_size": output_size,
                "fps": result.get("fps"),
            },
            status="success",
            elapsed_sec=result.get("elapsed_sec"),
            raw_frames=result.get("raw_frames"),
            total_frames=result.get("total_frames"),
            smoothness_score=qa.get("smoothness_score"),
            bad_frames_repaired=qa.get("bad_frames_repaired"),
            output_count=len(out_paths),
            output_files=out_paths,
            asset_type="animated_sticker",
            collection="animated_stickers",
            batch_id=result.get("batch_id"),
        )
        return result
    except Exception as exc:
        record_pipeline_run(
            pipeline_name=f"animated_{anim_mode}",
            model_key=model_key,
            prompt_raw=prompt or f"preset:{motion_preset}",
            status="failed",
            error_message=str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/animated/frame/{batch_id}/{frame_name}")
async def download_animated_single_frame(batch_id: str, frame_name: str):
    if not batch_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid batch_id")
    if not (frame_name.startswith("frame_") and frame_name.endswith(".png") and frame_name[6:-4].isdigit()):
        raise HTTPException(status_code=400, detail="Invalid frame_name")

    zip_path = ANIMATED_STICKERS_DIR / f"anim_{batch_id}_frames.zip"
    if not zip_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy gói frame của batch này")

    with zipfile.ZipFile(zip_path, "r") as zf:
        if frame_name not in zf.namelist():
            raise HTTPException(status_code=404, detail="Không tìm thấy frame")
        data = zf.read(frame_name)

    return Response(
        content=data,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{frame_name}"'},
    )


@app.post("/api/vector/sticker")
async def api_vector_sticker(
    prompt: str = Form(""),
    svg_code: str = Form(""),
    sizes: str = Form("512,1024,2048"),
    border_px: int = Form(16),
    sharpen: bool = Form(True),
    output_format: str = Form("png"),
):
    code = svg_code.strip()
    if not code:
        if not prompt.strip():
            raise HTTPException(status_code=400, detail="Vui lòng nhập mô tả hoặc mã SVG.")
        code = generate_svg_from_prompt(prompt)

    parsed_sizes = [int(p.strip()) for p in sizes.split(",") if p.strip().isdigit() and 128 <= int(p.strip()) <= 4096]
    if not parsed_sizes:
        parsed_sizes = [512, 1024]

    try:
        return render_svg_sticker(
            svg_code=code,
            sizes=parsed_sizes,
            border_px=border_px,
            sharpen=sharpen,
            output_format=output_format,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi render SVG: {exc}")


@app.post("/api/resize/batch")
async def api_resize_batch(
    files: list[UploadFile] = File(...),
    width: int = Form(240),
    height: int = Form(240),
    fit_mode: str = Form("contain"),
    output_format: str = Form("keep"),
    rename_pattern: str = Form("{name}_{w}x{h}"),
    start_index: int = Form(1),
    webp_quality: int = Form(90),
    sharpen: bool = Form(False),
    zip_name: str = Form(""),
):
    payload: list[tuple[str, bytes]] = []
    for f in files:
        if not f.filename:
            continue
        raw = await f.read()
        if raw:
            payload.append((f.filename, raw))

    if not payload:
        raise HTTPException(status_code=400, detail="Vui lòng chọn ít nhất 1 file GIF hoặc WebP hợp lệ.")

    try:
        result = batch_resize_animated(
            files=payload,
            width=width,
            height=height,
            fit_mode=fit_mode,
            output_format=output_format,
            rename_pattern=rename_pattern,
            start_index=start_index,
            webp_quality=webp_quality,
            sharpen=sharpen,
            zip_name=zip_name,
        )
        out_paths: list[Path] = result.pop("_output_paths", [])
        record_pipeline_run(
            pipeline_name="batch_resize_animated",
            model_key="pillow_lanczos",
            prompt_raw=f"pattern:{rename_pattern} ({width}x{height} {fit_mode})",
            params={
                "width": width,
                "height": height,
                "fit_mode": fit_mode,
                "output_format": output_format,
                "rename_pattern": rename_pattern,
                "start_index": start_index,
                "webp_quality": webp_quality,
                "sharpen": sharpen,
            },
            status="success",
            elapsed_sec=result.get("elapsed_sec"),
            output_count=int(result.get("success_count", 0)),
            output_files=out_paths,
            asset_type="animated_sticker",
            collection="resized",
            batch_id=result.get("batch_id"),
        )
        return result
    except Exception as exc:
        record_pipeline_run(
            pipeline_name="batch_resize_animated",
            model_key="pillow_lanczos",
            prompt_raw=f"pattern:{rename_pattern} ({width}x{height} {fit_mode})",
            status="failed",
            error_message=str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/resize/download-zip/{batch_id}")
async def download_resize_zip(batch_id: str):
    if not batch_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid batch_id")
    batch_dir = RESIZED_DIR / batch_id
    manifest_path = batch_dir / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy batch resize")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    zip_filename = manifest.get("zip_filename") or f"stickers_resized_{batch_id}.zip"
    zip_path = batch_dir / zip_filename
    if not zip_path.exists():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname in manifest.get("files", []):
                fpath = batch_dir / fname
                if fpath.exists():
                    zf.write(fpath, arcname=fname)
        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{zip_filename}"'},
        )
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=zip_filename,
    )


@app.post("/api/frames/extract")
async def api_frames_extract(
    file: UploadFile = File(...),
    output_format: str = Form("png"),
    every_n: int = Form(1),
    max_frames: int = Form(300),
    name_prefix: str = Form(""),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Vui lòng chọn file GIF, WebP hoặc MP4.")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="File tải lên rỗng.")

    try:
        result = extract_frames_to_zip(
            filename=file.filename,
            raw_bytes=raw,
            output_format=output_format,
            every_n=every_n,
            max_frames=max_frames,
            name_prefix=name_prefix,
        )
        record_pipeline_run(
            pipeline_name="extract_frames_zip",
            model_key="pillow+opencv",
            prompt_raw=f"{file.filename} (fmt={output_format}, every_n={every_n})",
            params={
                "source_format": result.get("source_format"),
                "output_format": output_format,
                "every_n": every_n,
                "max_frames": max_frames,
                "width": result.get("width"),
                "height": result.get("height"),
            },
            status="success",
            elapsed_sec=result.get("elapsed_sec"),
            raw_frames=result.get("total_source_frames"),
            total_frames=result.get("extracted_count"),
            output_count=int(result.get("extracted_count", 0)),
            batch_id=result.get("batch_id"),
        )
        return result
    except Exception as exc:
        record_pipeline_run(
            pipeline_name="extract_frames_zip",
            model_key="pillow+opencv",
            prompt_raw=f"{file.filename}",
            status="failed",
            error_message=str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/frames/download-zip/{batch_id}")
async def download_extracted_frames_zip(batch_id: str):
    if not batch_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid batch_id")
    batch_dir = EXTRACTED_FRAMES_DIR / batch_id
    manifest_path = batch_dir / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy batch tách frame")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    zip_filename = manifest.get("zip_filename") or f"frames_{batch_id}.zip"
    zip_path = batch_dir / zip_filename
    if not zip_path.exists():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname in manifest.get("files", []):
                fpath = batch_dir / fname
                if fpath.exists():
                    zf.write(fpath, arcname=fname)
        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{zip_filename}"'},
        )
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=zip_filename,
    )


@app.get("/api/sticker/download-zip/{batch_id}")
async def download_sticker_zip(batch_id: str):
    if not batch_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid batch_id")
    matched = list(STICKERS_DIR.glob(f"sticker_{batch_id}_*"))
    if not matched:
        raise HTTPException(status_code=404, detail="Không tìm thấy batch sticker")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in matched:
            zf.write(f, arcname=f.name)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="stickers_{batch_id}.zip"'},
    )


@app.post("/api/search/visual")
async def api_visual_search(
    keyword: str = Form(""),
    use_vlm: bool = Form(False),
    include_pinterest: bool = Form(True),
    include_web: bool = Form(True),
    min_similarity: float = Form(60.0),
    top_k: int = Form(20),
    reference_image: Optional[UploadFile] = File(None),
):
    if not keyword.strip() and (reference_image is None or not reference_image.filename):
        raise HTTPException(status_code=400, detail="Vui lòng nhập từ khoá hoặc tải lên ảnh mẫu.")

    ref_pil: Optional[Image.Image] = None
    if reference_image is not None and reference_image.filename:
        raw = await reference_image.read()
        ref_pil = Image.open(io.BytesIO(raw)).convert("RGB")

    # 1. AI Keyword Expansion
    if use_vlm:
        queries = expand_keywords_vlm(keyword, ref_pil, num_queries=5)
        # Unload VLM if needed to keep VRAM clean
        model_manager.unload_heavy_model()
    else:
        queries = expand_keywords_fast(keyword, ref_pil, num_queries=5)

    # 2. Scrape Pinterest & Web candidates
    search_id = uuid.uuid4().hex[:10]
    save_dir = SEARCH_CACHE_DIR / search_id
    save_dir.mkdir(parents=True, exist_ok=True)

    candidates = await search_and_download_candidates(
        queries=queries,
        include_pinterest=include_pinterest,
        include_web=include_web,
        per_query_limit=12,
        save_dir=save_dir,
    )

    # 3. AI Visual Comparison & Filtering
    if ref_pil is not None and candidates:
        ranked = rank_similar_images(
            reference_image=ref_pil,
            candidates=candidates,
            min_similarity=max(0.0, min(1.0, min_similarity / 100.0)),
            top_k=top_k,
        )
    else:
        ranked = [
            {k: v for k, v in c.items() if k != "pil_image"}
            for c in candidates[:top_k]
        ]

    # Save manifest of filtered images so ZIP download only includes the best matches
    manifest_path = save_dir / "manifest.json"
    manifest_path.write_text(json.dumps([r["filename"] for r in ranked]), encoding="utf-8")

    return {
        "search_id": search_id,
        "expanded_queries": queries,
        "total_scanned": len(candidates),
        "returned_count": len(ranked),
        "results": ranked,
    }


@app.get("/api/search/download-zip/{search_id}")
async def download_search_zip(search_id: str):
    if not search_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid search_id")
    save_dir = SEARCH_CACHE_DIR / search_id
    manifest_path = save_dir / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy kết quả tìm kiếm")

    filenames = json.loads(manifest_path.read_text(encoding="utf-8"))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in filenames:
            fpath = save_dir / fname
            if fpath.exists():
                zf.write(fpath, arcname=fname)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="ai_search_{search_id}.zip"'},
    )


@app.post("/api/video/generate")
async def api_video_generate(
    image: UploadFile = File(...),
    model_key: str = Form("svd-xt"),
    resolution: str = Form("hd"),
    num_frames: int = Form(25),
    num_inference_steps: int = Form(25),
    motion_bucket_id: int = Form(110),
    noise_aug_strength: float = Form(0.02),
    interp_factor: int = Form(2),
    fps: float = Form(16.0),
    loop_mode: str = Form("forward"),
    sharpen_amount: float = Form(0.2),
    crf: int = Form(17),
    seed: Optional[int] = Form(-1),
):
    if not image.filename:
        raise HTTPException(status_code=400, detail="Vui lòng tải lên 1 ảnh để chuyển sang video MP4.")
    raw = await image.read()
    try:
        pil_img = Image.open(io.BytesIO(raw))
        result = generate_video_from_image(
            image=pil_img,
            model_key=model_key,
            resolution=resolution,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            motion_bucket_id=motion_bucket_id,
            noise_aug_strength=noise_aug_strength,
            interp_factor=interp_factor,
            fps=fps,
            loop_mode=loop_mode,
            sharpen_amount=sharpen_amount,
            crf=crf,
            seed=seed,
        )
        out_paths = [
            BASE_DIR / result["files"][k].lstrip("/")
            for k in ("mp4", "preview")
            if k in result.get("files", {})
        ]
        record_pipeline_run(
            pipeline_name="image_to_video_mp4",
            model_key=result.get("model"),
            prompt_raw=f"i2v:{image.filename}",
            prompt_used=f"motion={motion_bucket_id},noise={noise_aug_strength},interp={interp_factor}x,loop={loop_mode}",
            seed=result.get("seed"),
            params={
                "resolution": resolution,
                "num_frames": num_frames,
                "steps": num_inference_steps,
                "motion_bucket_id": motion_bucket_id,
                "interp_factor": interp_factor,
                "fps": fps,
                "loop_mode": loop_mode,
                "crf": crf,
            },
            status="success",
            elapsed_sec=result.get("elapsed_sec"),
            output_count=len(out_paths),
            output_files=out_paths,
            asset_type="dataset_asset",
            collection="videos",
            batch_id=result.get("batch_id"),
            smoothness_score=result.get("smoothness_score"),
        )
        return result
    except Exception as exc:
        record_pipeline_run(
            pipeline_name="image_to_video_mp4",
            model_key=model_key,
            prompt_raw=f"i2v:{image.filename}",
            status="failed",
            error_message=str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc))


# ==================== DATA ENGINEERING CATALOG & ETL API ====================

@app.get("/api/data/summary")
async def api_data_summary():
    return get_analytics_summary()


@app.post("/api/data/scan")
async def api_data_scan():
    res = scan_and_ingest_library()
    record_pipeline_run(
        pipeline_name="library_etl_scan",
        model_key="sqlite+sha256+dhash",
        prompt_raw="scan stickers/ & outputs/",
        status="success",
        elapsed_sec=res["elapsed_sec"],
        output_count=res["scanned"],
    )
    res["summary"] = get_analytics_summary()
    return res


@app.get("/api/data/assets")
async def api_data_assets(
    asset_type: str = "",
    collection: str = "",
    q: str = "",
    only_corrupt: bool = False,
    limit: int = 120,
):
    rows = query_assets(
        asset_type=asset_type,
        collection=collection,
        q=q,
        only_corrupt=only_corrupt,
        limit=limit,
    )
    return {"count": len(rows), "assets": rows}


@app.get("/api/data/duplicates")
async def api_data_duplicates():
    return get_exact_duplicates()


@app.get("/api/data/export/csv")
async def api_data_export_csv():
    data = export_assets_csv()
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="sticker_catalog.csv"'},
    )


@app.get("/api/data/export/jsonl")
async def api_data_export_jsonl():
    data = export_assets_jsonl()
    return Response(
        content=data,
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="sticker_catalog.jsonl"'},
    )


@app.get("/api/data/export/runs-jsonl")
async def api_data_export_runs_jsonl():
    data = export_runs_jsonl()
    return Response(
        content=data,
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="pipeline_runs.jsonl"'},
    )
