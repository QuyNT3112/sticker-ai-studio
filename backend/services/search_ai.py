import json
import re
from typing import List, Optional
import torch
import torch.nn.functional as F
from PIL import Image

from backend.services.model_manager import model_manager

STYLE_CANDIDATE_TAGS = [
    "cute chibi sticker",
    "kawaii cartoon illustration",
    "anime character sticker",
    "3d cute character render",
    "minimalist vector mascot",
    "funny meme reaction sticker",
    "pastel aesthetic drawing",
    "hand drawn doodle art",
    "cute animal mascot",
    "flat design emoji icon",
    "watercolor cute character",
    "pixel art character",
]


def expand_keywords_fast(
    keyword: str,
    reference_image: Optional[Image.Image] = None,
    num_queries: int = 5,
) -> List[str]:
    """Generate diverse search queries quickly using keyword templates + SigLIP zero-shot tags."""
    base = (keyword or "").strip()
    queries: List[str] = []

    if reference_image is not None:
        model, processor = model_manager.get_siglip()
        device = model_manager.device
        inputs = processor(
            text=STYLE_CANDIDATE_TAGS,
            images=reference_image.convert("RGB"),
            padding="max_length",
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.sigmoid(outputs.logits_per_image[0]).cpu().tolist()
        ranked_tags = [
            tag for tag, _ in sorted(zip(STYLE_CANDIDATE_TAGS, probs), key=lambda x: x[1], reverse=True)
        ]
        top_tags = ranked_tags[:3]
    else:
        top_tags = ["cute sticker", "chibi illustration", "kawaii vector"]

    if base:
        queries.append(base)
        queries.append(f"{base} sticker")
        for tag in top_tags:
            queries.append(f"{base} {tag}")
    else:
        for tag in top_tags:
            queries.append(tag)
        queries.append("cute kawaii sticker pack")

    # Deduplicate preserving order
    seen = set()
    unique = []
    for q in queries:
        qn = q.strip().lower()
        if qn and qn not in seen:
            seen.add(qn)
            unique.append(q.strip())
    return unique[:num_queries]


def expand_keywords_vlm(
    keyword: str,
    reference_image: Optional[Image.Image] = None,
    num_queries: int = 5,
) -> List[str]:
    """Use local Qwen2.5-VL-3B-Instruct to inspect reference image and generate diverse search queries."""
    vlm_bundle = model_manager.get_vlm()
    model = vlm_bundle["model"]
    processor = vlm_bundle["processor"]

    prompt_text = (
        f"User keyword: '{keyword or 'none'}'.\n"
        f"Generate exactly {num_queries} diverse English image search queries (suitable for Pinterest and Google/Bing) "
        f"to find visually similar stickers, characters, poses, or illustrations. "
        f"Return ONLY a JSON array of strings, nothing else."
    )

    content = []
    if reference_image is not None:
        content.append({"type": "image", "image": reference_image.convert("RGB")})
    content.append({"type": "text", "text": prompt_text})

    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [reference_image.convert("RGB")] if reference_image is not None else None
    inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=180, do_sample=False)

    trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    # Parse JSON array from VLM response
    match = re.search(r"\[.*\]", output_text, re.DOTALL)
    parsed: List[str] = []
    if match:
        try:
            items = json.loads(match.group(0))
            if isinstance(items, list):
                parsed = [str(x).strip() for x in items if str(x).strip()]
        except Exception:
            pass

    if not parsed:
        return expand_keywords_fast(keyword, reference_image, num_queries=num_queries)

    if keyword and keyword.strip().lower() not in [p.lower() for p in parsed]:
        parsed.insert(0, keyword.strip())
    return parsed[:num_queries]


def compute_image_embeddings(images: List[Image.Image], batch_size: int = 16) -> torch.Tensor:
    """Compute L2-normalized SigLIP embeddings for a list of PIL images."""
    model, processor = model_manager.get_siglip()
    device = model_manager.device
    all_feats = []

    for i in range(0, len(images), batch_size):
        batch = [im.convert("RGB") for im in images[i : i + batch_size]]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
            feats = F.normalize(feats, p=2, dim=-1)
        all_feats.append(feats.cpu())

    return torch.cat(all_feats, dim=0)


def rank_similar_images(
    reference_image: Image.Image,
    candidates: List[dict],
    min_similarity: float = 0.60,
    top_k: int = 24,
) -> List[dict]:
    """Compare candidate images against reference_image using SigLIP cosine similarity.
    Each candidate dict must have 'pil_image'. Returns filtered & sorted list.
    """
    if not candidates:
        return []

    ref_emb = compute_image_embeddings([reference_image])[0]
    cand_imgs = [c["pil_image"] for c in candidates]
    cand_embs = compute_image_embeddings(cand_imgs)

    # Cosine similarity in [-1, 1], typically [0.3, 0.98] for SigLIP
    sims = torch.matmul(cand_embs, ref_emb).tolist()

    results = []
    for cand, sim in zip(candidates, sims):
        score = max(0.0, min(1.0, float(sim)))
        if score >= min_similarity:
            item = {k: v for k, v in cand.items() if k != "pil_image"}
            item["similarity"] = round(score * 100, 1)
            results.append(item)

    results.sort(key=lambda x: x["similarity"], reverse=True)
    # If threshold was too strict and returned nothing, return top 6 best matches with a note
    if not results and candidates:
        fallback = []
        for cand, sim in zip(candidates, sims):
            item = {k: v for k, v in cand.items() if k != "pil_image"}
            item["similarity"] = round(max(0.0, min(1.0, float(sim))) * 100, 1)
            fallback.append(item)
        fallback.sort(key=lambda x: x["similarity"], reverse=True)
        return fallback[:min(6, top_k)]

    return results[:top_k]
