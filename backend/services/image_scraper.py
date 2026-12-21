import asyncio
import hashlib
import io
import re
from pathlib import Path
from typing import List
from urllib.parse import quote_plus

import httpx
from bs4 import BeautifulSoup
from PIL import Image

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9,vi;q=0.8",
}


def _ddg_image_search(query: str, max_results: int = 15) -> List[dict]:
    """Search images via DuckDuckGo (supports site:pinterest.com and general web)."""
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        return []

    items = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.images(query, max_results=max_results):
                img_url = r.get("image") or r.get("thumbnail")
                if not img_url:
                    continue
                src_url = r.get("url", "")
                source = "Pinterest" if "pinterest." in (src_url + img_url).lower() else "Web"
                items.append({
                    "image_url": img_url,
                    "source_url": src_url,
                    "title": r.get("title", ""),
                    "source": source,
                    "matched_query": query,
                })
    except Exception:
        pass
    return items


async def _bing_image_search(client: httpx.AsyncClient, query: str, max_results: int = 15) -> List[dict]:
    """Fallback/supplemental image search via Bing Images HTML."""
    url = f"https://www.bing.com/images/search?q={quote_plus(query)}&form=HDRSC2"
    items = []
    try:
        resp = await client.get(url, headers=HEADERS, timeout=10.0)
        if resp.status_code != 200:
            return []
        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.select("a.iusc"):
            m_attr = a.get("m", "")
            murl = re.search(r'"murl":"([^"]+)"', m_attr)
            purl = re.search(r'"purl":"([^"]+)"', m_attr)
            t_attr = re.search(r'"t":"([^"]+)"', m_attr)
            if not murl:
                continue
            img_url = murl.group(1)
            src_url = purl.group(1) if purl else ""
            source = "Pinterest" if "pinterest." in (src_url + img_url).lower() else "Bing"
            items.append({
                "image_url": img_url,
                "source_url": src_url,
                "title": t_attr.group(1) if t_attr else "",
                "source": source,
                "matched_query": query,
            })
            if len(items) >= max_results:
                break
    except Exception:
        pass
    return items


async def search_and_download_candidates(
    queries: List[str],
    include_pinterest: bool = True,
    include_web: bool = True,
    per_query_limit: int = 12,
    save_dir: Path = None,
) -> List[dict]:
    """Search Pinterest & web sources across multiple queries, deduplicate, and download valid images."""
    search_tasks_queries: List[str] = []
    for q in queries:
        if include_pinterest:
            search_tasks_queries.append(f"site:pinterest.com {q}")
        if include_web:
            search_tasks_queries.append(q)

    raw_candidates: List[dict] = []
    # Run DuckDuckGo searches in thread pool
    loop = asyncio.get_running_loop()
    ddg_coros = [
        loop.run_in_executor(None, _ddg_image_search, sq, per_query_limit)
        for sq in search_tasks_queries
    ]
    ddg_results = await asyncio.gather(*ddg_coros, return_exceptions=True)
    for res in ddg_results:
        if isinstance(res, list):
            raw_candidates.extend(res)

    # Also query Bing if we got fewer than 20 candidates
    async with httpx.AsyncClient(follow_redirects=True, verify=False) as client:
        if len(raw_candidates) < 20:
            bing_coros = [
                _bing_image_search(client, sq, per_query_limit)
                for sq in search_tasks_queries[:6]
            ]
            bing_results = await asyncio.gather(*bing_coros, return_exceptions=True)
            for res in bing_results:
                if isinstance(res, list):
                    raw_candidates.extend(res)

        # Deduplicate by URL
        seen_urls = set()
        deduped = []
        for c in raw_candidates:
            u = c["image_url"]
            if u not in seen_urls:
                seen_urls.add(u)
                deduped.append(c)

        # Download images concurrently (cap at 60 to keep search fast)
        sem = asyncio.Semaphore(12)
        downloaded: List[dict] = []
        seen_hashes = set()

        async def _fetch_one(cand: dict, idx: int):
            async with sem:
                try:
                    resp = await client.get(cand["image_url"], headers=HEADERS, timeout=8.0)
                    if resp.status_code != 200 or len(resp.content) < 2048:
                        return
                    img = Image.open(io.BytesIO(resp.content))
                    if img.width < 120 or img.height < 120:
                        return
                    img_rgb = img.convert("RGB")
                    digest = hashlib.md5(img_rgb.resize((32, 32)).tobytes()).hexdigest()
                    if digest in seen_hashes:
                        return
                    seen_hashes.add(digest)

                    fname = f"cand_{idx:03d}_{digest[:8]}.png"
                    local_path = save_dir / fname
                    img_rgb.save(local_path, format="PNG")
                    downloaded.append({
                        **cand,
                        "filename": fname,
                        "local_url": f"/outputs/search_cache/{save_dir.name}/{fname}",
                        "width": img.width,
                        "height": img.height,
                        "pil_image": img_rgb,
                    })
                except Exception:
                    return

        await asyncio.gather(*[_fetch_one(c, i) for i, c in enumerate(deduped[:60])])
        return downloaded
