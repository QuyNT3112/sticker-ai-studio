import csv
import hashlib
import io
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from backend.config import ANIMATED_STICKERS_DIR, BASE_DIR, OUTPUT_DIR, STICKERS_DIR

DB_PATH = OUTPUT_DIR / "catalog.db"
USER_STICKERS_DIR = BASE_DIR / "stickers"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}

_DB_LOCK = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    """Initialize SQLite catalog schema with indexes (idempotent)."""
    with _DB_LOCK:
        with _connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS assets (
                    id TEXT PRIMARY KEY,
                    asset_type TEXT NOT NULL,
                    collection TEXT NOT NULL,
                    batch_id TEXT,
                    filename TEXT NOT NULL,
                    rel_path TEXT NOT NULL UNIQUE,
                    format TEXT,
                    width INTEGER DEFAULT 0,
                    height INTEGER DEFAULT 0,
                    n_frames INTEGER DEFAULT 1,
                    fps REAL,
                    file_size_bytes INTEGER DEFAULT 0,
                    sha256 TEXT,
                    dhash TEXT,
                    is_corrupt INTEGER DEFAULT 0,
                    error_message TEXT,
                    source TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_assets_type ON assets(asset_type);
                CREATE INDEX IF NOT EXISTS idx_assets_collection ON assets(collection);
                CREATE INDEX IF NOT EXISTS idx_assets_sha256 ON assets(sha256);
                CREATE INDEX IF NOT EXISTS idx_assets_dhash ON assets(dhash);

                CREATE TABLE IF NOT EXISTS pipeline_runs (
                    run_id TEXT PRIMARY KEY,
                    pipeline_name TEXT NOT NULL,
                    model_key TEXT,
                    prompt_raw TEXT,
                    prompt_used TEXT,
                    seed INTEGER,
                    params_json TEXT,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    elapsed_sec REAL,
                    raw_frames INTEGER,
                    total_frames INTEGER,
                    smoothness_score REAL,
                    bad_frames_repaired INTEGER,
                    output_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_runs_pipeline ON pipeline_runs(pipeline_name);
                CREATE INDEX IF NOT EXISTS idx_runs_status ON pipeline_runs(status);
                CREATE INDEX IF NOT EXISTS idx_runs_created ON pipeline_runs(created_at DESC);
                """
            )


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute 64-bit perceptual difference hash (dHash) for near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten().tolist()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def _profile_image_file(path: Path) -> dict[str, Any]:
    """Validate and extract technical metadata from a single image/GIF/WebP file."""
    size_bytes = path.stat().st_size
    sha = _compute_sha256(path)
    meta: dict[str, Any] = {
        "file_size_bytes": size_bytes,
        "sha256": sha,
        "format": path.suffix.lstrip(".").lower(),
        "width": 0,
        "height": 0,
        "n_frames": 1,
        "fps": None,
        "dhash": None,
        "is_corrupt": 0,
        "error_message": None,
    }
    try:
        with Image.open(path) as im:
            meta["format"] = (im.format or meta["format"]).lower()
            meta["width"], meta["height"] = im.size
            n_frames = int(getattr(im, "n_frames", 1) or 1)
            meta["n_frames"] = n_frames
            duration = im.info.get("duration")
            if n_frames > 1 and isinstance(duration, (int, float)) and duration > 0:
                meta["fps"] = round(1000.0 / float(duration), 1)
            # Force pixel decode on frame 0 to catch truncated/corrupted files
            im.seek(0)
            frame0 = im.convert("RGBA")
            meta["dhash"] = _compute_dhash(frame0)
    except Exception as exc:
        meta["is_corrupt"] = 1
        meta["error_message"] = str(exc)[:240]
    return meta


def upsert_asset(
    path: Path,
    asset_type: str,
    collection: str,
    source: str,
    batch_id: Optional[str] = None,
) -> dict[str, Any]:
    """Profile a single asset file and upsert its record into the SQLite catalog."""
    init_db()
    resolved = path.resolve()
    rel_path = resolved.relative_to(BASE_DIR.resolve()).as_posix()
    meta = _profile_image_file(resolved)
    now = _utc_now()
    asset_id = hashlib.md5(rel_path.encode("utf-8")).hexdigest()[:12]

    with _DB_LOCK:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO assets (
                    id, asset_type, collection, batch_id, filename, rel_path,
                    format, width, height, n_frames, fps, file_size_bytes,
                    sha256, dhash, is_corrupt, error_message, source, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rel_path) DO UPDATE SET
                    asset_type=excluded.asset_type,
                    collection=excluded.collection,
                    batch_id=COALESCE(excluded.batch_id, assets.batch_id),
                    format=excluded.format,
                    width=excluded.width,
                    height=excluded.height,
                    n_frames=excluded.n_frames,
                    fps=excluded.fps,
                    file_size_bytes=excluded.file_size_bytes,
                    sha256=excluded.sha256,
                    dhash=excluded.dhash,
                    is_corrupt=excluded.is_corrupt,
                    error_message=excluded.error_message,
                    source=excluded.source,
                    updated_at=excluded.updated_at
                """,
                (
                    asset_id,
                    asset_type,
                    collection,
                    batch_id,
                    resolved.name,
                    rel_path,
                    meta["format"],
                    meta["width"],
                    meta["height"],
                    meta["n_frames"],
                    meta["fps"],
                    meta["file_size_bytes"],
                    meta["sha256"],
                    meta["dhash"],
                    meta["is_corrupt"],
                    meta["error_message"],
                    source,
                    now,
                    now,
                ),
            )
    return {"id": asset_id, "rel_path": rel_path, **meta}


def record_pipeline_run(
    pipeline_name: str,
    model_key: Optional[str] = None,
    prompt_raw: Optional[str] = None,
    prompt_used: Optional[str] = None,
    seed: Optional[int] = None,
    params: Optional[dict[str, Any]] = None,
    status: str = "success",
    error_message: Optional[str] = None,
    elapsed_sec: Optional[float] = None,
    raw_frames: Optional[int] = None,
    total_frames: Optional[int] = None,
    smoothness_score: Optional[float] = None,
    bad_frames_repaired: Optional[int] = None,
    output_count: int = 0,
    output_files: Optional[list[Path]] = None,
    asset_type: str = "generated",
    collection: str = "generated",
    batch_id: Optional[str] = None,
) -> str:
    """Record a pipeline execution log and index any produced output files."""
    init_db()
    run_id = uuid.uuid4().hex[:12]
    now = _utc_now()
    params_json = json.dumps(params or {}, ensure_ascii=False)

    with _DB_LOCK:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO pipeline_runs (
                    run_id, pipeline_name, model_key, prompt_raw, prompt_used,
                    seed, params_json, status, error_message, elapsed_sec,
                    raw_frames, total_frames, smoothness_score, bad_frames_repaired,
                    output_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    pipeline_name,
                    model_key,
                    prompt_raw,
                    prompt_used,
                    seed,
                    params_json,
                    status,
                    error_message,
                    elapsed_sec,
                    raw_frames,
                    total_frames,
                    smoothness_score,
                    bad_frames_repaired,
                    output_count,
                    now,
                ),
            )

    if output_files:
        for f in output_files:
            if f.exists() and f.suffix.lower() in IMAGE_EXTS:
                upsert_asset(
                    path=f,
                    asset_type=asset_type,
                    collection=collection,
                    source=pipeline_name,
                    batch_id=batch_id,
                )
    return run_id


def scan_and_ingest_library() -> dict[str, Any]:
    """Idempotent ETL job: scan stickers/ and outputs/ folders, profile every image/GIF,
    validate integrity, compute exact SHA-256 & perceptual dHash, and prune deleted files.
    """
    init_db()
    t0 = datetime.now(timezone.utc)
    roots = [
        (USER_STICKERS_DIR, "library_sticker", "user_library"),
        (STICKERS_DIR, "static_sticker", "generated_static"),
        (ANIMATED_STICKERS_DIR, "animated_sticker", "generated_animated"),
    ]

    scanned = 0
    corrupt = 0
    seen_paths: set[str] = set()

    for root, default_type, source in roots:
        if not root.exists():
            continue
        for f in root.rglob("*"):
            if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS:
                continue
            rel_parent = f.parent.relative_to(root).as_posix()
            collection = rel_parent if rel_parent != "." else root.name
            res = upsert_asset(path=f, asset_type=default_type, collection=collection, source=source)
            seen_paths.add(res["rel_path"])
            scanned += 1
            if res["is_corrupt"]:
                corrupt += 1

    # Also index any extra folders directly inside outputs/ (e.g. christmas_cookies_single_stickers)
    if OUTPUT_DIR.exists():
        skip_dirs = {STICKERS_DIR.name, ANIMATED_STICKERS_DIR.name, "search_cache", "uploads"}
        for sub in OUTPUT_DIR.iterdir():
            if not sub.is_dir() or sub.name in skip_dirs:
                continue
            for f in sub.rglob("*"):
                if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS:
                    continue
                res = upsert_asset(
                    path=f,
                    asset_type="dataset_asset",
                    collection=sub.name,
                    source="outputs_dataset",
                )
                seen_paths.add(res["rel_path"])
                scanned += 1
                if res["is_corrupt"]:
                    corrupt += 1

    # Remove stale records whose files no longer exist on disk
    pruned = 0
    with _DB_LOCK:
        with _connect() as conn:
            rows = conn.execute("SELECT rel_path FROM assets").fetchall()
            for r in rows:
                p = BASE_DIR / r["rel_path"]
                if not p.exists():
                    conn.execute("DELETE FROM assets WHERE rel_path = ?", (r["rel_path"],))
                    pruned += 1

    elapsed = round((datetime.now(timezone.utc) - t0).total_seconds(), 2)
    return {
        "scanned": scanned,
        "corrupt": corrupt,
        "pruned_stale": pruned,
        "elapsed_sec": elapsed,
        "summary": get_analytics_summary(),
    }


def get_exact_duplicates() -> dict[str, Any]:
    """Return groups of exact duplicate files based on SHA-256 hash."""
    init_db()
    with _connect() as conn:
        dup_hashes = conn.execute(
            """
            SELECT sha256, COUNT(*) AS cnt, MAX(file_size_bytes) AS unit_bytes
            FROM assets
            WHERE sha256 IS NOT NULL AND sha256 != ''
            GROUP BY sha256
            HAVING COUNT(*) > 1
            ORDER BY (COUNT(*) - 1) * MAX(file_size_bytes) DESC
            """
        ).fetchall()

        groups = []
        total_dup_files = 0
        reclaimable_bytes = 0
        for row in dup_hashes:
            items = conn.execute(
                """
                SELECT id, filename, rel_path, collection, asset_type, file_size_bytes, width, height, n_frames
                FROM assets
                WHERE sha256 = ?
                ORDER BY created_at ASC
                """,
                (row["sha256"],),
            ).fetchall()
            count = int(row["cnt"])
            unit = int(row["unit_bytes"] or 0)
            total_dup_files += count - 1
            reclaimable_bytes += (count - 1) * unit
            groups.append(
                {
                    "sha256": row["sha256"],
                    "count": count,
                    "reclaimable_kb": round(((count - 1) * unit) / 1024.0, 1),
                    "files": [dict(x) for x in items],
                }
            )

    return {
        "group_count": len(groups),
        "duplicate_file_count": total_dup_files,
        "reclaimable_mb": round(reclaimable_bytes / (1024.0 * 1024.0), 2),
        "groups": groups[:50],
    }


def get_analytics_summary() -> dict[str, Any]:
    """Return Data Engineering dashboard KPIs, pipeline metrics & storage breakdown."""
    init_db()
    with _connect() as conn:
        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total_assets,
                COALESCE(SUM(file_size_bytes), 0) AS total_bytes,
                COALESCE(SUM(CASE WHEN is_corrupt = 1 THEN 1 ELSE 0 END), 0) AS corrupt_assets,
                COALESCE(SUM(CASE WHEN n_frames > 1 THEN 1 ELSE 0 END), 0) AS animated_assets
            FROM assets
            """
        ).fetchone()

        by_type = [
            dict(r)
            for r in conn.execute(
                """
                SELECT asset_type, COUNT(*) AS count, ROUND(SUM(file_size_bytes) / 1048576.0, 2) AS size_mb
                FROM assets
                GROUP BY asset_type
                ORDER BY count DESC
                """
            ).fetchall()
        ]

        by_collection = [
            dict(r)
            for r in conn.execute(
                """
                SELECT collection, asset_type, COUNT(*) AS count,
                       ROUND(SUM(file_size_bytes) / 1048576.0, 2) AS size_mb,
                       SUM(CASE WHEN n_frames > 1 THEN 1 ELSE 0 END) AS animated_count
                FROM assets
                GROUP BY collection, asset_type
                ORDER BY count DESC
                LIMIT 20
                """
            ).fetchall()
        ]

        by_format = [
            dict(r)
            for r in conn.execute(
                """
                SELECT COALESCE(format, 'unknown') AS format, COUNT(*) AS count
                FROM assets
                GROUP BY format
                ORDER BY count DESC
                """
            ).fetchall()
        ]

        run_stats = [
            dict(r)
            for r in conn.execute(
                """
                SELECT
                    pipeline_name,
                    COALESCE(model_key, '-') AS model_key,
                    COUNT(*) AS total_runs,
                    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS success_runs,
                    ROUND(AVG(elapsed_sec), 2) AS avg_elapsed_sec,
                    ROUND(AVG(smoothness_score), 1) AS avg_smoothness,
                    COALESCE(SUM(bad_frames_repaired), 0) AS total_repaired_frames
                FROM pipeline_runs
                GROUP BY pipeline_name, model_key
                ORDER BY total_runs DESC
                """
            ).fetchall()
        ]

        recent_runs = [
            dict(r)
            for r in conn.execute(
                """
                SELECT run_id, pipeline_name, model_key, prompt_raw, status,
                       elapsed_sec, raw_frames, total_frames, smoothness_score,
                       bad_frames_repaired, output_count, created_at
                FROM pipeline_runs
                ORDER BY created_at DESC
                LIMIT 20
                """
            ).fetchall()
        ]

    dups = get_exact_duplicates()
    return {
        "total_assets": int(totals["total_assets"]),
        "animated_assets": int(totals["animated_assets"]),
        "corrupt_assets": int(totals["corrupt_assets"]),
        "total_mb": round(int(totals["total_bytes"]) / (1024.0 * 1024.0), 2),
        "duplicate_groups": dups["group_count"],
        "duplicate_files": dups["duplicate_file_count"],
        "reclaimable_mb": dups["reclaimable_mb"],
        "by_type": by_type,
        "by_collection": by_collection,
        "by_format": by_format,
        "pipeline_stats": run_stats,
        "recent_runs": recent_runs,
    }


def query_assets(
    asset_type: str = "",
    collection: str = "",
    q: str = "",
    only_corrupt: bool = False,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Query indexed assets with filtering & search."""
    init_db()
    limit = max(1, min(500, limit))
    clauses = []
    params: list[Any] = []
    if asset_type:
        clauses.append("asset_type = ?")
        params.append(asset_type)
    if collection:
        clauses.append("collection = ?")
        params.append(collection)
    if only_corrupt:
        clauses.append("is_corrupt = 1")
    if q.strip():
        like = f"%{q.strip()}%"
        clauses.append("(filename LIKE ? OR collection LIKE ? OR sha256 LIKE ?)")
        params.extend([like, like, like])

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT id, asset_type, collection, batch_id, filename, rel_path,
               format, width, height, n_frames, fps, file_size_bytes,
               sha256, dhash, is_corrupt, error_message, source, updated_at
        FROM assets
        {where}
        ORDER BY updated_at DESC
        LIMIT ?
    """
    params.append(limit)
    with _connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def export_assets_csv() -> bytes:
    """Export complete asset catalog as UTF-8 BOM CSV (Excel-friendly)."""
    rows = query_assets(limit=50000)
    cols = [
        "id", "asset_type", "collection", "filename", "rel_path", "format",
        "width", "height", "n_frames", "fps", "file_size_bytes",
        "sha256", "dhash", "is_corrupt", "source", "updated_at",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    return buf.getvalue().encode("utf-8-sig")


def export_assets_jsonl() -> bytes:
    """Export complete asset catalog as ML-ready JSONL."""
    rows = query_assets(limit=50000)
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def export_runs_jsonl() -> bytes:
    """Export pipeline execution audit log as JSONL."""
    init_db()
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM pipeline_runs ORDER BY created_at DESC").fetchall()
    lines = [json.dumps(dict(r), ensure_ascii=False) for r in rows]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
