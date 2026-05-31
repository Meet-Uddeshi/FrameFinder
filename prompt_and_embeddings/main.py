"""
main.py -- Text Search Service API

FastAPI application that accepts text queries, splits them using spaCy POS tagging,
generates two separate CLIP ViT-L/14 embeddings (768-d each), and performs split-query
hybrid similarity search against video_segments:
    spatial_vector  -> compared vs spatial_embedding   (appearance/object focused)
    temporial_vector -> compared vs temporial_embedding (action/motion focused)

After vector similarity, YOLO confidence-weighted boost and temporial_label boost
are applied in Searchor to further improve ranking.

Architecture Role: Thin API gateway. Text encoding and query splitting are delegated
to TextEmbedder; hybrid database search with boosts is delegated to Searchor.

Runs on port 8002 by default.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from contextlib import asynccontextmanager
from dotenv import load_dotenv
import uvicorn
import os
import sys
import base64
import time
import io
from PIL import Image

# Load .env file BEFORE any module that uses os.getenv() for DB credentials.
# This ensures searchor.py picks up POSTGRES_HOST, POSTGRES_PASSWORD, etc.
_env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(_env_path)

# Ensure core is reachable
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.embedder import TextEmbedder
from core.searchor import Searchor
from core.logger import get_logger

logger = get_logger("SearchServiceAPI")

# Global singleton instances -- initialized once at startup.
embedder: Optional[TextEmbedder] = None
searchor: Optional[Searchor] = None


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Modern lifespan handler replacing the deprecated on_event('startup')."""
    global embedder, searchor
    t0 = time.perf_counter()
    logger.info("Initializing Search Service Components...")
    embedder = TextEmbedder()
    searchor = Searchor()
    elapsed = time.perf_counter() - t0
    logger.info(f"Search Service Initialization Complete in {elapsed:.2f}s.")
    yield
    # Shutdown: nothing to clean up currently.
    logger.info("Search Service shutting down.")


app = FastAPI(title="Text Search Service", version="2.0", lifespan=lifespan)

# Allow cross-origin requests from the frontend dev server.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    """
    Incoming search payload.

    Attributes:
        query:    Natural-language search string.
        video_id: Optional UUID. When set, only segments from this video are
                  searched. When omitted, the entire corpus is searched.
        limit:    Maximum number of results (default 5; use higher for "show more").
    """
    query: str
    video_id: Optional[str] = None
    limit: int = 5


def _read_frame_base64(frame_path: str):
    """
    Read a saved keyframe JPEG from disk and return its base64 string and dimensions.

    Dimensions (width, height) are needed by the frontend to correctly scale YOLO
    bounding boxes from original pixel coordinates to the displayed canvas size.

    Args:
        frame_path: Absolute or relative path to the keyframe JPEG.

    Returns:
        Tuple (base64_str, width, height). base64_str is None on failure,
        width and height are 0 on failure.
    """
    if not frame_path:
        return None, 0, 0

    try:
        if os.path.isfile(frame_path):
            with open(frame_path, "rb") as fh:
                raw = fh.read()
            b64 = base64.b64encode(raw).decode("utf-8")
            img = Image.open(io.BytesIO(raw))
            return b64, img.width, img.height
        else:
            logger.warning(f"Frame file not found: {frame_path}")
            return None, 0, 0
    except Exception as exc:
        logger.error(f"Failed to read frame file {frame_path}: {exc}")
        return None, 0, 0


@app.post("/search")
def search(req: SearchRequest):
    """
    Search video segments by text similarity.

    1. Generate a CLIP text embedding from the query.
    2. Run a pgvector cosine similarity search against stored video embeddings.
    3. For each result, read the saved keyframe from disk and include it as
       base64 in the response.

    Returns:
        { results: [ { video_id, start_time_ms, end_time_ms, score,
                        metadata, video_name, frame_base64 }, ... ] }
    """
    if not embedder or not searchor:
        logger.error("Service unavailable (still initializing)")
        raise HTTPException(status_code=503, detail="Service initializing")

    logger.info(
        f"Search query: '{req.query}' | video_id={req.video_id or 'all'} | limit={req.limit}"
    )

    try:
        # Step 1: Split query by POS and generate two separate embeddings.
        # spatial_vector  -> nouns/adjectives (e.g. "red car" from "red car moving fast")
        # temporial_vector -> verbs/adverbs   (e.g. "moving fast")
        # If spaCy is unavailable, both vectors are identical (full query fallback).
        t_embed = time.perf_counter()
        spatial_vector, temporial_vector = embedder.get_split_embeddings(req.query)
        embed_ms = (time.perf_counter() - t_embed) * 1000
        logger.info(
            f"Split embeddings generated in {embed_ms:.1f}ms "
            f"(spatial_dim={len(spatial_vector)}, temporial_dim={len(temporial_vector)})."
        )

        # Step 2: Search using separate spatial and temporial vectors.
        # Each vector is compared against its matching DB column for better accuracy.
        t_search = time.perf_counter()
        results = searchor.search(
            spatial_vector, temporial_vector,
            query_text=req.query, limit=req.limit, video_id=req.video_id
        )
        search_ms = (time.perf_counter() - t_search) * 1000
        logger.info(f"Found {len(results)} match(es) in {search_ms:.1f}ms. Attaching frame images...")

        # Step 3: Attach base64 frame images from saved keyframe files.
        t_frames = time.perf_counter()
        frames_found = 0
        for idx, res in enumerate(results):
            frame_path = res.get("center_frame_path")
            logger.debug(
                f"  Result {idx + 1}: score={res.get('score', 0):.4f} "
                f"range=[{res.get('start_time_ms', 0)}-{res.get('end_time_ms', 0)}ms] "
                f"frame={frame_path}"
            )
            b64, fw, fh = _read_frame_base64(frame_path)
            res["frame_base64"] = b64
            res["frame_width"] = fw
            res["frame_height"] = fh
            if b64:
                frames_found += 1

            # Convert millisecond timestamps to human-readable format for display.
            start_ms = res.get("start_time_ms", 0)
            end_ms = res.get("end_time_ms", 0)
            res["start_time_formatted"] = _ms_to_timestamp(start_ms)
            res["end_time_formatted"] = _ms_to_timestamp(end_ms)

        frame_ms = (time.perf_counter() - t_frames) * 1000
        total_ms = embed_ms + search_ms + frame_ms
        logger.info(
            f"Search complete: {len(results)} results, {frames_found} frames attached, "
            f"total={total_ms:.1f}ms (embed={embed_ms:.1f} + search={search_ms:.1f} + frames={frame_ms:.1f})"
        )
        return {"results": results}

    except Exception as exc:
        logger.error(f"Search failed: {exc}")
        raise HTTPException(status_code=500, detail="Search failed")


def _ms_to_timestamp(ms: int) -> str:
    """
    Convert milliseconds to a human-readable MM:SS.mmm timestamp.

    Args:
        ms: Time in milliseconds.

    Returns:
        Formatted string like "01:23.456".
    """
    total_seconds = ms / 1000
    minutes = int(total_seconds // 60)
    seconds = total_seconds % 60
    return f"{minutes:02d}:{seconds:06.3f}"


@app.get("/health")
def health_check():
    """Liveness probe for container orchestrators."""
    return {"status": "healthy", "service": "text_search", "version": "2.0"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)