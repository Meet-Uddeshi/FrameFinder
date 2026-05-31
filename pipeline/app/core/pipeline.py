"""
pipeline.py -- Headless Video Ingestion Orchestrator

This module connects the GPU-accelerated clip model to the database persistence layer.
It delegates all video analysis to the clip class and writes resulting segments
(embeddings, detections, labels) to the PostgreSQL video_segments table.

Architectural role: thin orchestrator. No business logic lives here; all computation
is delegated to clip_model.py and its internal service classes.

DB schema compatibility:
    videos(id, file_hash, file_path, status, created_at)
    video_segments(id, video_id, start_time_ms, end_time_ms, center_frame_path,
                   spatial_embedding, temporial_embedding, metadata, center_frame_url)
    video_chunks(id, video_id, chunk_index, start_time_sec, end_time_sec,
                 file_path, status, worker_id, error_message,
                 created_at, updated_at, start_time, end_time)
"""

import os
import sys
import time
import argparse
import json

import psycopg2
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv

# Force load environment from the pipeline root's .env file.
_current_dir = os.path.dirname(os.path.abspath(__file__))
_pipeline_root = os.path.dirname(os.path.dirname(_current_dir))
load_dotenv(dotenv_path=os.path.join(_pipeline_root, ".env"))

from app.utils.logger import get_logger
from app.core.clip_model import clip

logger = get_logger("HeadlessPipeline")


def process_video(
    video_id: str,
    file_path: str,
    start_time: float = 0.0,
    end_time: float = None,
    chunk_id: str = None,
) -> None:
    """
    End-to-end video ingestion: analyze the video and persist segments to the database.

    This function is intentionally thin. It instantiates the GPU pipeline,
    runs inference, and writes rows. All ML logic is handled by the clip class.

    On success the chunk row is marked COMPLETED and, if every chunk for the
    parent video is now COMPLETED, the video row is promoted to COMPLETED.
    On any uncaught error both the chunk and video are marked FAILED.

    The INSERT maps segment dict keys to the video_segments table columns:
        - spatial_embedding  <- super_embedding (768-dim float list)
        - temporial_embedding <- video_embedding (768-dim float list)
        - center_frame_path  <- saved JPEG path
        - metadata           <- JSON with detections and temporial label
        - center_frame_url   <- NULL (populated externally if needed)

    Args:
        video_id:   Unique identifier for the video in the database.
        file_path:  Absolute path to the video file on disk.
        start_time: Start offset in seconds (default 0).
        end_time:   End offset in seconds (None = process to end of file).
        chunk_id:   Identifier for the chunk being processed (optional).
    """
    logger.info("=" * 70)
    logger.info("[INGESTION] Starting video ingestion")
    logger.info(f"[INGESTION] Video ID:   {video_id}")
    logger.info(f"[INGESTION] Chunk ID:   {chunk_id or 'N/A'}")
    logger.info(f"[INGESTION] File path:  {file_path}")
    logger.info(f"[INGESTION] Time range: {start_time}s - {end_time or 'END'}s")
    logger.info("=" * 70)

    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise ValueError(
            "FATAL: DATABASE_URL is completely missing from the environment."
        )
    logger.info("[INGESTION] DATABASE_URL validated (present in environment).")

    # -- Stage 1: Initialize GPU pipeline --
    logger.info("[INGESTION] >> Stage 1/4: Initializing GPU pipeline...")
    try:
        t0 = time.perf_counter()
        pipeline = clip()
        init_elapsed = time.perf_counter() - t0
        logger.info(f"[INGESTION] Pipeline initialized in {init_elapsed:.2f}s")
    except Exception as exc:
        logger.error(f"[INGESTION] Pipeline initialization failed: {exc}")
        _mark_failed(db_url, video_id, chunk_id, str(exc))
        return

    conn = None
    try:
        # -- Stage 2: Run inference --
        logger.info("[INGESTION] >> Stage 2/4: Running GPU inference...")
        t_infer = time.perf_counter()
        segments = pipeline.process_super_chunk(file_path, start_time, end_time)
        infer_elapsed = time.perf_counter() - t_infer
        logger.info(
            f"[INGESTION] Inference complete: {len(segments)} segments "
            f"in {infer_elapsed:.3f}s"
        )

        if not segments:
            logger.info("[INGESTION] No segments produced, skipping database write.")
            # Still mark the chunk as completed even if no segments were produced,
            # because the pipeline ran without error.
            _mark_chunk_completed(db_url, video_id, chunk_id)
            return

        # -- Stage 3: Save keyframes to disk --
        logger.info(
            f"[INGESTION] >> Stage 3/4: Saving {len(segments)} keyframes to disk..."
        )
        t_save = time.perf_counter()

        conn = psycopg2.connect(db_url)
        register_vector(conn)
        cur = conn.cursor()
        logger.info("[INGESTION] Database connection established.")

        # Resolve frame storage path relative to the project root.
        # Each video gets its own subfolder named after the video_id
        # so it is easy to identify which frames belong to which video.
        project_root = os.path.dirname(_pipeline_root)
        frames_root = os.path.join(project_root, "backend", "storage", "frames")

        video_frames_dir = os.path.join(frames_root, str(video_id))
        os.makedirs(video_frames_dir, exist_ok=True)
        logger.info(f"[INGESTION] Frame storage directory: {video_frames_dir}")

        # Column names match the video_segments table.
        # Note: the table uses "temporial_embedding" (with typo) as the column name.
        # center_frame_path stores the absolute disk path to the saved keyframe JPEG.
        # frame_id stores the keyframe index within the video.
        insert_query = """
           INSERT INTO video_segments
                (video_id, start_time_ms, end_time_ms, frame_id, center_frame_path,
                    spatial_embedding, temporial_embedding, duration_ms, motion_score, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """

        rows = []
        for seg_idx, seg in enumerate(segments):
            frame_name = f"frame_{seg['frame_idx']}.jpg"
            frame_path = os.path.join(video_frames_dir, frame_name)
            seg["center_frame"].save(frame_path)
            logger.debug(
                f"[FRAMES] Saved keyframe {seg_idx + 1}/{len(segments)}: "
                f"{video_id}/{frame_name}"
            )

            rows.append(
               (
                    video_id,                                # 1  video_id
                    seg["start_time_ms"],                    # 2  start_time_ms
                    seg["end_time_ms"],                      # 3  end_time_ms
                    seg["frame_idx"],                        # 4  frame_id
                    frame_path,                              # 5  center_frame_path
                    seg["spatial_embedding"],                # 6  spatial_embedding
                    seg["temporial_embedding"],              # 7  temporial_embedding
                    seg["duration_ms"],                      # 8  duration_ms
                    seg["motion_score"],                     # 9  motion_score
                    json.dumps(seg["metadata"]),             # 10 metadata
                )
           )
        save_elapsed = time.perf_counter() - t_save
        logger.info(
            f"[INGESTION] Keyframe save complete: {len(rows)} frames in {save_elapsed:.3f}s"
        )

        # -- Stage 4: Insert rows into database --
        logger.info(
            f"[INGESTION] >> Stage 4/4: Inserting {len(rows)} rows into video_segments..."
        )
        t_db = time.perf_counter()

        cur.executemany(insert_query, rows)
        conn.commit()

        db_elapsed = time.perf_counter() - t_db
        logger.info(
            f"[INGESTION] Database write complete: {len(rows)} rows committed "
            f"in {db_elapsed:.3f}s"
        )

        logger.info("=" * 70)
        logger.info(
            f"[INGESTION] COMPLETE: Ingested {len(rows)} segments for video {video_id}"
        )
        logger.info("=" * 70)

        # Mark this chunk as completed and check if the entire video is done.
        _mark_chunk_completed(db_url, video_id, chunk_id)

    except Exception as exc:
        logger.error(f"[INGESTION] Process failed: {exc}")
        _mark_failed(db_url, video_id, chunk_id, str(exc))
    finally:
        if conn:
            conn.close()
            logger.info("[INGESTION] Database connection closed.")


def _mark_chunk_completed(db_url: str, video_id: str, chunk_id: str = None) -> None:
    """
    Mark a chunk as COMPLETED and promote the video to COMPLETED
    if all of its chunks have finished processing.

    This keeps status management centralized in the pipeline, which is the
    only component that knows when GPU processing actually finishes.

    Args:
        db_url:   PostgreSQL connection string.
        video_id: Parent video identifier.
        chunk_id: Chunk identifier (may be None for CLI runs).
    """
    conn = None
    try:
        conn = psycopg2.connect(db_url)
        cur = conn.cursor()

        if chunk_id:
            cur.execute(
                "UPDATE video_chunks SET status = 'COMPLETED', updated_at = NOW() "
                "WHERE id = %s",
                (chunk_id,),
            )
            logger.info(f"[STATUS] Chunk {chunk_id} marked COMPLETED")

        # Check whether every chunk for this video is now COMPLETED.
        cur.execute(
            "SELECT COUNT(*) FROM video_chunks "
            "WHERE video_id = %s AND status != 'COMPLETED'",
            (video_id,),
        )
        remaining = cur.fetchone()[0]

        if remaining == 0:
            cur.execute(
                "UPDATE videos SET status = 'COMPLETED' WHERE id = %s",
                (video_id,),
            )
            logger.info(
                f"[STATUS] All chunks done -- Video {video_id} marked COMPLETED"
            )
        else:
            # At least one chunk is still running; keep video in PROCESSING.
            cur.execute(
                "UPDATE videos SET status = 'PROCESSING' WHERE id = %s "
                "AND status != 'FAILED'",
                (video_id,),
            )
            logger.info(
                f"[STATUS] Video {video_id} still processing "
                f"({remaining} chunk(s) remaining)"
            )

        conn.commit()
    except Exception as exc:
        logger.error(f"[STATUS] Failed to update completion status: {exc}")
    finally:
        if conn:
            conn.close()


def _mark_failed(
    db_url: str, video_id: str, chunk_id: str = None, reason: str = ""
) -> None:
    """
    Mark a chunk and its parent video as FAILED.

    Called when an unrecoverable error occurs during pipeline processing.
    The error reason is logged but not written to the database to avoid
    leaking internal details.

    Args:
        db_url:   PostgreSQL connection string.
        video_id: Parent video identifier.
        chunk_id: Chunk identifier (may be None for CLI runs).
        reason:   Human-readable error description (logged only, not stored).
    """
    conn = None
    try:
        conn = psycopg2.connect(db_url)
        cur = conn.cursor()

        if chunk_id:
            cur.execute(
                "UPDATE video_chunks SET status = 'FAILED', updated_at = NOW() "
                "WHERE id = %s",
                (chunk_id,),
            )
            logger.info(f"[STATUS] Chunk {chunk_id} marked FAILED")

        cur.execute(
            "UPDATE videos SET status = 'FAILED' WHERE id = %s",
            (video_id,),
        )
        logger.info(f"[STATUS] Video {video_id} marked FAILED (reason: {reason})")

        conn.commit()
    except Exception as exc:
        logger.error(f"[STATUS] Failed to update FAILED status: {exc}")
    finally:
        if conn:
            conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Headless video ingestion pipeline (CLI entry point)"
    )
    parser.add_argument("--video_id", required=True, help="Unique video identifier")
    parser.add_argument("--file_path", required=True, help="Path to video file")
    parser.add_argument("--start_time", type=float, default=0.0)
    parser.add_argument("--end_time", type=float, default=None)
    parser.add_argument("--chunk_id", type=str, default=None)
    args = parser.parse_args()
    process_video(
        args.video_id, args.file_path, args.start_time, args.end_time, args.chunk_id
    )