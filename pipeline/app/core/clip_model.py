"""
clip_model.py -- GPU-Accelerated Video Segment Generator with Adaptive Frame-Rate Sampling

This module uses Farneback dense optical flow to compute per-frame motion magnitude,
then applies an adaptive sampling stride policy to select frames at a rate proportional
to scene activity. High-motion scenes are sampled densely (up to 10 FPS), static scenes
are sampled at 2 FPS. Every sampled frame becomes one output segment.

Architecture:
    VideoDecoderService            -- Bulk Decord-based frame decoding (CPU batch reads)
    OpticalFlowAnalyzer            -- Farneback flow magnitude computation (no spike detection)
    AdaptiveFrameSampler           -- Stride-based frame selection driven by flow magnitudes
    BatchInferenceEngine           -- Batched GPU inference for YOLO, CLIP ViT-L/14 and X-CLIP
    clip                           -- Orchestrator: loads models, drives the pipeline, produces segments

Adaptive stride policy (flow magnitude -> effective FPS):
    mag < 0.3   ->  2.0 FPS  (stride = fps * 0.5)    -- near-static
    mag < 1.0   ->  3.0 FPS  (stride = fps * 0.33)   -- slow motion
    mag < 2.0   ->  5.0 FPS  (stride = fps * 0.2)    -- moderate motion
    mag < 4.0   ->  8.0 FPS  (stride = fps * 0.125)  -- fast motion
    mag >= 4.0  -> 10.0 FPS  (stride = fps * 0.1)    -- very high motion

Model responsibilities (all GPU FP16, all 768-d output):
    CLIP ViT-L/14  -- spatial_embedding:   keyframe image -> 768-d via get_image_features()
    X-CLIP         -- temporial_embedding: 8-frame clip   -> 768-d via vision_model + visual_projection
    Both align with DB vector(768) columns and the CLIP ViT-L/14 text encoder in the search service.

Output schema is fully compatible with the video_segments DB table via pipeline.py:
    frame_idx, center_frame, start_time_ms, end_time_ms, duration_ms,
    motion_score, spatial_embedding, temporial_embedding,
    metadata, center_frame_path, center_frame_url.
"""

import os
import time
import math
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import (
    XCLIPModel,
    XCLIPProcessor,
    CLIPModel,
    CLIPProcessor,
)
from ultralytics import YOLO
from decord import VideoReader, cpu

from app.utils.logger import get_logger

logger = get_logger("Clip")

# ---------------------------------------------------------------------------
# Path resolution -- model weights live next to this file in ./models/
# ---------------------------------------------------------------------------
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_MODEL_BASE = os.path.join(_CURRENT_DIR, "models")

YOLO_LOCAL = os.path.join(_MODEL_BASE, "yolo26x.pt")
# CLIP ViT-L/14 (768-d native) used for spatial keyframe embeddings.
# Aligns with CLIP ViT-L/14 text encoder used in the search service.
CLIP_VIT_L14_DIR = os.path.join(_MODEL_BASE, "clip-vit-large-patch14")
# X-CLIP large (768-d) used for temporial 8-frame clip embeddings.
XCLIP_MODEL_DIR = os.path.join(_MODEL_BASE, "xclip-large-kinetics-600")

# Curated action labels for X-CLIP temporal labeling (Kinetics-style).
# Used to assign a human-readable action to each clip via text-video similarity.
_XCLIP_ACTION_LABELS = [
    "running", "walking", "sitting", "standing", "driving", "playing",
    "eating", "talking", "reading", "cycling", "swimming", "cooking",
    "working", "sleeping", "dancing", "jumping", "riding", "holding",
    "looking", "writing", "clapping", "waving", "carrying", "pushing",
    "pulling", "lifting", "throwing", "catching", "kicking", "running fast",
    "walking slowly", "sitting down", "standing up", "turning", "bending",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Resolution for the optical flow analysis thumbnails.
_FLOW_THUMB_W = 320
_FLOW_THUMB_H = 240

# X-CLIP and temporial clips use exactly 8 frames per clip.
_TEMP_NUM_FRAMES = 8

# Maximum YOLO batch size to cap VRAM spikes on very long / dense videos.
_YOLO_MAX_BATCH = int(os.environ.get("YOLO_MAX_BATCH", "64"))


class VideoDecoderService:
    """
    Wraps Decord's VideoReader to provide efficient batch-based frame decoding.

    Why Decord over OpenCV:
        - Native batch decoding via get_batch() avoids per-frame Python overhead
        - Thread-safe and deterministic seek
        - Returns NumPy arrays directly, reducing conversion cost
    """

    def __init__(self, file_path: str):
        """
        Initialize the decoder for a specific video file.

        Args:
            file_path: Absolute path to the video file on disk.

        Raises:
            FileNotFoundError: If the video file does not exist.
            RuntimeError: If Decord fails to open the container.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Video file not found: {file_path}")

        logger.info(f"[DECODE] Opening video container: {file_path}")

        # Decord CPU context avoids GPU-decode contention with inference models.
        self._vr = VideoReader(file_path, ctx=cpu(0))
        self.fps: float = self._vr.get_avg_fps()
        self.total_frames: int = len(self._vr)

        logger.info(
            f"[DECODE] Container opened: {self.total_frames} frames, "
            f"{self.fps:.2f} FPS, "
            f"duration={self.total_frames / self.fps:.2f}s"
        )

    def decode_range(self, start: int, end: int) -> np.ndarray:
        """
        Decode a contiguous range of frames as a single batch.

        Args:
            start: First frame index (inclusive).
            end:   Last frame index (exclusive).

        Returns:
            NumPy array of shape (N, H, W, 3) in RGB uint8.
        """
        clamped_end = min(end, self.total_frames)
        count = clamped_end - start
        logger.info(
            f"[DECODE] Batch-decoding frame range [{start}, {clamped_end}) "
            f"({count} frames)..."
        )

        indices = list(range(start, clamped_end))
        if not indices:
            logger.warning("[DECODE] Empty index range, returning zero frames.")
            return np.empty((0,), dtype=np.uint8)

        t0 = time.perf_counter()
        result = self._vr.get_batch(indices).asnumpy()
        elapsed = time.perf_counter() - t0

        logger.info(
            f"[DECODE] Decoded {result.shape[0]} frames "
            f"(shape={result.shape}) in {elapsed:.3f}s "
            f"({result.shape[0] / max(elapsed, 1e-6):.0f} frames/sec)"
        )
        return result

    def decode_indices(self, indices: List[int]) -> np.ndarray:
        """
        Decode an arbitrary set of frame indices in one call.

        Args:
            indices: List of integer frame indices.

        Returns:
            NumPy array of shape (N, H, W, 3) in RGB uint8.
        """
        safe = [i for i in indices if 0 <= i < self.total_frames]
        if not safe:
            logger.warning("[DECODE] All requested indices out of range, returning empty.")
            return np.empty((0,), dtype=np.uint8)

        logger.debug(f"[DECODE] Decoding {len(safe)} sparse indices...")
        return self._vr.get_batch(safe).asnumpy()


# ===================================================================
# OpticalFlowAnalyzer -- Farneback flow magnitude for every frame pair
# ===================================================================
class OpticalFlowAnalyzer:
    """
    Computes dense Farneback optical flow magnitude for every adjacent frame pair.

    Unlike the previous spike detector, this class does NOT perform thresholding
    or spike detection. It returns a raw magnitude array of length (N-1) that the
    AdaptiveFrameSampler uses to decide sampling strides.

    Flow is computed on downscaled grayscale thumbnails (320x240) to keep the
    per-frame cost under ~1ms on modern hardware.
    """

    @staticmethod
    def _to_flow_gray(frame_rgb: np.ndarray) -> np.ndarray:
        """
        Downscale an RGB frame to a grayscale thumbnail for optical flow.

        Args:
            frame_rgb: (H, W, 3) uint8 array in RGB order.

        Returns:
            (_FLOW_THUMB_H, _FLOW_THUMB_W) uint8 grayscale array.
        """
        small = cv2.resize(frame_rgb, (_FLOW_THUMB_W, _FLOW_THUMB_H))
        return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    @staticmethod
    def _compute_magnitude(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
        """
        Compute mean optical flow magnitude between two consecutive grayscale frames.

        Farneback parameters tuned for speed on downscaled thumbnails:
            pyr_scale=0.5, levels=1, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2

        Args:
            prev_gray: Previous frame grayscale thumbnail.
            curr_gray: Current frame grayscale thumbnail.

        Returns:
            Mean flow magnitude (pixels/frame) as a float.
        """
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale=0.5, levels=1, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        return float(np.mean(mag))

    def compute_all(self, frames: np.ndarray) -> np.ndarray:
        """
        Compute flow magnitude for every adjacent frame pair in the batch.

        Args:
            frames: (N, H, W, 3) uint8 RGB array.

        Returns:
            1-D NumPy float64 array of length N. Index 0 is set to 0.0 (no
            predecessor). Indices 1..N-1 hold the flow magnitude between
            frame[i-1] and frame[i].
        """
        num_frames = frames.shape[0]
        magnitudes = np.zeros(num_frames, dtype=np.float64)

        if num_frames < 2:
            logger.warning("[FLOW] Fewer than 2 frames, returning zero magnitudes.")
            return magnitudes

        logger.info(
            f"[FLOW] Computing Farneback optical flow for {num_frames} frames "
            f"(thumbnail={_FLOW_THUMB_W}x{_FLOW_THUMB_H})..."
        )

        # Pre-compute all grayscale thumbnails in one pass.
        t0 = time.perf_counter()
        grays = [self._to_flow_gray(frames[i]) for i in range(num_frames)]
        gray_elapsed = time.perf_counter() - t0
        logger.info(
            f"[FLOW] Grayscale conversion: {num_frames} frames in {gray_elapsed:.3f}s "
            f"({num_frames / max(gray_elapsed, 1e-6):.0f} frames/sec)"
        )

        # Compute flow magnitudes for every consecutive pair.
        progress_interval = max(1, num_frames // 4)
        t_flow = time.perf_counter()

        for i in range(1, num_frames):
            magnitudes[i] = self._compute_magnitude(grays[i - 1], grays[i])

            if i % progress_interval == 0:
                pct = (i / (num_frames - 1)) * 100
                logger.info(
                    f"[FLOW] Progress: {pct:.0f}% ({i}/{num_frames - 1} pairs computed)"
                )

        flow_elapsed = time.perf_counter() - t_flow
        logger.info(
            f"[FLOW] Optical flow complete: {num_frames - 1} pairs in {flow_elapsed:.3f}s "
            f"({(num_frames - 1) / max(flow_elapsed, 1e-6):.0f} pairs/sec)"
        )

        # Log magnitude distribution for diagnostics.
        nonzero = magnitudes[1:]
        if len(nonzero) > 0:
            logger.info(
                f"[FLOW] Magnitude stats: "
                f"min={nonzero.min():.4f}, max={nonzero.max():.4f}, "
                f"mean={nonzero.mean():.4f}, median={np.median(nonzero):.4f}"
            )

        return magnitudes


# ===================================================================
# AdaptiveFrameSampler -- Stride-based selection driven by flow
# ===================================================================
class AdaptiveFrameSampler:
    """
    Selects frames at a variable rate proportional to scene activity.

    The stride policy converts each frame's optical flow magnitude into an
    effective sampling FPS. High-motion frames are sampled densely, static
    frames are sampled sparsely. This avoids both redundant near-duplicate
    frames in static scenes and under-sampling in action-heavy scenes.

    Stride policy:
        mag < 0.3  ->  2.0 FPS  (stride = int(fps * 0.5))
        mag < 1.0  ->  3.0 FPS  (stride = int(fps * 0.33))
        mag < 2.0  ->  5.0 FPS  (stride = int(fps * 0.2))
        mag < 4.0  ->  8.0 FPS  (stride = int(fps * 0.125))
        mag >= 4.0 -> 10.0 FPS  (stride = int(fps * 0.1))
    """

    @staticmethod
    def _mag_to_stride(mag: float, fps: float) -> int:
        """
        Convert a flow magnitude value to a frame stride.

        The mapping follows a 5-tier policy where higher motion yields a
        smaller stride (more frequent sampling). The stride is always at
        least 1 to guarantee forward progress.

        Args:
            mag: Mean optical flow magnitude at the current frame.
            fps: Video frame rate (used to compute stride from target FPS).

        Returns:
            Integer stride (number of frames to advance).
        """
        if mag < 0.3:
            # Near-static: sample at 2 FPS (1 frame per 0.5s — 4x more coverage than before)
            stride = int(fps * 0.5)
        elif mag < 1.0:
            # Slow motion: sample at 3 FPS
            stride = int(fps * 0.33)
        elif mag < 2.0:
            # Moderate motion: sample at 5 FPS
            stride = int(fps * 0.2)
        elif mag < 4.0:
            # Fast motion: sample at 8 FPS
            stride = int(fps * 0.125)
        else:
            # Very high motion: sample at 10 FPS
            stride = int(fps * 0.1)

        return max(1, stride)

    def sample(
        self,
        magnitudes: np.ndarray,
        fps: float,
        start_idx: int,
    ) -> List[Tuple[int, float]]:
        """
        Walk through the magnitude array and select sample frames adaptively.

        Starting at frame 0 (local index), the sampler evaluates the flow
        magnitude at the current position, computes a stride from the policy,
        and jumps forward. The process repeats until the end of the array.

        Args:
            magnitudes: 1-D array of per-frame flow magnitudes (from OpticalFlowAnalyzer).
            fps:        Video frame rate.
            start_idx:  Absolute frame index of magnitudes[0] in the source video.

        Returns:
            List of (absolute_frame_idx, flow_magnitude) for each selected frame.
        """
        num_frames = len(magnitudes)
        if num_frames == 0:
            return []

        selected: List[Tuple[int, float]] = []
        i = 0

        logger.info(
            f"[SAMPLER] Starting adaptive frame selection: "
            f"{num_frames} frames, fps={fps:.2f}..."
        )

        while i < num_frames:
            mag = float(magnitudes[i])
            abs_idx = start_idx + i
            selected.append((abs_idx, mag))

            stride = self._mag_to_stride(mag, fps)
            i += stride

        logger.info(
            f"[SAMPLER] Selected {len(selected)} frames from {num_frames} total "
            f"(compression ratio: {num_frames / max(len(selected), 1):.1f}x)"
        )

        # Log stride distribution for diagnostics.
        if selected:
            mags = [m for _, m in selected]
            logger.info(
                f"[SAMPLER] Selected frame motion stats: "
                f"min={min(mags):.4f}, max={max(mags):.4f}, "
                f"mean={sum(mags) / len(mags):.4f}"
            )

        return selected


# ===================================================================
# BatchInferenceEngine -- Batched GPU inference for all models
# ===================================================================
class BatchInferenceEngine:
    """
    Encapsulates batched GPU forward passes for YOLO, CLIP ViT-L/14, and X-CLIP.

    Model responsibilities:
        CLIP ViT-L/14 -- spatial_embedding:   keyframe -> 768-d via get_image_features()
        X-CLIP        -- temporial_embedding: 8-frame clip -> 768-d via vision_model + visual_projection
        YOLO          -- object detection on keyframes

    Design rationale:
        - FP16 via torch.amp.autocast halves memory bandwidth and doubles throughput.
        - YOLO uses model.predict() for true batched inference without tracker overhead.
    """

    def __init__(
        self,
        yolo_model: YOLO,
        clip_model: CLIPModel,
        clip_processor: CLIPProcessor,
        xclip_model: XCLIPModel,
        xclip_processor: XCLIPProcessor,
        device: torch.device,
    ):
        """
        Args:
            yolo_model:      Loaded YOLO model instance.
            clip_model:      CLIP ViT-L/14 model on device in eval+half mode for spatial embeddings.
            clip_processor:  CLIPProcessor for keyframe preprocessing.
            xclip_model:     X-CLIP model on device in eval+half mode for temporial embeddings.
            xclip_processor: XCLIPProcessor for clip preprocessing.
            device:          Target CUDA device.
        """
        self._yolo = yolo_model
        self._clip_model = clip_model
        self._clip_proc = clip_processor
        self._xclip_model = xclip_model
        self._xclip_proc = xclip_processor
        self._device = device
        self._action_labels = None
        self._action_label_embeds = None

    def _get_xclip_action_label_embeddings(self) -> Tuple[List[str], torch.Tensor]:
        """
        Compute X-CLIP text embeddings for the action label list; cached after first call.
        Returns (list of label strings, tensor of shape (num_labels, 768) L2-normalized).
        """
        if self._action_labels is not None and self._action_label_embeds is not None:
            return self._action_labels, self._action_label_embeds
        labels = list(_XCLIP_ACTION_LABELS)
        try:
            text_inputs = self._xclip_proc.tokenizer(
                labels,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            text_inputs = {k: v.to(self._device) for k, v in text_inputs.items()}
            with torch.inference_mode(), torch.amp.autocast("cuda"):
                text_out = self._xclip_model.get_text_features(**text_inputs)
            if hasattr(text_out, "pooler_output") and text_out.pooler_output is not None:
                emb = text_out.pooler_output.float()
            else:
                emb = text_out.last_hidden_state[:, 0, :].float()
            if emb.dim() == 1:
                emb = emb.unsqueeze(0)
            if hasattr(self._xclip_model, "text_projection") and self._xclip_model.text_projection is not None:
                emb = self._xclip_model.text_projection(emb)
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            self._action_labels = labels
            self._action_label_embeds = emb
            logger.info("[X-CLIP] Cached %d action label embeddings for temporal labeling.", len(labels))
        except Exception as exc:
            logger.warning("[X-CLIP] Action label embedding failed, using placeholder: %s", exc)
            self._action_labels = ["action_id_0"]
            self._action_label_embeds = None
        return self._action_labels, self._action_label_embeds

    # ---------------------------------------------------------------
    # YOLO batched detection
    # ---------------------------------------------------------------
    def batch_yolo(
        self, keyframes_bgr: List[np.ndarray]
    ) -> List[List[Dict[str, Any]]]:
        """
        Run YOLO object detection on a batch of BGR keyframes.

        Uses model.predict() with half-precision for throughput.
        Falls back to sub-batching if the batch exceeds _YOLO_MAX_BATCH to
        prevent VRAM exhaustion on very long videos.

        Args:
            keyframes_bgr: List of (H, W, 3) uint8 BGR arrays.

        Returns:
            List of detection lists, one per input frame. Each detection is a
            dict with keys: bbox, class.
        """
        if not keyframes_bgr:
            logger.info("[YOLO] No keyframes to process, skipping.")
            return []

        total = len(keyframes_bgr)
        num_batches = math.ceil(total / _YOLO_MAX_BATCH)
        logger.info(
            f"[YOLO] Starting object detection: {total} keyframes "
            f"in {num_batches} sub-batch(es) (max_batch={_YOLO_MAX_BATCH}, FP16=True)..."
        )

        all_detections: List[List[Dict[str, Any]]] = []
        total_objects = 0

        t0 = time.perf_counter()
        for batch_idx, batch_start in enumerate(range(0, total, _YOLO_MAX_BATCH)):
            batch = keyframes_bgr[batch_start : batch_start + _YOLO_MAX_BATCH]
            logger.info(
                f"[YOLO] Sub-batch {batch_idx + 1}/{num_batches}: "
                f"{len(batch)} frames (frames {batch_start}-{batch_start + len(batch) - 1})..."
            )

            results = self._yolo.predict(
                batch, verbose=False, device=0, half=True,
            )

            for result in results:
                frame_dets: List[Dict[str, Any]] = []
                for box in result.boxes:
                    try:
                        frame_dets.append(
                            {
                                "bbox": box.xyxy[0].cpu().numpy().tolist(),
                                "class": self._yolo.names[int(box.cls[0])],
                                "confidence": round(float(box.conf[0]), 3),
                            }
                        )
                    except (IndexError, AttributeError):
                        pass
                total_objects += len(frame_dets)
                all_detections.append(frame_dets)

        elapsed = time.perf_counter() - t0
        logger.info(
            f"[YOLO] Detection complete: {total_objects} objects across "
            f"{total} keyframes in {elapsed:.3f}s "
            f"({total / max(elapsed, 1e-6):.1f} frames/sec)"
        )
        return all_detections

    # ---------------------------------------------------------------
    # X-CLIP batched temporial embeddings (and optional labels)
    # ---------------------------------------------------------------
    def batch_xclip(
        self, clips: List[List[Image.Image]]
    ) -> Tuple[List[List[float]], List[str]]:
        """
        Run X-CLIP one clip at a time to produce 768-d temporial embeddings.

        Processes each clip independently through vision_model.forward() with a flat
        (num_frames, C, H, W) input. The XCLIPVisionEncoder cross-frame message passing
        requires batch_size=1 so that batch_time // num_frames = 1 exactly. The pooler_output
        (CLS token, 1024-d) is projected to 768-d via visual_projection and L2-normalized.

        Args:
            clips: List of clips, each clip a list of 8 PIL Images.

        Returns:
            Tuple of (list of 768-d embedding lists, list of temporial label strings).
        """
        if not clips:
            logger.info("[X-CLIP] No clips to process, skipping temporial inference.")
            return [], []

        frames_per_clip = len(clips[0])

        logger.info(
            f"[X-CLIP] Starting temporial embedding: "
            f"{len(clips)} clips x {frames_per_clip} frames (GPU FP16, AMP autocast)..."
        )

        logger.info("[X-CLIP] Preprocessing frames through image_processor...")
        t_preprocess = time.perf_counter()

        # Pre-process every frame once: each frame -> (1, C, H, W) tensor.
        all_frames_flat = [frame for clip_frames in clips for frame in clip_frames]
        frame_tensors = []
        for frame in all_frames_flat:
            pv = self._xclip_proc.image_processor(images=[frame], return_tensors="pt")["pixel_values"]
            while pv.dim() > 4:
                pv = pv.squeeze(0)
            if pv.dim() == 3:
                pv = pv.unsqueeze(0)
            frame_tensors.append(pv)  # each is (1, C, H, W)

        preprocess_elapsed = time.perf_counter() - t_preprocess
        logger.info(
            f"[X-CLIP] Preprocessing done: {len(all_frames_flat)} frames "
            f"in {preprocess_elapsed:.3f}s"
        )

        logger.info("[X-CLIP] Running per-clip vision_model + visual_projection on GPU (AMP)...")
        t_forward = time.perf_counter()

        embeddings = []
        with torch.inference_mode(), torch.amp.autocast("cuda"):
            for clip_idx in range(len(clips)):
                # Build (frames_per_clip, C, H, W) for this clip — batch_size=1 internally.
                start = clip_idx * frames_per_clip
                clip_pv = torch.cat(
                    frame_tensors[start: start + frames_per_clip], dim=0
                ).to(self._device, dtype=torch.float16)

                # vision_model.forward() expects (N, C, H, W) where N = frames_per_clip.
                # With N = num_frames (8), XCLIPVisionEncoder sees batch_time=8, num_frames=8
                # so batch_size = 8 // 8 = 1, and the cross-frame reshape is always valid.
                vision_out = self._xclip_model.vision_model(
                    pixel_values=clip_pv, return_dict=True
                )
                # pooler_output is the post-layernorm CLS token: (frames_per_clip, 1024).
                cls_tokens = vision_out.pooler_output
                # visual_projection: (frames_per_clip, 1024) -> (frames_per_clip, 768).
                proj = self._xclip_model.visual_projection(cls_tokens)
                # Mean-pool across frames to get one 768-d vector per clip.
                pooled = proj.mean(dim=0).float()
                # L2-normalize for cosine similarity search.
                pooled = pooled / pooled.norm().clamp(min=1e-12)
                embeddings.append(pooled.cpu().numpy().tolist())

        action_labels_list, action_embeds = self._get_xclip_action_label_embeddings()
        if action_embeds is not None:
            action_embeds = action_embeds.to(self._device)
            labels = []
            for emb in embeddings:
                vec = torch.tensor(emb, dtype=torch.float32, device=self._device)
                sim = vec.unsqueeze(0) @ action_embeds.T
                idx = sim.squeeze(0).argmax().item()
                labels.append(action_labels_list[idx])
        else:
            labels = ["action_id_0"] * len(embeddings)

        forward_elapsed = time.perf_counter() - t_forward
        logger.info(
            f"[X-CLIP] Forward pass complete: {len(embeddings)} temporial embeddings (768-d) "
            f"in {forward_elapsed:.3f}s "
            f"({len(embeddings) / max(forward_elapsed, 1e-6):.1f} clips/sec)"
        )
        return embeddings, labels

    # ---------------------------------------------------------------
    # CLIP ViT-L/14 batched spatial embedding (keyframes)
    # ---------------------------------------------------------------
    def batch_vit(
        self, keyframes_pil: List[Image.Image]
    ) -> List[List[float]]:
        """
        Run CLIP ViT-L/14 on keyframe PIL Images to produce 768-d spatial embeddings.

        Uses CLIPModel.get_image_features() which natively outputs 768-d projected
        vectors (projection_dim=768 in CLIP ViT-L/14 config). All keyframes are
        batched together for a single GPU forward pass. Embeddings are L2-normalized
        for cosine similarity search alignment with DB vector(768) columns.

        Args:
            keyframes_pil: List of PIL Images (one per segment keyframe).

        Returns:
            List of 768-dimensional embedding vectors (as Python float lists).
        """
        if not keyframes_pil:
            logger.info("[CLIP] No keyframes to embed, skipping spatial inference.")
            return []

        logger.info(
            f"[CLIP] Starting spatial embedding: "
            f"{len(keyframes_pil)} keyframes via CLIP ViT-L/14 (GPU FP16, 768-d)..."
        )

        logger.info("[CLIP] Preprocessing keyframes through CLIPProcessor...")
        t_preprocess = time.perf_counter()

        # CLIPProcessor handles resizing, normalization and returns (N, C, H, W).
        inputs = self._clip_proc(
            images=keyframes_pil,
            return_tensors="pt",
            padding=True,
        )
        pixel_values = inputs["pixel_values"].to(self._device, dtype=torch.float16)

        preprocess_elapsed = time.perf_counter() - t_preprocess
        logger.info(
            f"[CLIP] Preprocessing done: shape={list(pixel_values.shape)}, "
            f"elapsed={preprocess_elapsed:.3f}s"
        )

        logger.info("[CLIP] Running get_image_features() on GPU (AMP)...")
        t_forward = time.perf_counter()

        with torch.inference_mode(), torch.amp.autocast("cuda"):
            # get_image_features() may return a plain tensor or a ModelOutput object
            # depending on the transformers version. Extract the actual tensor safely.
            raw = self._clip_model.get_image_features(pixel_values=pixel_values)
            if isinstance(raw, torch.Tensor):
                image_features = raw
            elif hasattr(raw, "image_embeds") and raw.image_embeds is not None:
                image_features = raw.image_embeds
            elif hasattr(raw, "pooler_output") and raw.pooler_output is not None:
                image_features = raw.pooler_output
            elif hasattr(raw, "last_hidden_state"):
                image_features = raw.last_hidden_state[:, 0, :]
            else:
                # Fallback: index as tuple (standard ModelOutput behaviour)
                image_features = raw[0]
            image_features = image_features.float()
            # L2-normalize for cosine similarity search.
            norm = image_features.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            image_features = image_features / norm
            embeddings = image_features.cpu().numpy().tolist()

        forward_elapsed = time.perf_counter() - t_forward
        logger.info(
            f"[CLIP] Forward pass complete: {len(embeddings)} spatial embeddings (768-d) "
            f"in {forward_elapsed:.3f}s "
            f"({len(embeddings) / max(forward_elapsed, 1e-6):.1f} frames/sec)"
        )
        return embeddings

# ===================================================================
# clip -- Public Orchestrator
# ===================================================================
class clip:
    """
    GPU-accelerated video segment generator with adaptive frame-rate sampling.

    Loads YOLO, CLIP ViT-L/14 and X-CLIP at construction time, then exposes
    process_super_chunk() to produce segments from a video file.

    Model responsibilities (all GPU FP16, all 768-d):
        CLIP ViT-L/14 -- spatial_embedding:   keyframe image -> 768-d
        X-CLIP        -- temporial_embedding: 8-frame clip   -> 768-d

    Sampling is driven by Farneback optical flow magnitude. Every sampled frame
    produces exactly one output segment.
    """

    def __init__(self):
        """
        Initialize all models onto the GPU.

        Raises:
            RuntimeError: If CUDA is not available (strict GPU-only policy).
        """
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Strict GPU mode enabled, but CUDA is not detected in the environment."
            )
        self._device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
        logger.info(
            f"[INIT] Initializing Strict GPU Pipeline on {gpu_name} "
            f"({gpu_mem_mb:.0f} MB VRAM)..."
        )

        # -- 1. YOLO --
        logger.info(f"[INIT] Stage 1/5: Loading YOLO from {YOLO_LOCAL}...")
        t0 = time.perf_counter()
        self._yolo_model = YOLO(YOLO_LOCAL)
        logger.info(f"[INIT] YOLO loaded in {time.perf_counter() - t0:.2f}s")

        # -- 2. CLIP ViT-L/14 (768-d native) for spatial keyframe embeddings --
        logger.info(f"[INIT] Stage 2/5: Loading CLIP ViT-L/14 from {CLIP_VIT_L14_DIR}...")
        t0 = time.perf_counter()
        self._clip_model, self._clip_processor = self._load_clip_vit_l14()
        logger.info(f"[INIT] CLIP ViT-L/14 loaded in {time.perf_counter() - t0:.2f}s")

        # -- 3. X-CLIP (768-d) for temporial 8-frame clip embeddings --
        logger.info(f"[INIT] Stage 3/5: Loading X-CLIP from {XCLIP_MODEL_DIR}...")
        t0 = time.perf_counter()
        self._xclip_model, self._xclip_processor = self._load_xclip()
        logger.info(f"[INIT] X-CLIP loaded in {time.perf_counter() - t0:.2f}s")

        # -- 4. Compose the batch inference engine --
        logger.info("[INIT] Stage 4/5: Composing BatchInferenceEngine...")
        self._engine = BatchInferenceEngine(
            yolo_model=self._yolo_model,
            clip_model=self._clip_model,
            clip_processor=self._clip_processor,
            xclip_model=self._xclip_model,
            xclip_processor=self._xclip_processor,
            device=self._device,
        )

        # -- 5. Optical flow analyzer + adaptive sampler --
        logger.info("[INIT] Stage 5/5: Initializing OpticalFlowAnalyzer and AdaptiveFrameSampler...")
        self._flow_analyzer = OpticalFlowAnalyzer()
        self._sampler = AdaptiveFrameSampler()

        vram_used_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        vram_reserved_mb = torch.cuda.memory_reserved() / (1024 ** 2)
        logger.info(
            f"[INIT] All models loaded. Pipeline ready. "
            f"VRAM used={vram_used_mb:.1f} MB, reserved={vram_reserved_mb:.1f} MB"
        )

    # ---------------------------------------------------------------
    # Model loaders (private)
    # ---------------------------------------------------------------
    def _load_clip_vit_l14(self) -> Tuple[CLIPModel, CLIPProcessor]:
        """
        Load CLIP ViT-L/14 for spatial keyframe embeddings (768-d native).

        CLIPModel.get_image_features() outputs 768-d projected vectors directly
        (projection_dim=768 in config). No sub-component access or dimension
        projection workarounds needed. Model is placed on GPU in eval + FP16 mode.

        Returns:
            Tuple of (CLIPModel, CLIPProcessor).

        Raises:
            RuntimeError: If the model directory is missing or load fails.
        """
        try:
            logger.info("[INIT] Loading CLIP ViT-L/14 from %s (local)...", CLIP_VIT_L14_DIR)
            model = CLIPModel.from_pretrained(CLIP_VIT_L14_DIR, local_files_only=True)
            processor = CLIPProcessor.from_pretrained(CLIP_VIT_L14_DIR, local_files_only=True)
            model.to(self._device).half().eval()
            logger.info("[INIT] CLIP ViT-L/14 moved to GPU (FP16, eval mode)")
            return model, processor
        except Exception as exc:
            logger.error("[INIT] CLIP ViT-L/14 load failed: %s", exc)
            raise

    def _load_xclip(self) -> Tuple[XCLIPModel, XCLIPProcessor]:
        """
        Load X-CLIP model and processor from local directory.
        Used for both spatial keyframe embeddings (1-frame clip) and temporial clip
        embeddings (8-frame clip). Both paths produce 768-d L2-normalized vectors.
        Model is placed on GPU in eval + half-precision mode.

        Returns:
            Tuple of (XCLIPModel, XCLIPProcessor).

        Raises:
            RuntimeError: If the model cannot be loaded.
        """
        try:
            logger.info("[INIT] Loading X-CLIP from %s (local)...", XCLIP_MODEL_DIR)
            model = XCLIPModel.from_pretrained(XCLIP_MODEL_DIR, local_files_only=True)
            processor = XCLIPProcessor.from_pretrained(XCLIP_MODEL_DIR, local_files_only=True)
            model.to(self._device).half().eval()
            logger.info("[INIT] X-CLIP moved to GPU (FP16, eval mode)")
            return model, processor
        except Exception as exc:
            logger.error("[INIT] X-CLIP load failed: %s", exc)
            raise


    # ---------------------------------------------------------------
    # Keyframe selection (sharpness heuristic)
    # ---------------------------------------------------------------
    @staticmethod
    def _select_keyframe(frames: List[Image.Image]) -> Image.Image:
        """
        Select the sharpest frame from a list using Laplacian variance.

        This avoids sending a blurry frame to YOLO / ViT where detail matters.

        Args:
            frames: List of PIL Images (typically 8 frames from one clip).

        Returns:
            The PIL Image with the highest Laplacian variance (sharpest).
        """
        best_frame = frames[0]
        best_var = -1.0

        for frame in frames:
            gray = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2GRAY)
            variance = cv2.Laplacian(gray, cv2.CV_64F).var()
            if variance > best_var:
                best_var = variance
                best_frame = frame

        return best_frame

    # ---------------------------------------------------------------
    # Main processing entry point
    # ---------------------------------------------------------------
    def process_super_chunk(
        self,
        file_path: str,
        start_time: float,
        end_time: Optional[float],
    ) -> List[Dict[str, Any]]:
        """
        Process a video file (or a time-bounded chunk) and return segments.

        Pipeline flow:
            1. Bulk-decode all frames in the requested time range via Decord.
            2. Compute Farneback optical flow magnitude for every adjacent pair.
            3. Run adaptive frame-rate sampling using the stride policy.
            4. For each selected frame, build an 8-frame temporial clip.
            5. Batch all keyframes through YOLO and X-CLIP (spatial).
            6. Batch all clips through X-CLIP for temporial embeddings.
            7. Assemble output dicts matching pipeline.py contract.

        Args:
            file_path:  Path to the video file.
            start_time: Start time in seconds.
            end_time:   End time in seconds (None = end of video).

        Returns:
            List of segment dicts with keys:
                frame_idx, center_frame, start_time_ms, end_time_ms,
                duration_ms, motion_score, spatial_embedding,
                temporial_embedding, metadata, center_frame_path,
                center_frame_url.
        """
        pipeline_t0 = time.perf_counter()
        logger.info("=" * 70)
        logger.info("[PIPELINE] Starting process_super_chunk")
        logger.info(f"[PIPELINE] Video file: {file_path}")
        logger.info(f"[PIPELINE] Time range: {start_time}s - {end_time or 'END'}s")
        logger.info("=" * 70)

        # -- Step 1: Initialize decoder and resolve frame range --
        logger.info("[PIPELINE] >> Stage 1/7: Initializing video decoder...")
        decoder = VideoDecoderService(file_path)
        fps = decoder.fps

        start_frame = int(start_time * fps)
        end_frame = (
            min(int(end_time * fps), decoder.total_frames)
            if end_time
            else decoder.total_frames
        )

        total_frame_count = end_frame - start_frame
        duration_sec = total_frame_count / fps if fps > 0 else 0
        logger.info(
            f"[PIPELINE] Frame range resolved: [{start_frame}, {end_frame}) "
            f"= {total_frame_count} frames ({duration_sec:.2f}s at {fps:.2f} FPS)"
        )

        if start_frame >= end_frame:
            logger.info("[PIPELINE] Empty frame range, returning no segments.")
            return []

        # -- Step 2: Bulk-decode all frames --
        logger.info("[PIPELINE] >> Stage 2/7: Bulk decoding frames via Decord...")
        t_decode = time.perf_counter()
        all_frames = decoder.decode_range(start_frame, end_frame)
        decode_elapsed = time.perf_counter() - t_decode
        logger.info(
            f"[PIPELINE] Decoding complete: {all_frames.shape[0]} frames "
            f"in {decode_elapsed:.3f}s"
        )

        if all_frames.shape[0] < 2:
            logger.info("[PIPELINE] Fewer than 2 frames decoded, returning no segments.")
            return []

        # -- Step 3: Compute optical flow magnitudes for all frames --
        logger.info("[PIPELINE] >> Stage 3/7: Computing optical flow magnitudes...")
        t_flow = time.perf_counter()
        magnitudes = self._flow_analyzer.compute_all(all_frames)
        flow_elapsed = time.perf_counter() - t_flow
        logger.info(
            f"[PIPELINE] Flow computation complete in {flow_elapsed:.3f}s"
        )

        # -- Step 4: Adaptive frame-rate sampling --
        logger.info("[PIPELINE] >> Stage 4/7: Running adaptive frame-rate sampling...")
        t_sample = time.perf_counter()
        selected = self._sampler.sample(magnitudes, fps, start_idx=start_frame)
        sample_elapsed = time.perf_counter() - t_sample
        logger.info(
            f"[PIPELINE] Sampling complete: {len(selected)} frames selected "
            f"from {total_frame_count} in {sample_elapsed:.3f}s"
        )

        if not selected:
            logger.info("[PIPELINE] No frames selected, returning no segments.")
            return []

        # -- Step 5: Extract clips and keyframes for each selected frame --
        logger.info(
            f"[PIPELINE] >> Stage 5/7: Extracting {len(selected)} clips "
            f"({_TEMP_NUM_FRAMES} frames each) and selecting keyframes..."
        )
        t_extract = time.perf_counter()

        clips_pil: List[List[Image.Image]] = []
        keyframes_pil: List[Image.Image] = []
        keyframes_bgr: List[np.ndarray] = []
        frame_metadata: List[Dict[str, Any]] = []

        num_local = all_frames.shape[0]

        for idx, (abs_frame_idx, flow_mag) in enumerate(selected):
            # Build an 8-frame clip centered on the selected frame.
            local_idx = abs_frame_idx - start_frame
            half = _TEMP_NUM_FRAMES // 2

            clip_local_start = max(0, local_idx - half)
            clip_local_end = clip_local_start + _TEMP_NUM_FRAMES

            # Clamp to valid range.
            if clip_local_end > num_local:
                clip_local_end = num_local
                clip_local_start = max(0, clip_local_end - _TEMP_NUM_FRAMES)

            clip_np = all_frames[clip_local_start:clip_local_end]

            # Pad with last frame if the clip is shorter than 8 frames (boundary case).
            if clip_np.shape[0] < _TEMP_NUM_FRAMES:
                pad_count = _TEMP_NUM_FRAMES - clip_np.shape[0]
                padding = np.repeat(clip_np[-1:], pad_count, axis=0)
                clip_np = np.concatenate([clip_np, padding], axis=0)
                logger.debug(
                    f"[CLIP] Frame #{idx + 1}: padded {pad_count} frames "
                    f"to reach {_TEMP_NUM_FRAMES} for X-CLIP"
                )

            # Convert to PIL for the HuggingFace processors.
            clip_pil = [Image.fromarray(clip_np[j]) for j in range(clip_np.shape[0])]
            clips_pil.append(clip_pil)

            # Select sharpest frame as the keyframe.
            keyframe = self._select_keyframe(clip_pil)
            keyframes_pil.append(keyframe)
            keyframes_bgr.append(
                cv2.cvtColor(np.array(keyframe), cv2.COLOR_RGB2BGR)
            )

            # Precompute timing metadata.
            ts_ms = (abs_frame_idx / fps) * 1000.0
            frame_duration_ms = (1.0 / fps) * 1000.0
            end_time_ms = ts_ms + frame_duration_ms

            frame_metadata.append(
                {
                    "abs_frame_idx": abs_frame_idx,
                    "start_time_ms": ts_ms,
                    "end_time_ms": end_time_ms,
                    "duration_ms": frame_duration_ms,
                    "flow_magnitude": flow_mag,
                    "center_frame": keyframe,
                }
            )

            logger.debug(
                f"[CLIP] Frame #{idx + 1}/{len(selected)}: "
                f"abs_idx={abs_frame_idx}, t={ts_ms:.0f}ms, "
                f"flow_mag={flow_mag:.4f}, "
                f"clip_local=[{clip_local_start}, {clip_local_end})"
            )

        extract_elapsed = time.perf_counter() - t_extract
        logger.info(
            f"[PIPELINE] Clip extraction and keyframe selection complete: "
            f"{len(clips_pil)} clips, {len(keyframes_pil)} keyframes "
            f"in {extract_elapsed:.3f}s"
        )

        # -- Step 6: Batched model inference --
        logger.info(
            f"[PIPELINE] >> Stage 6/7: Running batched GPU inference "
            f"({len(keyframes_bgr)} YOLO, {len(clips_pil)} X-CLIP, "
            f"{len(keyframes_pil)} ViT-H)..."
        )
        t_infer = time.perf_counter()

        logger.info("[PIPELINE] Running YOLO object detection...")
        t_yolo = time.perf_counter()
        all_detections = self._engine.batch_yolo(keyframes_bgr)
        yolo_elapsed = time.perf_counter() - t_yolo

        logger.info("[PIPELINE] Running X-CLIP temporial embeddings...")
        t_xclip = time.perf_counter()
        all_temporial_embeddings, all_temporial_labels = self._engine.batch_xclip(clips_pil)
        xclip_elapsed = time.perf_counter() - t_xclip

        logger.info("[PIPELINE] Running X-CLIP spatial embedding (768-d)...")
        t_vit = time.perf_counter()
        all_embeddings = self._engine.batch_vit(keyframes_pil)
        vit_elapsed = time.perf_counter() - t_vit

        total_infer = time.perf_counter() - t_infer
        logger.info(
            f"[PIPELINE] All inference complete in {total_infer:.3f}s "
            f"(YOLO={yolo_elapsed:.3f}s, X-CLIP={xclip_elapsed:.3f}s, "
            f"ViT-H={vit_elapsed:.3f}s)"
        )

        # -- Step 7: Assemble output segments --
        logger.info(
            f"[PIPELINE] >> Stage 7/7: Assembling {len(frame_metadata)} output segments..."
        )
        t_assembly = time.perf_counter()

        segments: List[Dict[str, Any]] = []

        for i, meta in enumerate(frame_metadata):
            # Resolve embeddings with safe fallback.
            spatial_emb = (
                all_embeddings[i] if i < len(all_embeddings) else [0.0] * 768
            )
            temporial_emb = (
                all_temporial_embeddings[i]
                if i < len(all_temporial_embeddings)
                else [0.0] * 768
            )
            temporial_label = (
                all_temporial_labels[i]
                if i < len(all_temporial_labels)
                else "action_id_0"
            )
            detections = (
                all_detections[i] if i < len(all_detections) else []
            )

            # Build metadata JSON matching pipeline.py expectations.
            # temporial_label is used by searchor for label boost and by frontend for display.
            metadata = {
                "detections": detections,
                "label": temporial_label,
                "temporial_label": temporial_label,
                "flow_magnitude": meta["flow_magnitude"],
            }

            # Build segment dict with exact key names expected by pipeline.py.
            seg = {
                "frame_idx": meta["abs_frame_idx"],
                "center_frame": meta["center_frame"],

                # Timing fields for DB INSERT.
                "start_time_ms": meta["start_time_ms"],
                "end_time_ms": meta["end_time_ms"],
                "duration_ms": meta["duration_ms"],
                "motion_score": meta["flow_magnitude"],

                # Paths set to None here; pipeline.py overwrites center_frame_path
                # after saving the JPEG to disk.
                "center_frame_path": None,
                "center_frame_url": None,

                # Embeddings: spatial and temporial both from X-CLIP (768-d each).
                "spatial_embedding": spatial_emb,
                "temporial_embedding": temporial_emb,

                # Metadata (pipeline.py calls json.dumps on this).
                "metadata": metadata,
            }

            segments.append(seg)

        assembly_elapsed = time.perf_counter() - t_assembly
        total_pipeline = time.perf_counter() - pipeline_t0

        vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        logger.info("=" * 70)
        logger.info(f"[PIPELINE] COMPLETE: {len(segments)} segments generated")
        logger.info(f"[PIPELINE] Total pipeline time: {total_pipeline:.3f}s")
        logger.info(
            f"[PIPELINE] Stage breakdown: "
            f"decode={decode_elapsed:.3f}s, flow={flow_elapsed:.3f}s, "
            f"sample={sample_elapsed:.3f}s, extract={extract_elapsed:.3f}s, "
            f"infer={total_infer:.3f}s, assemble={assembly_elapsed:.3f}s"
        )
        logger.info(
            f"[PIPELINE] GPU memory: current={vram_mb:.1f} MB, peak={peak_vram_mb:.1f} MB"
        )
        logger.info("=" * 70)

        return segments