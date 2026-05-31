"""
config.py -- Application settings for prompt_and_embeddings search service.

Uses CLIP ViT-L/14 as the text encoder (768-d output). All vector dimensions
are centrally set to 768 via VECTOR_DIM to match the database vector columns.

SEARCHING_TECHNIQUE controls how similarity scores are computed in Searchor:
    - "cosine"  : Standard cosine similarity via pgvector <=> operator.
                  Score = 1 - cosine_distance. Range: [-1, 1], typically [0, 1].
    - "softmax" : Cosine similarities are computed first, then softmax is applied
                  across all candidate scores to produce a probability distribution.
                  Scores then sum to 1.0 and the highest-scoring segment is clearly
                  dominant. Best for ranking when relative differences matter.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal
import os

# Base directory is the prompt_and_embeddings root.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Point to the CLIP ViT-L/14 model already downloaded by the pipeline (768-d).
# Override with MODEL_PATH in .env if needed.
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(BASE_DIR), "pipeline", "app", "core", "models", "clip-vit-large-patch14"
)


class Settings(BaseSettings):
    # CLIP ViT-L/14 text encoder path; produces 768-d text embeddings.
    MODEL_PATH: str = DEFAULT_MODEL_PATH
    DEVICE: str = "cuda"
    # Central vector dimension: must match DB vector(768) columns and CLIP projection_dim.
    VECTOR_DIM: int = 768
    # Weight for hybrid search: combined_score = alpha * sim_spatial + (1-alpha) * sim_temporial
    HYBRID_ALPHA: float = 0.8
    SIMILARITY_THRESHOLD: float = 0.0
    # Similarity technique: "cosine" (default) or "softmax".
    # cosine  -> direct cosine similarity scores.
    # softmax -> softmax normalisation applied across candidate scores after cosine computation.
    SEARCHING_TECHNIQUE: Literal["cosine", "softmax"] = "cosine"
    # Pydantic ignores database-related .env variables so the app does not crash on startup.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()