"""
download_clip_vit_h_14.py -- Download CLIP ViT-H/14 (text + image, 1024-d) from Hugging Face.
Uses HF token from env HF_TOKEN or .env. Saves to prompt_and_embeddings/models/clip-vit-h-14.
Skips download if model files already exist. Run from prompt_and_embeddings:
  python scripts/download_clip_vit_h_14.py

Requires: pip install huggingface_hub
"""

import os
import sys

# Allow running from prompt_and_embeddings or project root
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROMPT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROMPT_ROOT not in sys.path:
    sys.path.insert(0, _PROMPT_ROOT)

# Hugging Face repo and local path
HF_REPO_ID = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
MODEL_DIR_NAME = "clip-vit-h-14"
SAVE_DIR = os.path.join(_PROMPT_ROOT, "models", MODEL_DIR_NAME)


def _get_hf_token():
    """Read Hugging Face token from HF_TOKEN env or .env in prompt_and_embeddings root."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(_PROMPT_ROOT, ".env"))
        return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    except ImportError:
        pass
    return None


def _model_already_downloaded(save_dir):
    """Return True if key model files exist."""
    if not os.path.isdir(save_dir):
        return False
    for name in ("model.safetensors", "open_clip_model.safetensors", "pytorch_model.bin"):
        if os.path.isfile(os.path.join(save_dir, name)):
            return True
    for name in os.listdir(save_dir):
        if name.startswith("model-") and name.endswith(".safetensors"):
            return True
    return False


def main():
    print("Target path: %s" % SAVE_DIR)
    token = _get_hf_token()
    if not token:
        print("WARNING: HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) not set. Some repos may require login.")
        print("Set in .env as HF_TOKEN=... or export HF_TOKEN=...")

    if _model_already_downloaded(SAVE_DIR):
        print("CLIP ViT-H/14 already downloaded. Skipping.")
        print("To re-download, remove the folder and run again.")
        return

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("ERROR: huggingface_hub required. Install with: pip install huggingface_hub")
        sys.exit(1)

    print("Downloading CLIP ViT-H/14 (text + image, 1024-d) from %s" % HF_REPO_ID)
    os.makedirs(SAVE_DIR, exist_ok=True)

    snapshot_download(
        repo_id=HF_REPO_ID,
        local_dir=SAVE_DIR,
        local_dir_use_symlinks=False,
        token=token,
    )

    if _model_already_downloaded(SAVE_DIR):
        print("Done. Model saved at: %s" % SAVE_DIR)
    else:
        print("WARNING: Download finished but no weight file found in %s" % SAVE_DIR)


if __name__ == "__main__":
    main()
