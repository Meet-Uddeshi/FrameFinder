"""
download_xclip_action_recognition.py -- Download X-CLIP large (CLIP-family video action
recognition) from Hugging Face. Uses microsoft/xclip-large-patch14-kinetics-600.
Saves to pipeline/app/core/models/xclip-large-kinetics-600 for use by the pipeline.
Uses HF token from env HF_TOKEN or HUGGING_FACE_HUB_TOKEN or .env in pipeline root.
Skips download if model files already exist.
Run from pipeline: python scripts/download_xclip_action_recognition.py

Requires: pip install huggingface_hub
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PIPELINE_ROOT = os.path.dirname(_SCRIPT_DIR)

HF_REPO_ID = "microsoft/xclip-large-patch14-kinetics-600"
MODEL_DIR_NAME = "xclip-large-kinetics-600"
SAVE_DIR = os.path.join(_PIPELINE_ROOT, "app", "core", "models", MODEL_DIR_NAME)


def _get_hf_token():
    """Read Hugging Face token from env or .env in pipeline root."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(_PIPELINE_ROOT, ".env"))
        return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    except ImportError:
        pass
    return None


def _model_already_downloaded(save_dir):
    """Return True if config.json and at least one weight file exist."""
    if not os.path.isdir(save_dir):
        return False
    if not os.path.isfile(os.path.join(save_dir, "config.json")):
        return False
    for name in ("pytorch_model.bin", "model.safetensors"):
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
        print("X-CLIP large (action recognition) already downloaded. Skipping.")
        print("To re-download, remove the folder and run again.")
        return

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("ERROR: huggingface_hub required. Install with: pip install huggingface_hub")
        sys.exit(1)

    print("Downloading X-CLIP large (action recognition, CLIP-family) from %s" % HF_REPO_ID)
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
