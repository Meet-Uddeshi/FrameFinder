"""
download_openclip_vit_h.py -- Download OpenCLIP ViT-H-14 (text + image, same 1024-d space)
for aligned search. Saves to prompt_and_embeddings/models/openclip-vit-h-14 so pipeline and
prompt_and_embeddings can load it offline. Skips download if model weights already exist.
Run from prompt_and_embeddings: python scripts/download_openclip_vit_h.py

Requires: pip install open_clip torch
"""

import os
import sys
import json

# Allow running from prompt_and_embeddings or project root
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROMPT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROMPT_ROOT not in sys.path:
    sys.path.insert(0, _PROMPT_ROOT)

# OpenCLIP model name and pretrained tag (ViT-H-14, 1024-d joint embedding)
OPENCLIP_MODEL_NAME = "ViT-H-14"
OPENCLIP_PRETRAINED = "laion2b_s32b_b79k"
MODEL_DIR_NAME = "openclip-vit-h-14"
SAVE_DIR = os.path.join(_PROMPT_ROOT, "models", MODEL_DIR_NAME)
WEIGHTS_FILENAME = "openclip_model.pt"
CONFIG_FILENAME = "openclip_config.json"


def _model_already_downloaded(save_dir):
    """Return True if OpenCLIP weights file already exists."""
    weights_path = os.path.join(save_dir, WEIGHTS_FILENAME)
    return os.path.isfile(weights_path)


def main():
    print("Target path: %s" % SAVE_DIR)

    if _model_already_downloaded(SAVE_DIR):
        print("OpenCLIP model already downloaded (weights found). Skipping download.")
        print("To re-download, remove the folder or %s and run this script again." % WEIGHTS_FILENAME)
        return

    try:
        import torch
        import open_clip
    except ImportError as e:
        print("ERROR: open_clip and torch are required. Install with: pip install open_clip torch")
        sys.exit(1)

    print("Downloading OpenCLIP %s (%s) for text + image (1024-d)..." % (OPENCLIP_MODEL_NAME, OPENCLIP_PRETRAINED))
    os.makedirs(SAVE_DIR, exist_ok=True)

    # This downloads pretrained weights from the internet on first run
    model, _, _ = open_clip.create_model_and_transforms(
        OPENCLIP_MODEL_NAME,
        pretrained=OPENCLIP_PRETRAINED,
    )

    # Save state_dict for offline loading
    weights_path = os.path.join(SAVE_DIR, WEIGHTS_FILENAME)
    torch.save(model.state_dict(), weights_path)
    print("Saved weights to %s" % weights_path)

    # Save config so loaders know which architecture and can rebuild without pretrained
    config = {
        "model_name": OPENCLIP_MODEL_NAME,
        "pretrained": OPENCLIP_PRETRAINED,
        "embed_dim": 1024,
    }
    config_path = os.path.join(SAVE_DIR, CONFIG_FILENAME)
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print("Saved config to %s" % config_path)

    print("Done. Model saved at: %s" % SAVE_DIR)
    print("Use this path in pipeline (image encoder) and prompt_and_embeddings (text encoder) for aligned 1024-d search.")


if __name__ == "__main__":
    main()