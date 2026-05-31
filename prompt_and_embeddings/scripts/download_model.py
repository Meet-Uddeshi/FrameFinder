import os
from huggingface_hub import snapshot_download

def download_clip_model():
    model_name = "openai/clip-vit-large-patch14"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Target: prompt_and_embeddings/models/clip-vit-large-patch14
    target_dir = os.path.join(os.path.dirname(script_dir), "models", "clip-vit-large-patch14")
    
    print(f"Downloading {model_name} to {target_dir}...")
    
    try:
        snapshot_download(
            repo_id=model_name,
            local_dir=target_dir,
            local_dir_use_symlinks=False
        )
        print("Download Complete.")
    except Exception as e:
        print(f"Failed to download model: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    download_clip_model()
