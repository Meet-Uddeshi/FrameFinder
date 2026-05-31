import os
from huggingface_hub import snapshot_download, login
from ultralytics import YOLO
from dotenv import load_dotenv
# --- CONFIGURATION ---
# Replace with your actual token from https://huggingface.co/settings/tokens
HF_TOKEN = os.getenv("HF_TOKEN")   
MODEL_DIR = "./models"
os.makedirs(MODEL_DIR, exist_ok=True)

def download_all():
    print("--- Starting Local Model Downloads ---")
    
    # Authenticate with Hugging Face
    login(token=HF_TOKEN)

    # 1. TimeSformer-Large (Elite Tier)
    # Using fcakyon's large version as facebook only officially hosts base/hr
    print("\n[1/3] Downloading TimeSformer-Large...")
    snapshot_download(
        repo_id="fcakyon/timesformer-large-finetuned-k600",
        local_dir=os.path.join(MODEL_DIR, "timesformer"),
        local_dir_use_symlinks=False, # This will be ignored but kept for compatibility
        token=HF_TOKEN
    )

    # 2. YOLO26-X (2026 State-of-the-Art)
    print("\n[2/3] Downloading YOLO26-X...")
    # This downloads to the local folder directly via the YOLO class
    yolo_model = YOLO("yolo26x.pt") 
    target_yolo_path = os.path.join(MODEL_DIR, "yolo26x.pt")
    if os.path.exists("yolo26x.pt"):
        os.rename("yolo26x.pt", target_yolo_path)

    # 3. InternVideo2-1B (Elite Semantic Embedding)
    print("\n[3/3] Downloading InternVideo2-1B...")
    snapshot_download(
        repo_id="OpenGVLab/InternVideo2-Stage1-1B-224p-K400",
        local_dir=os.path.join(MODEL_DIR, "internvideo"),
        local_dir_use_symlinks=False,
        token=HF_TOKEN
    )

    print(f"\n✅ All elite models saved to {MODEL_BASE_PATH}")

if __name__ == "__main__":
    download_all()