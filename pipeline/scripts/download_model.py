import torch
import open_clip
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(current_dir)) # pipeline/
sys.path.append(parent_dir)
def download_and_save_model():
    model_name = 'ViT-H-14'
    pretrained = 'laion2b_s32b_b79k'
    output_path = "pipeline/app/core/models/vit_h_14.pt"
    
    print(f"Downloading {model_name} ({pretrained})... This may take a while (approx 2.5GB).")
    
    # 1. Load Model (This will download to cache first)
    try:
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    except Exception as e:
        print(f"Error downloading model: {e}")
        return

    # 2. Save State Dict
    print(f"Saving weights to {os.path.abspath(output_path)}...")
    torch.save(model.state_dict(), output_path)
    print("Done!")

if __name__ == "__main__":
    download_and_save_model()
