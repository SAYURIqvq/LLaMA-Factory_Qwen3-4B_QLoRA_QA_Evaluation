"""
Model Download Script

Downloads Qwen3-4B model to local directory.
"""

import os
from pathlib import Path


def download_qwen3_4b():
    """
    Download Qwen3-4B model to models/baseline directory.
    Uses HuggingFace hub to download the model.
    """
    print("Downloading Qwen3-4B model...")
    print("=" * 60)
    
    # Set local model directory
    local_model_dir = Path("models/baseline/Qwen3-4B")
    local_model_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        from huggingface_hub import snapshot_download
        
        model_id = "Qwen/Qwen3-4B"
        
        print(f"Downloading {model_id} to {local_model_dir}...")
        print("This may take several minutes depending on your internet speed...")
        
        model_dir = snapshot_download(
            repo_id=model_id,
            local_dir=str(local_model_dir),
            local_dir_use_symlinks=False,
            resume_download=True
        )
        
        print("\n" + "=" * 60)
        print(f"Model downloaded successfully!")
        print(f"Model location: {model_dir}")
        print("=" * 60)
        
        # Save model path for reference
        model_path_file = Path("model_path.txt")
        model_path_file.write_text(str(local_model_dir))
        print(f"\nModel path saved to: {model_path_file}")
        
        return str(local_model_dir)
        
    except ImportError:
        print("\nError: huggingface_hub not installed")
        print("Please install it with: pip install huggingface_hub")
        raise
        
    except Exception as e:
        print(f"\nError downloading model: {e}")
        print("\nTroubleshooting:")
        print("1. Check your internet connection")
        print("2. Install huggingface_hub: pip install huggingface_hub")
        print("3. You may need HuggingFace token for some models")
        print("4. Or let LLaMA-Factory auto-download during training")
        raise


if __name__ == "__main__":
    download_qwen3_4b()
