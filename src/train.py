"""
Training Script for Qwen3-4B Medical Domain Fine-tuning

This script launches the LLaMA-Factory training process with optimized configuration
for the Huatuo26M-Lite Chinese medical QA dataset.
"""

import subprocess
import sys
from pathlib import Path


def train_model(config_path: str = "configs/qwen_4b_optimized.yaml"):
    """
    Launch model training using LLaMA-Factory CLI.
    
    Args:
        config_path: Path to training configuration YAML file
        
    Raises:
        subprocess.CalledProcessError: If training fails
    """
    print(f"Starting training with config: {config_path}")
    print("=" * 60)
    
    # Verify config file exists
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    # Execute training command
    cmd = f"llamafactory-cli train {config_path}"
    
    try:
        subprocess.run(cmd, shell=True, check=True)
        print("\n" + "=" * 60)
        print("Training completed successfully!")
        print("=" * 60)
    except subprocess.CalledProcessError as e:
        print(f"\nTraining failed with error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    # Allow custom config path from command line
    config = sys.argv[1] if len(sys.argv) > 1 else "configs/qwen_4b_optimized.yaml"
    train_model(config)
