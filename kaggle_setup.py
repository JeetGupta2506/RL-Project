#!/usr/bin/env python3
"""
Kaggle Setup Script for RLVR-Decomposed
Adapts the training pipeline for Kaggle GPU constraints
"""

import os
import subprocess
import sys
from pathlib import Path

def setup_kaggle_environment():
    """Setup environment for Kaggle with GPU constraints"""
    
    print("🚀 Setting up RLVR-Decomposed for Kaggle")
    
    # Install core dependencies
    print("📦 Installing dependencies...")
    subprocess.run([
        sys.executable, "-m", "pip", "install", 
        "torch>=2.0.0",
        "transformers>=4.30.0", 
        "vllm==0.8.2",
        "ray>=2.10",
        "datasets",
        "numpy",
        "pandas",
        "pyarrow",
        "wandb",
        "accelerate",
        "fire",
        "latex2sympy2",
        "tensordict==0.7.2"
    ], check=True)
    
    # Install VERL framework
    print("🔧 Installing VERL framework...")
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-e", "."
    ], check=True)
    
    # Create necessary directories
    print("📁 Creating directories...")
    directories = [
        "./data/math",
        "./data/aime2025", 
        "./data/amc23",
        "./checkpoints",
        "./evaluation_results"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"  ✅ Created: {directory}")
    
    # Setup Kaggle-specific environment variables
    print("🔧 Setting Kaggle environment variables...")
    os.environ.update({
        'RAY_DEDUP_LOGS': '0',
        'CUDA_VISIBLE_DEVICES': '0',  # Kaggle typically has 1 GPU
        'TOKENIZERS_PARALLELISM': 'false',
        'WANDB_MODE': 'disabled'  # Disable wandb for Kaggle
    })
    
    print("✅ Kaggle environment setup complete!")

def check_kaggle_gpu():
    """Check GPU availability on Kaggle"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"🎯 GPU Detected: {gpu_name}")
            print(f"💾 GPU Memory: {gpu_memory:.1f} GB")
            return True, gpu_memory
        else:
            print("❌ No GPU detected on Kaggle")
            return False, 0
    except ImportError:
        print("❌ PyTorch not installed")
        return False, 0

def create_kaggle_config():
    """Create Kaggle-optimized configuration"""
    
    gpu_available, gpu_memory = check_kaggle_gpu()
    
    if not gpu_available:
        print("⚠️ Running on CPU - training will be very slow")
        return None
    
    # Adjust configuration based on GPU memory
    if gpu_memory >= 16:
        config = {
            'batch_size': 256,
            'max_token_len': 16000,
            'mini_batch_size': 64,
            'rollout_batch_size': 4
        }
    elif gpu_memory >= 12:
        config = {
            'batch_size': 128,
            'max_token_len': 12000, 
            'mini_batch_size': 32,
            'rollout_batch_size': 2
        }
    else:  # <= 10GB
        config = {
            'batch_size': 64,
            'max_token_len': 8000,
            'mini_batch_size': 16,
            'rollout_batch_size': 1
        }
    
    print(f"🔧 Using optimized config for {gpu_memory:.1f}GB GPU:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    return config

if __name__ == "__main__":
    setup_kaggle_environment()
    create_kaggle_config()
