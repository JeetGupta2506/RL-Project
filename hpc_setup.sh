#!/bin/bash

# HPC Setup Script for RLVR-Decomposed Training
# This script prepares the environment for training on HPC systems

set -e

echo "🚀 Setting up RLVR-Decomposed for HPC Training"

# 1. Create conda environment
echo "📦 Creating conda environment..."
conda create -y -n rlvr python=3.10.14
source activate rlvr

# 2. Install dependencies
echo "📚 Installing dependencies..."
pip install -e .
pip install vllm==0.8.2
pip install latex2sympy2
pip install fire
pip install tensordict==0.7.2
python -m pip install flash-attn --no-build-isolation

# 3. Download training data
echo "📊 Downloading training data..."
python -c "
import os
import requests
from pathlib import Path

# Create data directories
Path('./data/math').mkdir(parents=True, exist_ok=True)
Path('./data/aime2025').mkdir(parents=True, exist_ok=True)
Path('./data/amc23').mkdir(parents=True, exist_ok=True)

# Download datasets (replace with actual URLs or HPC paths)
print('Please ensure the following datasets are available:')
print('- ./data/math/train.parquet')
print('- ./data/math/test.parquet') 
print('- ./data/aime2025/test.parquet')
print('- ./data/amc23/test.parquet')
print('')
print('If datasets are not available, download them from the original sources')
print('or copy from shared HPC storage.')
"

echo "✅ Setup complete!"
echo "🎯 Ready to run training with: bash run_baseline_training.sh"
