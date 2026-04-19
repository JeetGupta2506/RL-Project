#!/bin/bash

# Model Evaluation Script for RLVR-Decomposed
# This script evaluates trained models and calculates baseline metrics

set -e

echo "📊 Starting Model Evaluation"

# Configuration
MODEL_PATH=${MODEL_PATH:-"./checkpoints/MATH-Qwen2.5-Math-7B-positive"}  # Default to PSR model
OUTPUT_DIR=${OUTPUT_DIR:-"./evaluation_results"}
N_GPUS=${N_GPUS:-8}

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "🔧 Evaluation Configuration:"
echo "- Model Path: $MODEL_PATH"
echo "- Output Directory: $OUTPUT_DIR"
echo "- GPUs: $N_GPUS"

# Check if model exists
if [ ! -d "$MODEL_PATH" ]; then
    echo "❌ Model not found at $MODEL_PATH"
    echo "Please ensure training has completed and checkpoints are available"
    exit 1
fi

# Run evaluation on all test sets
echo "🧪 Running evaluation..."

python eval.py \
    --model_path "$MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --test_file "./data/math/test.parquet" \
    --batch_size 32 \
    --max_new_tokens 1024 \
    --num_gpus $N_GPUS

python eval.py \
    --model_path "$MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --test_file "./data/aime2025/test.parquet" \
    --batch_size 32 \
    --max_new_tokens 1024 \
    --num_gpus $N_GPUS

python eval.py \
    --model_path "$MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --test_file "./data/amc23/test.parquet" \
    --batch_size 32 \
    --max_new_tokens 1024 \
    --num_gpus $N_GPUS

echo "📈 Calculating metrics..."

# Calculate Pass@k metrics for each dataset
python calculate_metrics.py \
    --file_path "$OUTPUT_DIR/math_results.json" \
    --output_file "$OUTPUT_DIR/math_metrics.json"

python calculate_metrics.py \
    --file_path "$OUTPUT_DIR/aime2025_results.json" \
    --output_file "$OUTPUT_DIR/aime2025_metrics.json"

python calculate_metrics.py \
    --file_path "$OUTPUT_DIR/amc23_results.json" \
    --output_file "$OUTPUT_DIR/amc23_metrics.json"

echo "✅ Evaluation completed!"
echo "📊 Results saved to: $OUTPUT_DIR"
echo ""
echo "📋 Summary of results:"
echo "- Math Test: $OUTPUT_DIR/math_metrics.json"
echo "- AIME 2025: $OUTPUT_DIR/aime2025_metrics.json" 
echo "- AMC 23: $OUTPUT_DIR/amc23_metrics.json"
