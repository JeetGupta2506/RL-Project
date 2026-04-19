#!/bin/bash

# Baseline Training Script for RLVR-Decomposed
# This script runs the baseline PSR/NSR experiments as described in the paper

set -e

echo "🎯 Starting RLVR-Decomposed Baseline Training"

# Environment setup
export RAY_DEDUP_LOGS=0

# Data paths
math_train_path=./data/math/train.parquet
math_test_path=./data/math/test.parquet
aime2025_test_path=./data/aime2025/test.parquet
amc23_test_path=./data/amc23/test.parquet

# Check if data exists
if [ ! -f "$math_train_path" ]; then
    echo "❌ Training data not found at $math_train_path"
    echo "Please run: bash hpc_setup.sh"
    exit 1
fi

# Training configurations
train_files="['$math_train_path']"
test_files="['$math_test_path', '$aime2025_test_path', '$amc23_test_path']"

# Model configuration
model_name=Qwen/Qwen2.5-Math-7B
lr=1e-6
kl_coef=0.0

# HPC Configuration - Adjust based on your HPC resources
N_GPUS=${N_GPUS:-8}  # Set environment variable or default to 8
NODES=${NODES:-1}    # Set environment variable or default to 1

echo "🔧 Configuration:"
echo "- Model: $model_name"
echo "- GPUs per node: $N_GPUS"
echo "- Nodes: $NODES"
echo "- Learning rate: $lr"

# Function to run training with specific advantage type
run_training() {
    local advantage_type=$1
    local experiment_name="MATH-Qwen2.5-Math-7B-$advantage_type"
    
    echo "🚀 Running $advantage_type training..."
    
    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=psr_nsr \
        algorithm.advantage=$advantage_type \
        data.train_files="$train_files" \
        data.val_files="$test_files" \
        data.train_batch_size=1024 \
        data.max_prompt_length=1024 \
        data.max_response_length=3072 \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        actor_rollout_ref.model.path=$model_name \
        actor_rollout_ref.actor.optim.lr=$lr \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.use_dynamic_bsz=True \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=48000 \
        actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=64000 \
        actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=64000 \
        actor_rollout_ref.actor.ppo_mini_batch_size=256 \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.rollout.enforce_eager=False \
        actor_rollout_ref.rollout.free_cache_engine=False \
        actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
        actor_rollout_ref.rollout.n=8 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        trainer.experiment_name="$experiment_name" \
        algorithm.kl_ctrl.kl_coef=$kl_coef \
        trainer.critic_warmup=0 \
        trainer.logger=['wandb'] \
        trainer.project_name='verl' \
        trainer.n_gpus_per_node=$N_GPUS \
        +trainer.val_before_train=True \
        trainer.nnodes=$NODES \
        trainer.save_freq=7 \
        trainer.test_freq=7 \
        trainer.total_epochs=20 "$@"
    
    echo "✅ $advantage_type training completed!"
}

# Run all baseline experiments
echo "📊 Running baseline experiments..."

# 1. PSR (Positive Advantage)
run_training "positive"

# 2. NSR (Negative Advantage) 
run_training "negative"

# 3. W-REINFORCE (Weighted Advantage)
# Uncomment and modify positive_advantage_weight if needed
# python3 -m verl.trainer.main_ppo \
#     algorithm.adv_estimator=psr_nsr \
#     algorithm.advantage=weighted \
#     algorithm.positive_advantage_weight=0.1 \
#     ... [same config as above] ...

echo "🎉 All baseline training completed!"
echo "📈 Run evaluation with: bash evaluate_models.sh"
