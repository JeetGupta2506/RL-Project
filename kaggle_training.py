#!/usr/bin/env python3
"""
Kaggle Training Script for RLVR-Decomposed
Optimized for Kaggle GPU constraints and checkpoint-based training
"""

import os
import sys
import subprocess
import json
from pathlib import Path

def run_kaggle_training():
    """Run training on Kaggle with checkpoint support"""
    
    print("🚀 Starting Kaggle Training for RLVR-Decomposed")
    
    # Check if we have data
    data_files = [
        "./data/math/train.parquet",
        "./data/math/test.parquet",
        "./data/aime2025/test.parquet", 
        "./data/amc23/test.parquet"
    ]
    
    missing_files = [f for f in data_files if not Path(f).exists()]
    if missing_files:
        print("❌ Missing data files:")
        for f in missing_files:
            print(f"  - {f}")
        print("\n📥 Please upload datasets to Kaggle or use the data preparation script")
        return False
    
    # Get GPU configuration
    gpu_config = get_gpu_config()
    if not gpu_config:
        print("❌ Could not configure GPU settings")
        return False
    
    # Training configurations for different methods
    training_configs = [
        {
            "method": "positive",
            "name": "PSR",
            "description": "Positive Advantage (Baseline)"
        },
        {
            "method": "negative", 
            "name": "NSR",
            "description": "Negative Advantage (Novel)"
        }
    ]
    
    print(f"🎯 Running {len(training_configs)} training experiments...")
    
    for config in training_configs:
        print(f"\n🚀 Starting {config['name']} training ({config['description']})")
        
        success = run_single_training(config["method"], gpu_config)
        
        if success:
            print(f"✅ {config['name']} training completed successfully!")
        else:
            print(f"❌ {config['name']} training failed!")
            return False
    
    print("\n🎉 All training experiments completed!")
    return True

def get_gpu_config():
    """Get GPU configuration for Kaggle"""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
            
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        
        if gpu_memory >= 16:
            return {
                'train_batch_size': 256,
                'ppo_max_token_len': 16000,
                'log_prob_max_token_len': 20000,
                'ppo_mini_batch_size': 64,
                'rollout_n': 4,
                'gpu_memory_utilization': 0.7
            }
        elif gpu_memory >= 12:
            return {
                'train_batch_size': 128,
                'ppo_max_token_len': 12000,
                'log_prob_max_token_len': 16000,
                'ppo_mini_batch_size': 32,
                'rollout_n': 2,
                'gpu_memory_utilization': 0.8
            }
        else:  # <= 10GB
            return {
                'train_batch_size': 64,
                'ppo_max_token_len': 8000,
                'log_prob_max_token_len': 12000,
                'ppo_mini_batch_size': 16,
                'rollout_n': 1,
                'gpu_memory_utilization': 0.9
            }
    except ImportError:
        return None

def run_single_training(advantage_type, gpu_config):
    """Run single training experiment"""
    
    experiment_name = f"MATH-Qwen2.5-Math-7B-{advantage_type}"
    
    # Build training command with Kaggle optimizations
    cmd = [
        "python3", "-m", "verl.trainer.main_ppo",
        f"algorithm.adv_estimator=psr_nsr",
        f"algorithm.advantage={advantage_type}",
        "data.train_files=['./data/math/train.parquet']",
        "data.val_files=['./data/math/test.parquet', './data/aime2025/test.parquet', './data/amc23/test.parquet']",
        f"data.train_batch_size={gpu_config['train_batch_size']}",
        "data.max_prompt_length=1024",
        "data.max_response_length=2048",  # Reduced for Kaggle
        "data.filter_overlong_prompts=True",
        "data.truncation='error'",
        "actor_rollout_ref.model.path=Qwen/Qwen2.5-Math-7B",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={gpu_config['ppo_max_token_len']}",
        f"actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu={gpu_config['log_prob_max_token_len']}",
        f"actor_rollout_ref.ref.log_prob_max_token_len_per_gpu={gpu_config['log_prob_max_token_len']}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={gpu_config['ppo_mini_batch_size']}",
        "actor_rollout_ref.actor.fsdp_config.param_offload=True",  # Memory optimization
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",  # Memory optimization
        "actor_rollout_ref.rollout.enforce_eager=True",  # Memory optimization
        "actor_rollout_ref.rollout.free_cache_engine=True",  # Memory optimization
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",  # Single GPU
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={gpu_config['gpu_memory_utilization']}",
        f"actor_rollout_ref.rollout.n={gpu_config['rollout_n']}",
        "actor_rollout_ref.ref.fsdp_config.param_offload=True",
        f"trainer.experiment_name={experiment_name}",
        "algorithm.kl_ctrl.kl_coef=0.0",
        "trainer.critic_warmup=0",
        "trainer.logger=['console']",  # Console logging for Kaggle
        "trainer.project_name='verl-kaggle'",
        "trainer.n_gpus_per_node=1",  # Single GPU for Kaggle
        "+trainer.val_before_train=True",
        "trainer.nnodes=1",
        "trainer.save_freq=3",  # More frequent saves for Kaggle
        "trainer.test_freq=3",
        "trainer.total_epochs=6"  # Reduced epochs for Kaggle demo
    ]
    
    print(f"🔧 Running command: {' '.join(cmd[:10])}...")
    
    try:
        # Run training
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("✅ Training completed successfully!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed with error:")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        return False

def create_kaggle_submission():
    """Create Kaggle submission from checkpoints"""
    
    print("📊 Creating evaluation results...")
    
    # Find available checkpoints
    checkpoint_dirs = []
    for method in ["positive", "negative"]:
        checkpoint_path = f"./checkpoints/MATH-Qwen2.5-Math-7B-{method}"
        if Path(checkpoint_path).exists():
            checkpoint_dirs.append((method, checkpoint_path))
    
    if not checkpoint_dirs:
        print("❌ No checkpoints found for evaluation")
        return False
    
    print(f"🎯 Found {len(checkpoint_dirs)} checkpoints to evaluate")
    
    # Run evaluation for each checkpoint
    results = {}
    for method, checkpoint_path in checkpoint_dirs:
        print(f"📈 Evaluating {method} method...")
        
        success = run_evaluation(checkpoint_path, method)
        if success:
            results[method] = f"./evaluation_results/{method}_metrics.json"
        else:
            print(f"❌ Evaluation failed for {method}")
    
    # Create summary
    if results:
        create_results_summary(results)
        print("✅ Evaluation completed!")
        return True
    
    return False

def run_evaluation(checkpoint_path, method):
    """Run evaluation on checkpoint"""
    
    output_dir = f"./evaluation_results/{method}"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    try:
        # Run evaluation on test sets
        test_files = [
            ("./data/math/test.parquet", "math"),
            ("./data/aime2025/test.parquet", "aime2025"),
            ("./data/amc23/test.parquet", "amc23")
        ]
        
        for test_file, dataset_name in test_files:
            if not Path(test_file).exists():
                continue
                
            cmd = [
                "python", "eval.py",
                f"--model_path={checkpoint_path}",
                f"--output_dir={output_dir}",
                f"--test_file={test_file}",
                "--batch_size=16",  # Reduced for Kaggle
                "--max_new_tokens=512",
                "--num_gpus=1"
            ]
            
            subprocess.run(cmd, check=True)
            
            # Calculate metrics
            result_file = f"{output_dir}/{dataset_name}_results.json"
            if Path(result_file).exists():
                metrics_file = f"{output_dir}/{dataset_name}_metrics.json"
                subprocess.run([
                    "python", "calculate_metrics.py",
                    f"--file_path={result_file}",
                    f"--output_file={metrics_file}"
                ], check=True)
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Evaluation failed: {e}")
        return False

def create_results_summary(results):
    """Create summary of all results"""
    
    summary = {
        "experiment": "RLVR-Decomposed Kaggle Run",
        "methods": {},
        "baseline_comparison": "Compare these results with paper baselines"
    }
    
    for method, metrics_file in results.items():
        try:
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
                summary["methods"][method] = metrics
        except Exception as e:
            print(f"⚠️ Could not load metrics for {method}: {e}")
    
    # Save summary
    with open("./evaluation_results/kaggle_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("📊 Summary saved to ./evaluation_results/kaggle_summary.json")

if __name__ == "__main__":
    # Setup environment
    os.system("python kaggle_setup.py")
    
    # Run training
    if run_kaggle_training():
        # Run evaluation
        create_kaggle_submission()
        print("\n🎉 Kaggle experiment completed successfully!")
        print("📊 Check ./evaluation_results/ for baseline comparison results")
    else:
        print("\n❌ Training failed. Check logs for details.")
