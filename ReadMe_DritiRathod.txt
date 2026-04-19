================================================================================
PROJECT NAME : Adaptive Lambda Scheduling for W-REINFORCE in LLM Reasoning
REPOSITORY   : https://github.com/JeetGupta2506/RL-Project
INSTITUTION  : SVNIT
COURSE       : Reinforcement Learning
================================================================================

GROUP NAME   : Team Epsilon

MEMBERS:
  Name              Roll No       Mobile
  -----------------------------------------------
  Driti Rathod      U23AI036      9016005514
  Jeet Gupta        U23AI056      -
  Aarchi Solanki    U23AI026      -

BASED ON PAPER:
  "The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning" (2024)

================================================================================
PROJECT OVERVIEW
================================================================================

This project replicates and extends the W-REINFORCE training algorithm for
Large Language Models (LLMs) on mathematical reasoning benchmarks. The original
paper introduces three training paradigms — PSR (Positive Sampling & Reward),
NSR (Negative Sampling & Reward), and W-REINFORCE (weighted combination) — and
shows that NSR surprisingly outperforms PSR in many settings.

Our contribution (Idea 1 — Adaptive Lambda Scheduling):
  Instead of using a fixed lambda (λ) in W-REINFORCE, we dynamically adjust λ
  at every training step based on the model's current batch accuracy (PSR):

    λ = max(0.05, batch_accuracy)      [VERL full implementation]
    OR
    λ_{t+1} = clip(λ_t + lr * (target_PSR - current_PSR), 0.1, 5.0)  [notebook]

  This eliminates λ as a manual hyperparameter and lets the model self-regulate
  its learning balance between positive and negative reward signals.

MODEL  : Qwen/Qwen2.5-Math-1.5B (1.5 billion parameters)
DATASET: GSM8K (Grade School Math — 8,500 math word problems)
HARDWARE: Tested on NVIDIA Tesla T4 (14.6 GB VRAM) — Kaggle / Google Colab

================================================================================
SETTING UP THE ENVIRONMENT
================================================================================

OPTION A — CONDA (Recommended for local machines)
--------------------------------------------------
# Create and activate environment
conda create -n adaptive-lambda python=3.10 -y
conda activate adaptive-lambda

# Install PyTorch with CUDA support (for NVIDIA GPU)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# Install remaining packages
pip install transformers==4.49.0
pip install datasets accelerate peft trl bitsandbytes
pip install scipy einops sentencepiece protobuf
pip install matplotlib pandas jupyter notebook

# Clone the repository
git clone https://github.com/JeetGupta2506/RL-Project.git
cd RL-Project

# Launch Jupyter
jupyter notebook "adaptive_lambda_wreinforce_gsm8k (1).ipynb"


OPTION B — PIP (Standard Python environment)
--------------------------------------------
# Requires Python 3.9+ and NVIDIA GPU with CUDA 11.8+
python -m venv venv
source venv/bin/activate          # Linux / Mac
# OR
venv\Scripts\activate             # Windows

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers==4.49.0 datasets accelerate peft trl bitsandbytes
pip install scipy einops sentencepiece protobuf matplotlib pandas jupyter

git clone https://github.com/JeetGupta2506/RL-Project.git
cd RL-Project
jupyter notebook "adaptive_lambda_wreinforce_gsm8k (1).ipynb"


OPTION C — GOOGLE COLAB / KAGGLE (Cloud — Recommended, no setup needed)
------------------------------------------------------------------------
1. Go to https://colab.research.google.com  OR  https://www.kaggle.com
2. Upload the notebook: adaptive_lambda_wreinforce_gsm8k (1).ipynb
3. Set runtime to GPU:
     Colab:  Runtime → Change runtime type → T4 GPU
     Kaggle: Settings → Accelerator → GPU T4 x2
4. Enable internet access (required to download model and dataset)
5. Run all cells from top to bottom (Cell 1 installs all dependencies)

NOTE: No manual package installation needed on Colab/Kaggle.
      Cell 1 of the notebook handles all installations automatically.

================================================================================
PACKAGE VERSIONS (tested)
================================================================================
Python          3.10 / 3.12
PyTorch         2.x
transformers    4.49.0
datasets        2.x
peft            0.10+
bitsandbytes    0.43+
trl             0.8+
accelerate      0.29+
scipy           1.x
CUDA            11.8+ (for GPU training)

================================================================================
REPOSITORY STRUCTURE
================================================================================
RL-Project/
│
├── adaptive_lambda_wreinforce_gsm8k (1).ipynb   ← MAIN NOTEBOOK (run this)
├── adaptive_lambda_kaggle.ipynb                 ← MATH dataset variant
├── plot_lambda_trajectory.py                    ← generates lambda plot figure
│
├── verl/                                        ← VERL framework (full RL system)
│   ├── trainer/
│   │   ├── ppo/ray_trainer.py                  ← Adaptive Lambda in VERL (lines 1207-1228)
│   │   └── config/ppo_trainer.yaml             ← Training config
│   └── workers/
│       ├── actor/dp_actor.py                   ← flash_attn fallback fix
│       ├── critic/dp_critic.py                 ← flash_attn fallback fix
│       └── fsdp_workers.py                     ← float16 + vision model fix
│
├── Presentation_AdaptiveLambda.md               ← 10-slide presentation script
├── Presentation_Script_GSM8K.md                 ← GSM8K results presentation
├── RESEARCH_IDEAS.md                            ← Extended research proposals
│
├── examples/data_preprocess/                    ← Dataset preprocessing scripts
├── eval.py                                      ← Evaluation script
├── calculate_metrics.py                         ← Metrics computation
└── grader.py                                    ← Math answer grader

================================================================================
CONTACT
================================================================================
Driti Rathod   — U23AI036 — 9016005514
Jeet Gupta     — U23AI056
Aarchi Solanki — U23AI026
================================================================================
