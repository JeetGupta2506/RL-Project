# Adaptive Lambda Scheduling for Reinforcement Learning in LLM Reasoning
### Improving W-REINFORCE with Dynamic Positive-Negative Reward Balancing

**Group Members:** [Names, Roll Numbers, Contact]
**Institution:** IIIT Allahabad
**Course:** [Course Name]

---

---

## Slide 1 — Title

**Adaptive Lambda Scheduling for Reinforcement Learning in LLM Reasoning**
*Improving W-REINFORCE with Dynamic Positive-Negative Reward Balancing*

**Group:** [Group Name]
**Members:** [Name 1 (Roll No)] | [Name 2 (Roll No)] | [Name 3 (Roll No)]
**Institution:** IIIT Allahabad
**Contact:** [Mobile / Email]

**Based on paper:**
> *"The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning"* (2024)

---

---

## Slide 2 — The Hook: Why This Research Matters

### Can a model learn better math by studying its own mistakes?

Large Language Models (LLMs) like GPT-4 can solve university-level mathematics. But
**training** them to reason well requires enormous compute and careful design of the
training signal. The central question in LLM training is:

> *How do you tell a model what it did right — and what it did wrong — so it improves
> as fast as possible?*

**Why this matters:**
- Math reasoning is a benchmark for general intelligence in AI
- Reinforcement Learning (RL) is now the dominant training paradigm for reasoning
  (used in GPT-4o, DeepSeek-R1, Qwen-Math, etc.)
- Even small improvements in training efficiency translate to massive savings
  (millions of dollars in GPU compute)

**The surprising finding from recent research:**
- Training ONLY on wrong answers (Negative Sampling & Reward, NSR) sometimes
  outperforms training ONLY on correct answers (Positive Sampling & Reward, PSR)
- This contradicts the common assumption that "reward correct behavior"
  is always the best strategy

**Our contribution:**
- We ask: *what if the right balance between positive and negative training
  changes as the model learns?*
- We implement **Adaptive Lambda Scheduling** — a method that automatically
  adjusts this balance based on the model's current accuracy

---

---

## Slide 3 — Problem Statement

### The Fixed Lambda Problem in W-REINFORCE

**Background:**
W-REINFORCE is a training algorithm that combines both positive (correct answers)
and negative (wrong answers) training signals using a fixed weight called **lambda (λ)**:

```
For correct answers:  advantage = λ × returns
For wrong answers:    advantage = returns − 1
```

When λ = 1, both signals are treated equally.
When λ < 1, wrong-answer learning is emphasized more.
When λ > 1, correct-answer learning is emphasized more.

**The core problem:**
A fixed λ is chosen before training starts and never changes — but the model's
ability changes dramatically over the course of training.

Consider what happens with a fixed λ = 1.0:

| Training Stage | Model Accuracy | Effect of Fixed λ=1 |
|---|---|---|
| Early training | ~10-20% correct | 80-90% of data is wrong answers, but λ gives wrong signal equal weight to the rare correct ones — the positive signal is noisy and weak |
| Mid training | ~40-50% correct | Getting better, but still not optimal |
| Late training | ~60-70% correct | Now there are many correct answers, but negative signal gets equal weight even though it's less needed |

**The research question:**
> *Can we improve learning by automatically adjusting λ to match the model's
> current accuracy — low λ early (emphasize mistakes), high λ later (emphasize successes)?*

---

---

## Slide 4 — Background & Related Work

### Three Training Paradigms in RLVR

**What is RLVR?**
Reinforcement Learning from Verifiable Rewards. Instead of a human labeling answers,
a math verifier checks if the answer is correct. Reward = 1 if correct, 0 if wrong.

**The three methods from the paper:**

**1. PSR — Positive Sampling & Reward**
- Only train on examples the model got **correct**
- Advantage = +returns (positive reinforcement — "do more of this")
- Intuition: Teach by showing only correct solutions
- Risk: Model never learns from its mistakes

**2. NSR — Negative Sampling & Reward**
- Only train on examples the model got **wrong**
- Advantage = returns − 1 (negative reinforcement — "stop doing this")
- Intuition: Focus entirely on failure cases
- Surprising finding: This often works BETTER than PSR, especially on hard problems

**3. W-REINFORCE — Weighted combination**
- Train on BOTH correct and wrong answers
- Advantage = λ × returns for correct, returns − 1 for wrong
- λ is a fixed hyperparameter set before training
- Attempts to combine benefits of both approaches

**The gap in existing work:**
All three methods use a FIXED strategy throughout training. None of them adapt
to the model's changing ability. This is the gap we address.

**Why does NSR sometimes beat PSR?**
- Hard math problems are rarely solved correctly early in training
- PSR gets almost no training signal (few correct examples)
- NSR always has abundant signal (many wrong examples to learn from)
- Our hypothesis: the right balance should shift as the model improves

---

---

## Slide 5 — Our Idea: Adaptive Lambda Scheduling

### Match the training signal to the model's current ability

**The core insight:**
A teacher adjusts how they teach based on how well a student is doing.
Early on, they correct mistakes constantly. As the student improves, they
shift to reinforcing good habits. Why should LLM training be different?

**Our method:**

At every training step, after computing the batch results:
1. Count how many answers were correct (correct_count)
2. Count how many were wrong (incorrect_count)
3. Compute batch accuracy = correct_count / total
4. Set λ = max(0.05, batch_accuracy)

**Formula:**
```
λ = max(0.05, batch_accuracy)
```

**Why max(0.05, ...)?**
The floor of 0.05 ensures the positive signal is never completely removed.
Even when the model gets almost everything wrong, we keep a tiny positive signal
to avoid catastrophic forgetting of any correct patterns.

**What this achieves:**
- If accuracy = 0.10 → λ = 0.10 → NSR dominates (90% of signal from mistakes)
- If accuracy = 0.40 → λ = 0.40 → balanced learning
- If accuracy = 0.65 → λ = 0.65 → PSR dominates (reinforce successful strategies)

**Key advantage:**
Zero new hyperparameters. The model's own performance becomes the scheduling signal.
This is fully self-supervised and requires no additional tuning.

---

---

## Slide 6 — Why This Makes Sense: Intuition

### Three phases of learning, three different needs

Think of training a student to solve difficult math olympiad problems:

**Phase 1: Early Training (model accuracy ~10-25%)**
- λ ≈ 0.10 to 0.25
- The model rarely gets answers right
- Training is dominated by NSR: "here is what you did wrong, and here is the penalty"
- This is the most information-rich phase because almost everything is wrong
- Fixed λ = 1.0 wastes gradient on weak positive examples — our method avoids this

**Phase 2: Middle Training (model accuracy ~30-50%)**
- λ ≈ 0.30 to 0.50
- The model is getting better, roughly half right
- Training naturally becomes more balanced
- Both correct and incorrect answers carry meaningful signal
- Our method automatically finds this balance without manual tuning

**Phase 3: Late Training (model accuracy ~55-70%)**
- λ ≈ 0.55 to 0.70
- The model is now often correct
- PSR becomes the dominant signal: reinforce winning strategies
- NSR still contributes (0.30-0.45) to handle remaining difficult problems
- Fixed NSR-only training would under-exploit the model's growing competence

**The key difference from fixed λ:**
Fixed λ = 1.0 treats Phase 1 and Phase 3 the same way.
Our method automatically provides the right emphasis at each stage.

---

---

## Slide 7 — Methods & Experimental Setup

### How we implemented and tested Adaptive Lambda Scheduling

**Framework:**
We build directly on the VERL (Volcano Engine Reinforcement Learning) framework
by Bytedance, which is the official codebase from the paper we extend.

**Model:**
- Qwen2.5-Math-1.5B — a 1.5 billion parameter language model
  specifically pre-trained on mathematical reasoning tasks
- Chosen because it fits within our compute budget while being
  representative of the model family used in the paper (7B version)

**Dataset:**
- MATH benchmark — 7,500 training problems, 5,000 test problems
- Covers algebra, geometry, number theory, calculus, and more
- Problems range from AMC-level to competition mathematics
- Reward: binary (1.0 if final boxed answer matches, 0.0 otherwise)

**Hardware:**
- 2× NVIDIA Tesla T4 GPUs (16GB VRAM each)
- Training uses FSDP (Fully Sharded Data Parallel) across both GPUs
- Rollout uses vLLM with tensor parallel size = 2

**Experiments:**
1. **Baseline**: W-REINFORCE with fixed λ = 1.0
2. **Ours**: W-REINFORCE with Adaptive λ = max(0.05, batch_accuracy)

Both experiments use identical hyperparameters except for the λ scheduling:
- Learning rate: 1e-6
- Batch size: 128
- Rollout samples per prompt: 2
- Training epochs: 6
- KL coefficient: 0.0 (pure policy gradient)

**Code changes — only 2 files modified:**
- `verl/trainer/ppo/ray_trainer.py` — adaptive λ computed from batch stats each step
- `verl/trainer/config/ppo_trainer.yaml` — new `adaptive_lambda: false` flag (off by default)

---

---

## Slide 8 — Code Implementation

### Simple, clean, and backward-compatible

**Where the change happens:**
In `verl/trainer/ppo/ray_trainer.py`, inside the main training loop,
after the batch reward scores are computed and before the advantage is calculated.

**The exact code added (lines 1207-1228):**

```python
# === Adaptive Lambda Scheduling (Idea 1) ===
# Dynamically set positive_advantage_weight based on current batch accuracy.
# Low accuracy → low lambda → NSR dominates (learn from mistakes)
# High accuracy → high lambda → PSR dominates (reinforce correct solutions)

adaptive_lambda_enabled = self.config.algorithm.get('adaptive_lambda', False)

if adaptive_lambda_enabled and advantage == 'weighted':
    # Compute current batch accuracy
    batch_accuracy = correct_count.item() / (correct_count.item() + incorrect_count.item())
    
    # Lambda scales with accuracy, floored at 0.05
    adaptive_lambda = max(0.05, batch_accuracy)
    
    # Log to training metrics for analysis
    tqdm.write(f"[Adaptive Lambda] accuracy={batch_accuracy:.4f}, lambda={adaptive_lambda:.4f}")
    metrics["adaptive_lambda"] = adaptive_lambda
    metrics["batch_accuracy"] = batch_accuracy
    
    effective_weight = adaptive_lambda
else:
    # Default: use fixed weight from config (original behavior)
    effective_weight = self.config.algorithm.positive_advantage_weight

# Pass to advantage computation
batch = compute_advantage(..., positive_advantage_weight=effective_weight)
```

**Key design decisions:**
1. **Backward compatible** — defaults to `false`, so existing experiments are unaffected
2. **Zero overhead** — `correct_count` and `incorrect_count` are already computed
   two lines earlier in the training loop; no extra computation
3. **Logged as metric** — both `adaptive_lambda` and `batch_accuracy` appear in
   training logs, allowing full analysis of the λ trajectory
4. **Guard condition** — only activates when `advantage == 'weighted'`;
   PSR-only and NSR-only modes are unaffected

**How to enable:**
```bash
python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=psr_nsr \
    algorithm.advantage=weighted \
    algorithm.adaptive_lambda=true \
    ...
```

---

---

## Slide 9 — Discussion & Limitations

### What we expect, what might go wrong, and what comes next

**Expected behaviour:**

If our hypothesis is correct, Adaptive Lambda should:
1. Train faster in early epochs (better gradient signal from appropriate λ)
2. Achieve comparable or better final accuracy than fixed λ
3. Show a clear λ trajectory in logs — low early, rising as accuracy improves
4. Be more robust to the choice of training hyperparameters

**Potential failure modes:**

1. **Noisy accuracy estimates**: Batch accuracy can fluctuate significantly,
   especially with small batch sizes. A noisy λ might hurt optimization.
   Mitigation: larger batch size, or exponential moving average of accuracy.

2. **Collapse to PSR too early**: If early batches happen to have high accuracy
   (easy problems sampled first), λ might start too high before the model
   has truly learned. Mitigation: curriculum ordering of training data.

3. **Diminishing returns on small models**: The 1.5B model has limited capacity.
   The effect of λ scheduling might be more pronounced on larger models.

**Limitations of this study:**

| Limitation | Reason | Impact |
|---|---|---|
| Only 1.5B model | Compute budget (2× T4) | Results may not generalize to 7B/70B |
| Only MATH dataset | Time constraint | AIME/AMC not evaluated |
| 6 epochs vs 20 | Kaggle session limit (9 hrs) | Training may not fully converge |
| float16 instead of bfloat16 | T4 lacks bf16 support | Minor numerical precision difference |

**Future work:**
- Scale to Qwen2.5-Math-7B with full 20 epochs
- Test on AIME 2025 and AMC 23 benchmarks
- Compare smoother λ functions: sigmoid, exponential moving average
- Combine with difficulty-aware curriculum learning
- Explore per-problem-type adaptive λ (different λ for algebra vs geometry)

---

---

## Slide 10 — Conclusion

### Summary and main takeaway

**What we did:**

1. Studied the paper *"The Surprising Effectiveness of Negative Reinforcement
   in LLM Reasoning"* and its three training paradigms (PSR, NSR, W-REINFORCE)

2. Identified a fundamental limitation: **W-REINFORCE uses a fixed λ that
   ignores the model's improving ability over the course of training**

3. Proposed **Adaptive Lambda Scheduling**:
   ```
   λ = max(0.05, batch_accuracy)
   ```
   A single formula that replaces a fixed hyperparameter with a dynamic,
   self-supervised signal derived from the model's own performance

4. Implemented it cleanly in **2 file changes** within the VERL framework,
   fully backward-compatible with the original PSR/NSR/W-REINFORCE baselines

5. Set up experiments on Qwen2.5-Math-1.5B with the MATH benchmark
   to compare fixed λ vs adaptive λ

**The main takeaway:**

> *The right balance between learning from success and learning from failure
> should evolve as the model learns — not stay fixed throughout training.
> A model that is right 10% of the time needs different guidance than one
> that is right 65% of the time.*

**Why this is a meaningful contribution:**
- Addresses a genuine gap: no prior work adapts λ dynamically
- Zero additional hyperparameters
- Principled motivation grounded in learning theory
- Directly applicable to any W-REINFORCE-style training setup

**Implementation details:**
- Code: `verl/trainer/ppo/ray_trainer.py` lines 1207–1228
- Config flag: `algorithm.adaptive_lambda=true`
- Paper we extend: *"The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning"*

---

*Thank you. Questions?*

---

---

## Appendix: Additional Technical Details

### A. The VERL Framework

VERL (Volcano Engine Reinforcement Learning) is an open-source framework by
Bytedance for training LLMs with reinforcement learning. Key components:

- **Ray**: Distributed compute orchestration
- **FSDP**: Fully Sharded Data Parallel for model parallelism during training
- **vLLM**: Fast inference engine for rollout generation
- **Hydra**: Configuration management

### B. The PPO Training Loop

Each training step in VERL follows this sequence:
1. Sample prompts from dataset
2. Generate responses using vLLM (rollout)
3. Score responses using reward function (math verifier)
4. Compute advantages (this is where our λ change happens)
5. Update model weights using PPO gradient
6. Repeat

### C. Why float16 instead of bfloat16?

T4 GPUs have compute capability 7.5. bfloat16 requires 8.0+.
float16 has the same range compression but different precision characteristics.
For math reasoning tasks this difference is minimal in practice.

### D. Relation to Other Adaptive Methods

| Method | What adapts | How |
|---|---|---|
| Learning rate scheduling | LR | Step count or loss plateau |
| Curriculum learning | Data difficulty | Model performance |
| **Our method** | λ (PSR/NSR balance) | Batch accuracy |
| PPO clip ratio | Policy update size | KL divergence |

Our method is closest in spirit to curriculum learning but operates on the
reward signal weighting rather than the data selection.
