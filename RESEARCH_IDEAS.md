# Research Improvement Ideas for "The Surprising Effect of Negative Reinforcement in LLM Reasoning"

**Authors**: [Your Team Names]  
**Date**: April 2026  
**Base Paper**: "The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning" (NeurIPS 2025)

---

## Table of Contents

1. [Background: What is Reinforcement Learning?](#1-background-what-is-reinforcement-learning)
2. [How This Paper Works](#2-how-this-paper-works)
3. [The Three Training Methods (PSR, NSR, W-REINFORCE)](#3-the-three-training-methods)
4. [What the Paper Found](#4-what-the-paper-found)
5. [Limitations of the Current Approach](#5-limitations-of-the-current-approach)
6. [Our Proposed Improvements](#6-our-proposed-improvements)
   - [Idea 1: Adaptive Lambda Scheduling](#idea-1-adaptive-lambda-scheduling)
   - [Idea 2: Token-Level Credit Assignment](#idea-2-token-level-credit-assignment-for-nsr)
   - [Idea 3: Margin-Based Group Advantage](#idea-3-margin-based-group-advantage)
   - [Idea 4: Graded Rewards (Partial Credit)](#idea-4-graded-rewards-partial-credit)
   - [Idea 5: Progressive Curriculum (NSR to PSR)](#idea-5-progressive-curriculum-nsr-to-psr)
   - [Idea 6: Contrastive PSR-NSR (Paired Learning)](#idea-6-contrastive-psr-nsr-paired-learning)
7. [Summary and Recommended Starting Points](#7-summary-and-recommended-starting-points)

---

## 1. Background: What is Reinforcement Learning?

### The Basics

Imagine you are training a dog. You have two main tools:

- **Positive reinforcement**: Give the dog a treat when it does something right (sit, shake hands). The dog learns: "If I do this, I get rewarded. Let me do more of this."
- **Negative reinforcement**: Say "no" or withhold the treat when the dog does something wrong (jumping on the couch). The dog learns: "If I do this, something bad happens. Let me avoid this."

Reinforcement Learning (RL) for AI works the same way. Instead of a dog, we have a language model (LLM). Instead of treats, we have numerical rewards. The model generates text, receives a reward signal (good or bad), and updates its behavior accordingly.

### Key RL Concepts (Plain English)

| Concept | Plain English | In This Paper |
|---------|--------------|---------------|
| **Agent** | The learner | The LLM (Qwen2.5-Math-7B) |
| **Action** | What the agent does | Generating a math solution (sequence of tokens) |
| **Reward** | Feedback signal | 1 if the answer is correct, 0 if wrong |
| **Policy** | The agent's strategy | The model's weights/parameters that determine what tokens it generates |
| **Advantage** | "How much better was this action than average?" | A number that tells the model whether to do more (+) or less (-) of what it just did |
| **Episode** | One complete interaction | One math problem + one generated solution |

### How RL Training Works (Step by Step)

```
Step 1: Give the model a math problem
        "What is the sum of the first 10 prime numbers?"

Step 2: The model generates a solution
        "The first 10 primes are 2, 3, 5, 7, 11, 13, 17, 19, 23, 29.
         Sum = 2+3+5+7+11+13+17+19+23+29 = 129.
         The answer is \boxed{129}."

Step 3: Check the answer
        Correct answer: 129. Model's answer: 129.
        Reward = 1.0 (correct!)

Step 4: Compute the "advantage"
        Advantage = +1 (this was a good action, do more of this)

Step 5: Update the model
        Adjust weights so the model is MORE LIKELY to generate
        solutions similar to this one in the future.
```

If the answer were wrong, the reward would be 0, and depending on the training method (PSR, NSR, or W-REINFORCE), the model would either ignore this sample or learn to AVOID generating solutions like it.

### What is PPO?

PPO (Proximal Policy Optimization) is the specific RL algorithm used in this paper. Think of it as a "careful learner" — it updates the model's behavior but never changes too much in one step. This prevents the model from "forgetting" everything it knew and becoming unstable.

PPO uses a "clipping" mechanism: if the model tries to change its behavior too drastically in one update, PPO clips the change. It is like having guardrails on a highway — you can steer, but you cannot swerve off the road.

The key formula (simplified):

```
Loss = -advantage × min(ratio, clip(ratio, 1-ε, 1+ε))

Where:
  - advantage: how good/bad was this action (+1 or -1)
  - ratio: how much more/less likely is this action under the new policy vs. the old
  - ε = 0.2 (the clipping range — prevents changes larger than 20%)
```

### What is a Reward Model?

In many RL setups, a separate "reward model" judges the quality of the agent's output. In this paper, the reward model is simple: **check if the math answer is correct**.

```
If model's answer == correct answer:
    reward = 1.0
Else:
    reward = 0.0
```

This is called a **binary outcome reward** — there is no partial credit, no "almost right." You are either correct or incorrect.

---

## 2. How This Paper Works

### The Setup

- **Model**: Qwen2.5-Math-7B (a 7-billion parameter language model specialized for math)
- **Training Data**: MATH dataset (~7,500 math problems with solutions)
- **Evaluation**: MATH test set, AIME 2025, AMC 23 (competition math benchmarks)

### The Training Pipeline

```
┌─────────────────────────────────────────────────────────┐
│                   FOR EACH TRAINING STEP:                │
│                                                          │
│  1. Sample a batch of 1024 math problems                 │
│                                                          │
│  2. For each problem, generate 8 candidate solutions     │
│     (using the current model with temperature=1.0)       │
│                                                          │
│  3. Grade each solution: correct (1) or incorrect (0)    │
│                                                          │
│  4. Based on the training method:                        │
│     ┌─────────┬───────────────────────────────────────┐  │
│     │  PSR    │ Keep only CORRECT solutions            │  │
│     │         │ Advantage = +1 ("do more of this")     │  │
│     ├─────────┼───────────────────────────────────────┤  │
│     │  NSR    │ Keep only INCORRECT solutions          │  │
│     │         │ Advantage = -1 ("do less of this")     │  │
│     ├─────────┼───────────────────────────────────────┤  │
│     │  W-REINF│ Keep ALL solutions                     │  │
│     │         │ Correct: advantage = +λ               │  │
│     │         │ Incorrect: advantage = -1              │  │
│     └─────────┴───────────────────────────────────────┘  │
│                                                          │
│  5. Update the model using PPO with these advantages     │
│                                                          │
│  6. Repeat for 20 epochs                                 │
└─────────────────────────────────────────────────────────┘
```

### Why 8 Solutions Per Problem?

Generating multiple solutions per problem serves two purposes:

1. **Training**: More data. Some solutions will be correct, others incorrect. We need both types for different training methods.
2. **Evaluation**: We can measure "Pass@k" — the probability that at least one out of k randomly chosen solutions is correct. Pass@1 means "how often is the first attempt correct?" This is the main metric.

---

## 3. The Three Training Methods

### PSR: Positive Sampling and Reward

**Analogy**: A teacher who only shows you correctly solved examples and says "do it like this."

**How it works**:
1. Generate 8 solutions per problem
2. **Throw away all incorrect solutions**
3. For the correct ones, set advantage = +1
4. Update model: "make yourself more likely to generate solutions like these"

**Mathematically**:
```
advantage = return    (where return ≈ 1.0 for correct solutions)
```

**Strength**: Clear positive signal. The model knows exactly what "good" looks like.  
**Weakness**: Throws away potentially useful information from incorrect solutions. If a problem has 0 correct solutions out of 8, that problem contributes nothing to training.

### NSR: Negative Sampling and Reward

**Analogy**: A teacher who only shows you incorrectly solved examples and says "don't do it like this."

**How it works**:
1. Generate 8 solutions per problem
2. **Throw away all correct solutions**
3. For the incorrect ones, set advantage = return - 1 = 0 - 1 = -1
4. Update model: "make yourself less likely to generate solutions like these"

**Mathematically**:
```
advantage = return - 1    (where return ≈ 0.0 for incorrect solutions)
          = 0 - 1
          = -1
```

**Strength**: Especially useful early in training when the model gets most answers wrong — there is abundant training signal. The model learns the "boundaries" of incorrect reasoning.  
**Weakness**: The model learns what NOT to do, but does not directly learn what TO do.

### W-REINFORCE: Weighted REINFORCE

**Analogy**: A teacher who shows you both correct and incorrect examples, saying "do more of this" and "avoid that," but emphasizes the mistakes more.

**How it works**:
1. Generate 8 solutions per problem
2. **Keep ALL solutions (both correct and incorrect)**
3. For correct solutions: advantage = return × λ (where λ is a small weight like 0.1)
4. For incorrect solutions: advantage = return - 1 = -1
5. Update model with mixed signal

**Mathematically**:
```
If correct:   advantage = return × λ = 1.0 × 0.1 = +0.1
If incorrect: advantage = return - 1  = 0.0 - 1   = -1.0
```

**The λ (lambda) parameter** controls how much weight to give to correct vs. incorrect samples. When λ = 0.1, the model pays 10x more attention to mistakes than successes.

**Strength**: Uses ALL data (no samples thrown away). Balances positive and negative signal.  
**Weakness**: The fixed λ might not be optimal throughout training. Why 0.1 and not 0.2?

---

## 4. What the Paper Found

### The Surprising Result

**NSR (learning from mistakes) performs as well as — or better than — PSR (learning from successes).**

This is surprising because intuitively, you would expect that showing a model correct answers would be more helpful than showing it wrong answers. But the paper demonstrates that negative reinforcement alone is sufficient for strong mathematical reasoning.

### Why Does NSR Work?

Several hypothesized reasons:

1. **Abundant signal**: Early in training, the model gets most answers wrong. NSR has a LOT of training data (many incorrect solutions), while PSR has very little (few correct solutions).

2. **Implicit positive learning**: When you push the model AWAY from many incorrect solutions, the remaining probability mass naturally concentrates on correct solutions. It is like sculpting — removing marble (incorrect patterns) reveals the statue (correct reasoning) beneath.

3. **Sharper gradients**: The negative advantage signal (-1) is stronger than the positive signal (+1 for PSR, or +0.1 for W-REINFORCE with λ=0.1), which may lead to faster learning.

---

## 5. Limitations of the Current Approach

Understanding the limitations is crucial for proposing improvements. Here are the key gaps:

### Limitation 1: Flat Advantage Signal (No Credit Assignment)

**The problem**: Every token in a 500-token solution gets the same advantage. If a solution has 490 tokens of perfect reasoning and 10 tokens of arithmetic error, ALL 500 tokens receive advantage = -1.

**Why this matters**: The model learns to avoid the ENTIRE solution, including the good parts. This is like punishing a student for an entire essay because of one spelling mistake.

### Limitation 2: Binary Reward (No Partial Credit)

**The problem**: A solution that says "the answer is 128" when the correct answer is 129 gets reward = 0. A solution that says "I like pizza" also gets reward = 0. Both are treated identically.

**Why this matters**: The model cannot distinguish between "almost right" and "completely wrong," so it cannot learn from near-misses.

### Limitation 3: Fixed Lambda in W-REINFORCE

**The problem**: The weight λ = 0.1 is fixed throughout training. But the optimal balance between positive and negative signal likely changes as the model improves.

**Why this matters**: Early in training (when the model is mostly wrong), a low λ makes sense. But late in training (when the model is mostly right), a higher λ would help it refine correct solutions instead of continuing to focus on rare mistakes.

### Limitation 4: Data Waste

**The problem**: PSR throws away all incorrect solutions. NSR throws away all correct solutions. In both cases, roughly 50-90% of generated data is discarded.

**Why this matters**: Generating solutions with an LLM is expensive (requires GPU time for inference). Discarding most of the generated data is computationally wasteful.

### Limitation 5: No KL Penalty

**The problem**: The paper sets kl_coef = 0.0, meaning there is no penalty for the model diverging from its initial policy. This can lead to mode collapse (the model generating the same solution repeatedly) or catastrophic forgetting.

**Why this matters**: Without a KL penalty, the model is free to "forget" everything it initially knew, which can be unstable.

---

## 6. Our Proposed Improvements

---

### Idea 1: Adaptive Lambda Scheduling

#### The Problem

W-REINFORCE uses a fixed λ = 0.1 throughout training. But the model's behavior changes dramatically over 20 epochs:

- **Epoch 1**: Model gets 20% of problems right. Lots of incorrect data, little correct data.
- **Epoch 10**: Model gets 50% right. Balanced data.
- **Epoch 20**: Model gets 70% right. Lots of correct data, few incorrect.

Using the same λ throughout is like using the same study strategy for a beginner and an expert.

#### The Idea

**Make λ adapt based on the model's current accuracy.** When the model is bad, focus on NSR (low λ). When the model is good, shift to PSR (high λ).

```
    λ (positive weight)
    │
1.0 │                              ╱────────
    │                           ╱
    │                        ╱
0.5 │                     ╱
    │                  ╱
    │               ╱
0.1 │────────────╱
    │
0.0 └──────────────────────────────────────→ Training Progress
         Bad model          Good model
         (mostly wrong)     (mostly right)
         Focus: NSR         Focus: PSR
```

#### Analogy

Learning to cook:
- **Beginner (low λ)**: Focus on what NOT to do — don't burn the oil, don't overcook the pasta, don't use too much salt. Avoiding mistakes is the fastest way to improve.
- **Expert (high λ)**: Focus on what TO do — perfect the seasoning, nail the timing, plate beautifully. You already avoid the obvious mistakes.

#### Implementation

In the training loop, after computing correct/incorrect counts for each batch:

```python
# Current code (fixed lambda):
positive_advantage_weight = self.config.algorithm.positive_advantage_weight  # 0.1

# Proposed (adaptive lambda):
accuracy = correct_count / (correct_count + incorrect_count)
adaptive_lambda = max(0.05, accuracy)  # Floor at 0.05, scales with accuracy

# Use adaptive_lambda instead of fixed positive_advantage_weight
```

**Changes needed**: ~10 lines in `verl/trainer/ppo/ray_trainer.py`

#### Expected Outcome

- **Better sample efficiency**: The model always focuses on the most informative signal
- **Smoother training curves**: No sudden transitions between learning phases
- **Higher final accuracy**: The model naturally transitions from broad avoidance to precise refinement

---

### Idea 2: Token-Level Credit Assignment for NSR

#### The Problem

Currently, in an incorrect solution like this:

```
Step 1: We need to find x where x² + 3x + 2 = 0     ← CORRECT reasoning
Step 2: Factor: (x+1)(x+2) = 0                        ← CORRECT reasoning
Step 3: So x = -1 or x = -2                           ← CORRECT reasoning
Step 4: The sum is -1 + (-2) = -4                      ← WRONG (should be -3)
Step 5: The answer is \boxed{-4}                       ← WRONG answer
```

Every single token (in all 5 steps) gets advantage = -1. The model is penalized equally for the correct reasoning (Steps 1-3) and the actual error (Steps 4-5). This is counterproductive — we are actively discouraging good reasoning!

#### The Idea

**Weight the advantage so that later tokens (where errors typically occur) get stronger penalties than earlier tokens (where reasoning is usually correct).**

```
    Penalty Strength
    │
1.0 │                                    ╱────
    │                                 ╱
    │                              ╱
0.5 │                           ╱
    │                        ╱
    │                     ╱
0.2 │────────────────╱
    │
0.0 └────────────────────────────────────────→ Token Position
         Start of solution      End of solution
         (setup, correct)       (calculation, error-prone)
```

#### Analogy

When editing an essay:
- **Current approach (flat penalty)**: "Your entire essay is wrong" — unhelpful
- **Our approach (weighted penalty)**: "Your introduction and arguments are good, but your conclusion doesn't follow" — the student knows exactly where to improve

#### Implementation

In the advantage computation function:

```python
# Current code (flat penalty):
advantages = returns.clone() - 1  # All tokens get -1

# Proposed (position-weighted penalty):
seq_len = token_level_rewards.shape[1]
# Linear ramp: 0.2 at start → 1.0 at end
position_weight = torch.linspace(0.2, 1.0, seq_len, device=advantages.device)
advantages = (returns.clone() - 1) * position_weight
```

**Changes needed**: ~5 lines in `verl/trainer/ppo/core_algos.py`

#### Variations

- **Linear ramp** (above): Simple, assumes errors are uniformly distributed but more likely late
- **Exponential ramp**: `weight = exp(α × position / seq_len)` — very mild early penalty, sharp late penalty
- **Attention-based**: Use the model's own attention weights to identify which tokens were "decisive" — higher attention = higher penalty. This is more complex but more principled.

#### Expected Outcome

- **Preserved good reasoning**: The model does not unlearn correct setup and reasoning steps
- **Targeted correction**: Stronger signal at the actual point of failure
- **Faster convergence**: Less noise in the gradient signal

---

### Idea 3: Margin-Based Group Advantage

#### The Problem

Consider two different problems:

**Problem A**: 7 out of 8 solutions are correct (87.5% accuracy)
- The 1 incorrect solution is VERY informative — it reveals a rare failure mode

**Problem B**: 1 out of 8 solutions is correct (12.5% accuracy)
- The 1 correct solution is VERY informative — it reveals a rare success strategy

Currently, PSR gives advantage = +1 to ALL correct solutions equally, and NSR gives advantage = -1 to ALL incorrect solutions equally. The rarity of the outcome is completely ignored.

#### The Idea

**Scale the advantage based on how rare the outcome is within its group.** Rare events carry more information.

```
Problem A: 7 correct, 1 incorrect
├── 7 correct solutions: advantage = +1/7 = +0.14 each (common, less informative)
└── 1 incorrect solution: advantage = -1/1 = -1.00     (rare, very informative!)

Problem B: 1 correct, 7 incorrect
├── 1 correct solution:   advantage = +1/1 = +1.00     (rare, very informative!)
└── 7 incorrect solutions: advantage = -1/7 = -0.14 each (common, less informative)
```

#### Analogy

A teacher grading exam questions:
- If 95% of students get Question 5 right, a student who gets it wrong likely made a careless mistake — interesting but not critical.
- If only 5% of students get Question 10 right, a student who gets it right likely has a deep insight — very worth studying.

The "rareness" of the outcome within the class tells you how informative it is.

#### Implementation

```python
# In compute_psr_nsr_outcome_advantage:
# After computing returns, group by prompt uid

# For PSR:
for uid in unique_uids:
    mask = (uids == uid) & correct_idx
    n_correct = mask.sum()
    if n_correct > 0:
        advantages[mask] = returns[mask] / n_correct  # Rarer = stronger

# For NSR:
for uid in unique_uids:
    mask = (uids == uid) & incorrect_idx
    n_incorrect = mask.sum()
    if n_incorrect > 0:
        advantages[mask] = (returns[mask] - 1) / n_incorrect  # Rarer = stronger
```

**Changes needed**: ~30 lines in `core_algos.py`, requires passing `uid` information

#### Expected Outcome

- **Focused learning**: The model concentrates on its "decision boundary" — problems where it sometimes succeeds and sometimes fails
- **Better sample efficiency**: Informative samples contribute more to learning
- **Connection to information theory**: Rare events carry more information (Shannon entropy)

---

### Idea 4: Graded Rewards (Partial Credit)

#### The Problem

The current reward function is binary:
```
Correct answer → reward = 1.0
Wrong answer   → reward = 0.0
```

But "wrong" covers a huge spectrum:

| Response | Quality | Current Reward |
|----------|---------|----------------|
| "The answer is \boxed{129}" (correct: 129) | Perfect | 1.0 |
| "The answer is \boxed{128}" (correct: 129) | Almost right, off by 1 | 0.0 |
| "The answer is \boxed{42}" (correct: 129) | Valid format, wrong number | 0.0 |
| "I think the answer might be around 100" | No proper format | 0.0 |
| "I don't know how to solve this" | Gave up | 0.0 |
| "lkjsdf8923jkls" | Gibberish | 0.0 |

All five wrong responses receive the same reward (0.0), but they represent very different levels of understanding.

#### The Idea

**Replace binary reward with a graded reward that gives partial credit based on solution quality.**

```
Graded Reward Scale:
├── 1.0  — Correct answer
├── 0.5  — Correct reasoning steps but final arithmetic error
├── 0.3  — Valid boxed answer but wrong value
├── 0.1  — Attempted to format answer (\boxed{} present)
└── 0.0  — No valid answer attempt
```

#### Analogy

Grading a math exam:
- **Current approach (binary)**: 10/10 if the answer is right, 0/10 if it is wrong. A student who does 9 steps perfectly but makes one arithmetic slip gets the same score as a student who writes nothing.
- **Our approach (partial credit)**: 10/10 for correct, 8/10 for correct method with arithmetic error, 5/10 for partial progress, 0/10 for no attempt. This is how teachers ACTUALLY grade.

#### Implementation

```python
# In verl/utils/reward_score/math.py:

def compute_score(solution_str, ground_truth) -> float:
    try:
        answer = extract_answer_math(solution_str)

        # Full credit: correct answer
        if answer is not None and math_equal(answer, ground_truth['target'], timeout=True):
            return 1.0

        # Partial credit: valid answer format but wrong value
        if answer is not None:
            return 0.3

        # Minimal credit: attempted to give a boxed answer
        if "\\boxed" in solution_str:
            return 0.1

        # No credit: no attempt at a final answer
        return 0.0

    except Exception:
        return 0.0
```

**Changes needed**: ~15 lines in `verl/utils/reward_score/math.py`

#### How This Affects NSR

With binary rewards:
```
NSR advantage = 0 - 1 = -1 for ALL incorrect solutions (same penalty)
```

With graded rewards:
```
"Almost right" (reward=0.3): advantage = 0.3 - 1 = -0.7 (mild penalty)
"Format only"  (reward=0.1): advantage = 0.1 - 1 = -0.9 (strong penalty)
"No attempt"   (reward=0.0): advantage = 0.0 - 1 = -1.0 (strongest penalty)
```

Now the model learns: "avoid complete failures strongly, but near-misses are not as bad."

#### Expected Outcome

- **Finer-grained learning**: The model can distinguish between types of errors
- **Preserved near-correct behavior**: Solutions that are "almost right" get weaker penalties, so the model does not aggressively avoid them
- **Faster convergence to correct solutions**: The model can follow a gradient from "terrible" → "almost right" → "correct"

---

### Idea 5: Progressive Curriculum (NSR to PSR)

#### The Problem

The paper compares PSR and NSR as independent training methods. But they teach fundamentally different lessons:

- **NSR**: "Here is the boundary. Don't cross it." (Learn the edges of wrong behavior)
- **PSR**: "Here is the target. Move toward it." (Learn the center of correct behavior)

Using only one method for the entire training leaves potential on the table.

#### The Idea

**Use a three-phase curriculum that transitions from NSR to PSR over the course of training.**

```
Training Progress ─────────────────────────────────────────►

Phase 1: NSR              Phase 2: W-REINFORCE       Phase 3: PSR
(Learn boundaries)        (Balanced learning)         (Refine solutions)
Epochs 1-7                Epochs 8-14                 Epochs 15-20

"Don't go THERE"          "Avoid that, try this"      "Do exactly THIS"

     ████                      ██  ██                        ████
   ████████                  ██ ▓▓ ██                      ████████
 ████████████              ██ ▓▓▓▓ ██                    ██▓▓▓▓▓▓██
███ BAD ██████            ██ ▓▓▓▓▓▓ ██                  █▓▓ GOOD ▓▓█
 ████████████              ██ ▓▓▓▓ ██                    ██▓▓▓▓▓▓██
   ████████                  ██ ▓▓ ██                      ████████
     ████                      ██  ██                        ████

Carve out the wrong      Balance both signals        Polish the right
```

#### Analogy

Learning to paint:

1. **Phase 1 (NSR — "Don't")**: Learn what makes a painting bad. Don't use too much paint, don't ignore perspective, don't clash colors. You learn the rules by seeing violations.

2. **Phase 2 (W-REINFORCE — "Both")**: Practice with feedback on both good and bad aspects. "Your composition is great (keep it), but the colors need work (fix it)."

3. **Phase 3 (PSR — "Do")**: Study masterworks. You already avoid basic mistakes; now learn the subtleties of what makes a great painting.

#### Implementation

```python
# In verl/trainer/ppo/ray_trainer.py, in the training loop:

total = self.config.trainer.total_epochs
if epoch < total // 3:
    advantage = 'negative'       # Phase 1: Pure NSR
elif epoch < 2 * total // 3:
    advantage = 'weighted'       # Phase 2: W-REINFORCE (both)
else:
    advantage = 'positive'       # Phase 3: Pure PSR
```

**Changes needed**: ~5 lines in `verl/trainer/ppo/ray_trainer.py`

#### Expected Outcome

- **Better final performance**: Each phase builds on the previous one instead of learning from scratch
- **Efficient data usage**: NSR uses the abundant incorrect data early (when the model is bad), PSR uses the abundant correct data late (when the model is good)
- **Principled combination**: Instead of choosing between NSR and PSR, use both sequentially where each is most effective

---

### Idea 6: Contrastive PSR-NSR (Paired Learning)

#### The Problem

PSR and NSR both discard half the data. For any given math problem, the model generates 8 solutions — some correct, some incorrect. PSR uses only the correct ones, NSR uses only the incorrect ones. But the PAIR of (correct, incorrect) for the SAME problem contains a much richer learning signal than either alone.

Consider:
```
Problem: "Solve x² - 5x + 6 = 0"

Correct solution: "Factor as (x-2)(x-3)=0, so x=2 or x=3. Sum = 5."
Incorrect solution: "Factor as (x-2)(x-3)=0, so x=2 or x=3. Sum = 2×3 = 6."
```

These two solutions share the same correct reasoning (factoring) but diverge at the final step. The CONTRAST tells the model exactly where the error is, which neither solution alone can communicate.

#### The Idea

**For each problem, pair one correct and one incorrect solution. Train on BOTH simultaneously, with positive advantage for the correct one and negative advantage for the incorrect one. No data is thrown away.**

```
For each prompt with at least one correct AND one incorrect solution:

   Correct solution  →  advantage = +1   (encourage)
   Incorrect solution →  advantage = -1   (discourage)

   Both trained in the SAME batch for the SAME problem.
```

#### How This Differs from W-REINFORCE

| | W-REINFORCE | Contrastive PSR-NSR |
|---|---|---|
| **Data used** | All solutions | Paired (1 correct + 1 incorrect per problem) |
| **Advantage** | +λ or -1 (fixed weights) | +1 and -1 (balanced) |
| **Pairing** | No explicit pairing | Explicitly paired by problem |
| **Signal** | Independent for each solution | Contrastive (relative to the other) |

The key difference is that **contrastive pairing ensures every problem contributes BOTH a positive and negative signal**, creating a consistent gradient direction. W-REINFORCE might have some problems contribute only positive and others only negative, which creates noisier gradients.

#### Analogy

Learning a foreign language:

- **PSR only**: Here are 100 correct sentences. Study them.
- **NSR only**: Here are 100 incorrect sentences. Don't say these.
- **Contrastive**: "The correct way is 'Je suis allé' (I went). NOT 'J'ai allé.' The difference is the auxiliary verb." The contrast between the correct and incorrect form, for the same meaning, teaches you the rule directly.

#### Implementation

```python
# In ray_trainer.py, replace the subset logic:

# 1. Group solutions by prompt uid
# 2. For each prompt, select one correct and one incorrect solution
# 3. Pair them in the batch

paired_indices = []
for uid in unique_uids:
    correct_mask = (uids == uid) & correct_idx
    incorrect_mask = (uids == uid) & incorrect_idx
    if correct_mask.any() and incorrect_mask.any():
        # Pick one of each
        paired_indices.append(correct_mask.nonzero()[0])
        paired_indices.append(incorrect_mask.nonzero()[0])

batch.subset(torch.cat(paired_indices))

# Compute advantages: +1 for correct, -1 for incorrect
advantages[correct_idx] = +1
advantages[incorrect_idx] = -1
```

**Changes needed**: ~50 lines in `ray_trainer.py` and `core_algos.py`

#### Expected Outcome

- **No data waste**: Every problem with mixed outcomes contributes to training
- **Stronger learning signal**: The contrast between correct and incorrect solutions for the same problem is more informative than either alone
- **Balanced gradients**: Equal positive and negative signal prevents the model from drifting too far in one direction

---

## 7. Summary and Recommended Starting Points

### Overview Table

| Idea | What It Does | Difficulty | Lines of Code | Novelty |
|------|-------------|------------|---------------|---------|
| 1. Adaptive Lambda | Adjusts positive/negative balance during training | Easy | ~10 lines | Medium |
| 2. Token-Level Credit | Penalizes error-prone tokens more than correct-reasoning tokens | Easy-Medium | ~5-20 lines | High |
| 3. Margin-Based Advantage | Weights rare outcomes more heavily | Medium | ~30 lines | High |
| 4. Graded Rewards | Partial credit instead of binary correct/incorrect | Easy | ~15 lines | Medium |
| 5. Progressive Curriculum | NSR early, PSR late, W-REINFORCE in between | Easy | ~5 lines | Medium |
| 6. Contrastive Pairing | Pair correct + incorrect solutions per problem | Medium-Hard | ~50 lines | High |

### Recommended Starting Points

**If you want quick results**: Start with **Idea 5 (Progressive Curriculum)** — only 5 lines of code, clear hypothesis, easy to evaluate.

**If you want the most impactful result**: Start with **Idea 1 (Adaptive Lambda)** — addresses a clear limitation, 10 lines of code, likely to show measurable improvement.

**If you want the most novel contribution**: Start with **Idea 3 (Margin-Based Advantage)** or **Idea 6 (Contrastive Pairing)** — these represent genuinely new approaches not explored in the original paper.

### Experimental Plan

For any idea you choose to implement:

1. **Baseline**: Run PSR and NSR with the original paper settings (they provide the comparison)
2. **Your method**: Run with your modification using the same hyperparameters
3. **Evaluation**: Compare Pass@1 on MATH test, AIME 2025, and AMC 23
4. **Ablation**: Test variations (e.g., different scheduling functions for Idea 1, different position weights for Idea 2)

### Key Files to Modify

| File | What to Change | For Which Ideas |
|------|---------------|-----------------|
| `verl/trainer/ppo/core_algos.py` | Advantage computation | Ideas 2, 3, 4, 6 |
| `verl/trainer/ppo/ray_trainer.py` | Training loop logic | Ideas 1, 3, 5, 6 |
| `verl/utils/reward_score/math.py` | Reward function | Idea 4 |
| `verl/trainer/config/ppo_trainer.yaml` | New config parameters | Ideas 1, 5 |

---

*This document provides research directions for extending the findings of "The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning." Each idea addresses a specific limitation of the original approach and can be implemented with minimal code changes.*
