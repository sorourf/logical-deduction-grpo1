# GRPO Post-Training for Deductive Reasoning

A from-scratch implementation of **GRPO** (Group Relative Policy Optimization, the RL algorithm behind DeepSeek-R1) applied to `Qwen2.5-3B-Instruct` on BIG-bench's `logical_deduction` task.

## Result

| Setting | Validation accuracy | Correct |
|---|---|---|
| Baseline (Qwen2.5-3B-Instruct, zero-shot) | 39.67% | 119 / 300 |
| **After GRPO (400 steps, G=8, lr=1e-5)** | **43.67%** | **131 / 300** |
| **Δ** | **+4 pp** | **+12** |

## Project summary

In this project I implemented GRPO post-training from scratch to improve the deductive-reasoning ability of `Qwen2.5-3B-Instruct` on BIG-bench's `logical_deduction` task. I deliberately avoided high-level libraries like TRL's `GRPOTrainer` or Unsloth's GRPO recipe, because I wanted to write the rollout loop, group-relative advantage computation, and clipped policy-gradient loss myself to understand the math. I did use HuggingFace `transformers`, `datasets`, and PEFT for the standard plumbing.

The validation-set baseline (Qwen-3B zero-shot) was **39.67%** (119/300). I trained with LoRA — adapters of rank 16 on every q/k/v/o/gate/up/down projection — which keeps the base weights frozen and trains only ~30M parameters (~1% of the model). The reward is rule-based: `0.15 × format_reward + 0.85 × correctness_reward`, where format rewards `<think>` and `<answer>` tags and correctness is an exact-letter match against the gold answer. Advantages are **group-relative**: for each prompt I sample G=8 rollouts and standardize their rewards within the group, removing the need for a value network.

Training on 400 steps with batch size 2, group size 8, and lr=1e-5 produced **43.67%** accuracy — a **+4 pp gain** over baseline. I also added code-level support for the **Dr-GRPO** and **BNPO** loss variants (which differ from standard GRPO in how the loss is normalized per-token vs per-sequence), but haven't run comparison experiments yet — GPU time on RunPod adds up.

## Loss variants (in `grpo_util.calculate_grpo_loss`)

| Variant | Normalization | Effect |
|---|---|---|
| **GRPO** (standard) | per-sequence length, then mean over batch | longer correct responses get under-weighted |
| **Dr-GRPO** | fixed constant (`MAX_TOKENS`) | removes the length bias |
| **BNPO** | total response-token count across the batch | each token contributes equally |

## Repo structure

```
src/
  inspect_dataset.py   # Step 1 — schema discovery
  prompt_formatter.py  # Step 2 — chat-template prompt builder + gold-letter extraction
  scorer.py            # Step 3 — answer extractor + multiple-choice correctness scorer
  baseline_eval.py     # Step 4 — zero-shot accuracy on validation
  model_loader.py      # Step 5b — Qwen-3B + LoRA via PEFT
  grpo_util.py         # Step 5  — log-probs, rewards, GRPO loss (3 variants)
  train_grpo.py        # Step 5c — rollouts, advantages, loss, optimizer
  eval_trained.py      # Step 6 — post-train accuracy on validation
results/               # JSON outputs from baseline / training / eval
checkpoints/           # LoRA adapter checkpoints (created during training)
```

## How to run

Run all commands from the project root.

```bash
pip install -r requirements.txt        # on RunPod, skip torch — the template provides it

# 1. baseline
python src/baseline_eval.py            # → results/baseline_results.json

# 2. train
python src/train_grpo.py               # → checkpoints/, results/training_log.json

# 3. evaluate the trained adapter
python src/eval_trained.py             # → results/post_train_results.json
```

Hyperparameters live at the top of `src/train_grpo.py`. Defaults: B=2, G=8, lr=1e-5, 400 steps.

## Compute

All training and evaluation done on a single RunPod RTX 4090 (24 GB). One full training run takes ~3 hours; one full validation eval takes ~15 min.

## Next steps

- **Longer training.** The smoothed reward peaked around step 250 and was noisy after. More steps (1000-2000) with a stable optimizer should help.
- **KL penalty.** Add `β · KL(π_θ ‖ π_ref)` to the loss to limit policy drift, which would let training run longer without regression.
- **LLM-as-judge** as a partial-credit reward term, so almost-correct reasoning isn't dropped to zero.
- **Compare loss variants.** Run Dr-GRPO and BNPO with otherwise-identical configs to see which normalization actually wins on this task.
