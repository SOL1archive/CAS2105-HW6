## CAS2105 Mini AI Pipeline Project

### Title
Trait-Conditioned Math Reasoning with Reflection Prompts

### 1) Task & Motivation
**Task:** solve math problems (text in → solution text out; evaluated by final answer match).

**Motivation:** I wanted to test a small research question: whether a “reflection” style prompt (seeing a previous incorrect attempt and then correcting it) changes math reasoning accuracy **differently** depending on a personality trait condition (here: **Openness High vs Openness Low**).

### 2) Dataset
- **Math dataset:** `nvidia/OpenMathReasoning` (tries `split="cot"` if available; otherwise `train`).
- **Train (toy-scale):** 10,000 examples.
- **Test:** 400 examples (streaming + `shuffle(seed=43)` + `take(400)`).
- **Preprocessing/prompt format:** chat-style text like:
  - Baseline: `User: <problem>\n\nAssistant: <reference solution><eos>`
  - Trait-conditioned: adds a short prefix describing Openness-High vs Openness-Low.
  - Reflection variant: when the dataset provides a previous attempt field (see limitation below), inserts an “incorrect attempt” and asks for a corrected solution.

### 3) Naive Baseline
**Last-number heuristic:** predict the last number appearing in the problem statement as the answer (single regex rule; no model).

On the same 400 test items, this baseline achieved **19.75% (79/400)**.

### 4) AI Pipeline
**Model:** `meta-llama/Llama-3.2-1B-Instruct` fine-tuned via supervised fine-tuning (SFT) using TRL `SFTTrainer`.

**Pipeline stages:**
1. Prompt construction (trait prefix + optional reflection format).
2. Generation (deterministic decoding in evaluation).
3. Answer extraction (boxed answer if present, else last number).
4. Metric computation (exact match).

**Variants compared (same training budget, toy scale):**
- Openness-High (baseline)
- Openness-High (+reflection)
- Openness-Low (baseline)
- Openness-Low (+reflection)

### 5) Evaluation Metric
**Exact-match accuracy** on extracted final answers:
- Extract `\boxed{...}$` if present; otherwise take the last number in the output.
- Mark correct if extracted model answer equals extracted ground-truth answer.

Evaluation artifacts are saved per run under `eval_results/llama/<variant>/` (includes per-item fields like `problem`, `ground_truth`, `predicted_answer`, `correct`).

### 6) Results (toy-scale)
All runs use 10K training samples and 400 test samples.

| Method | Accuracy | Correct/Total |
|---|---:|---:|
| Openness-Low (baseline) | 22.25% | 89/400 |
| Openness-High (+reflection) | 20.25% | 81/400 |
| Naive baseline (last-number heuristic) | 19.75% | 79/400 |
| Openness-High (baseline) | 19.00% | 76/400 |
| Openness-Low (+reflection) | 17.75% | 71/400 |

**Interpretation (assignment-scope):** reflection is *not uniformly helpful* in this toy run. It slightly improves Openness-High (+1.25%) but reduces Openness-Low (-4.5%), suggesting a possible trait-dependent effect; however, with a single short run and a 400-item test set, this is only a preliminary trend.

### 7) Qualitative Examples (where reflection flips correctness)
Examples below refer to indices in the saved evaluation dataset (see `eval_results/llama/...`).

- **Openness-High: reflection helps** (idx=57): ground truth `1999`; reflection predicts `1999`; baseline predicts `3`.
- **Openness-High: baseline helps** (idx=165): ground truth `2`; baseline predicts `2`; reflection predicts `9`.
- **Openness-Low: baseline helps** (idx=336): ground truth `3`; baseline predicts `3`; reflection predicts `1`.

More examples are printed in the notebook: `notebooks/pipeline_demo.ipynb`.

### 8) Reflection & Limitations
In this toy-scale run, reflection prompting was not consistently beneficial: it slightly improved Openness-High but reduced Openness-Low. Considering the small training steps were only possible (625 steps), this suggests the effect of reflection could depend on the trait condition, but the evidence is weak because I only used one short run and 400 test samples. Another important limitation is that exact-match on extracted final answers can mis-score partially correct reasoning or formatting differences (e.g., boxed vs non-boxed, equivalent forms). Additionally, the current reflection training implementation depends on a “previous attempt” field being present in the training data; if that field is missing for some samples, the reflection variant can partially collapse to the baseline format. With more time/compute, I would run multiple random seeds, increase the test set size, improve answer parsing, and analyze performance by problem category/difficulty to better understand when reflection helps or hurts.

### Repository Structure
- `notebooks/pipeline_demo.ipynb`: end-to-end pipeline notebook (train → eval → analysis).
- `src/train/train.py`: SFT training (trait prompt + optional reflection formatting).
- `src/train/train_utils.py`: evaluation (generate, extract answer, compute accuracy, save artifacts).
- `job-scripts/`: Slurm scripts for training and evaluation.
- `eval_results/`: saved evaluation datasets per variant.
- `logs/`: Slurm stdout/stderr logs.
