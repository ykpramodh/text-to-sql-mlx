# Text-to-SQL Fine-Tuning & Evals on Apple Silicon (MLX)

A reproducible, step-by-step post-training and evaluation workflow for fine-tuning **Qwen3-1.7B** and **Qwen3-4B (4-bit)** on Text-to-SQL using Apple's **MLX** framework on a **16 GB Apple Silicon Mac** (tested on a 2024 M3 MacBook Air).

This project walks through three progressive iterations:
1. **Stage 1 (`data/`):** Random subset of `b-mc2/sql-create-context` (500 train / 100 valid / 100 test).
2. **Stage 2 (`data_hard/`):** Filtered for complex queries (`JOIN`, `GROUP BY`, `HAVING`, nested subqueries).
3. **Stage 3 (`data_hard_clean/`):** Scaled to 1,500 hard training rows with automated SQLite schema validation to eliminate dirty dataset schemas.

---

## Prerequisites

* **Hardware:** Apple Silicon Mac (M1/M2/M3/M4) with 16 GB+ unified memory.
* **Software:** Python 3.10+

### 1. Environment Setup

```bash
mkdir text-to-sql-mlx && cd text-to-sql-mlx
python3 -m venv .venv
source .venv/bin/activate
pip install -U mlx-lm datasets
```

### 2. Verify Model Download & MLX Inference

Running a quick generation downloads and caches `mlx-community/Qwen3-1.7B-4bit` (~1.1 GB) in `~/.cache/huggingface`:

```bash
mlx_lm.generate \
  --model mlx-community/Qwen3-1.7B-4bit \
  --prompt "Write a SQLite query to count all rows in a table named users." \
  --max-tokens 100
```

*(To run the 4B experiments, swap `--model mlx-community/Qwen3-1.7B-4bit` for `--model mlx-community/Qwen3-4B-4bit` in any of the commands below.)*

---

## Repository Structure

```text
text-to-sql-mlx/
├── prepare_data.py          # Stage 1: Random 500/100/100 split
├── prepare_hard_data.py     # Stage 2: Hard SQL 500/100/100 split
├── prepare_data_hard_clean.py.py    # Stage 3: SQLite-validated hard SQL 1,500/100/100 split
├── eval_sql.py              # Automated SQLite execution & Exact Match evaluator
├── data/                    # Stage 1 JSONL files
├── data_hard/               # Stage 2 JSONL files
├── data_hard_clean/         # Stage 3 JSONL files
├── adapters/                # Stage 1 LoRA weights
├── adapters_hard/           # Stage 2 LoRA weights
└── adapters_hard_clean/     # Stage 3 LoRA weights
```

---

## Stage 1: Baseline & General Text-to-SQL (`data/`)

### 1. Prepare Data
Run `prepare_data.py` to pull 700 random rows from `b-mc2/sql-create-context` and format them into chat JSONL (`500 train / 100 valid / 100 test`):

```bash
python prepare_data.py
```

Verify the output format:
```bash
head -n 1 data/train.jsonl | python3 -m json.tool
```

### 2. Run Baseline Evaluations (Untouched Base Model)
Check raw test loss and perplexity (pass `--adapter-path ""` to skip loading adapters):
```bash
mlx_lm.lora \
  --model mlx-community/Qwen3-1.7B-4bit \
  --data ./data \
  --adapter-path "" \
  --test
```

Check SQLite syntax validity and exact match accuracy:
```bash
python eval_sql.py \
  --model mlx-community/Qwen3-1.7B-4bit \
  --test-file data/test.jsonl
```

### 3. Train QLoRA Adapter (`./adapters`)
Uses `--batch-size 1` and `--grad-checkpoint` to stay comfortably within 16 GB unified memory:
```bash
mlx_lm.lora \
  --model mlx-community/Qwen3-1.7B-4bit \
  --train \
  --data ./data \
  --batch-size 1 \
  --grad-checkpoint \
  --iters 200 \
  --steps-per-eval 50 \
  --adapter-path ./adapters
```

### 4. Re-Evaluate Post-Training
```bash
# Test loss & perplexity
mlx_lm.lora \
  --model mlx-community/Qwen3-1.7B-4bit \
  --data ./data \
  --adapter-path ./adapters \
  --test

# SQLite validity & Exact Match
python eval_sql.py \
  --model mlx-community/Qwen3-1.7B-4bit \
  --test-file data/test.jsonl \
  --adapter-path ./adapters
```

---

## Stage 2: Hard Queries (`data_hard/`)

Simple `SELECT` queries already score >90% Valid SQL on the base model. To test actual SQL reasoning, filter `b-mc2/sql-create-context` for rows containing `JOIN`, `GROUP BY`, `HAVING`, or nested subqueries (`SELECT` count > 1).

### 1. Prepare Hard Data (500 train / 100 valid / 100 test)
```bash
python prepare_hard_data.py
```

### 2. Baseline Eval on Hard Queries
```bash
python eval_sql.py \
  --model mlx-community/Qwen3-1.7B-4bit \
  --test-file data_hard/test.jsonl
```

### 3. Train QLoRA Adapter (`./adapters_hard`)
```bash
mlx_lm.lora \
  --model mlx-community/Qwen3-1.7B-4bit \
  --train \
  --data ./data_hard \
  --batch-size 1 \
  --grad-checkpoint \
  --iters 250 \
  --steps-per-eval 50 \
  --adapter-path ./adapters_hard
```
*(Note: To continue training from Stage 1 weights instead of starting fresh, add `--resume-adapter-file ./adapters/adapters.safetensors`.)*

### 4. Re-Evaluate & Inspect Errors
```bash
python eval_sql.py \
  --model mlx-community/Qwen3-1.7B-4bit \
  --test-file data_hard/test.jsonl \
  --adapter-path ./adapters_hard \
  --show-errors 10
```

---

## Stage 3: Clean & Scaled Hard Queries (`data_hard_clean/`)

Error analysis in Stage 2 revealed two bottlenecks:
1. ~5% of `b-mc2/sql-create-context` rows contain broken `CREATE TABLE` schemas (duplicate tables/columns) that fail in SQLite before the model's query even runs.
2. 500 rows at `lr=1e-5` caused multi-table alias mix-ups (`T1` vs. `T2`).

Stage 3 uses `prepare_data_hard_clean.py.py` to validate every schema and gold query in SQLite before saving, scales training data to **1,500 clean hard rows**, and lowers the learning rate to `5e-6`.

### 1. Prepare Clean Hard Data (1,500 train / 100 valid / 100 test)
```bash
python prepare_data_hard_clean.py.py
```

Verify the generated split counts:
```bash
wc -l data_hard_clean/*.jsonl
```

### 2. Baseline Eval on Clean Hard Queries
```bash
python eval_sql.py \
  --model mlx-community/Qwen3-1.7B-4bit \
  --test-file data_hard_clean/test.jsonl
```

### 3. Train QLoRA Adapter (`./adapters_hard_clean`)
```bash
mlx_lm.lora \
  --model mlx-community/Qwen3-1.7B-4bit \
  --train \
  --data ./data_hard_clean \
  --batch-size 1 \
  --grad-checkpoint \
  --learning-rate 5e-6 \
  --iters 400 \
  --steps-per-eval 50 \
  --adapter-path ./adapters_hard_clean
```

### 4. Re-Evaluate Post-Training
```bash
# SQLite validity, Exact Match & error breakdown
python eval_sql.py \
  --model mlx-community/Qwen3-1.7B-4bit \
  --test-file data_hard_clean/test.jsonl \
  --adapter-path ./adapters_hard_clean

# Test loss & perplexity
mlx_lm.lora \
  --model mlx-community/Qwen3-1.7B-4bit \
  --data ./data_hard_clean \
  --adapter-path ./adapters_hard_clean \
  --test
```

---

## Benchmark Results (Apple M3 16 GB)

*All evals run with `enable_thinking=False` and `max_tokens=150` on 100 strictly held-out test queries.*

### `Qwen3-1.7B-4bit`

| Stage / Dataset | Run Type | Valid SQL (SQLite) | Exact Match | Key Observation |
| :--- | :--- | :---: | :---: | :--- |
| **Stage 1:** `data/` *(random)* | Base Model | 94.0% | 1.0% | High syntax fluency, different style (`Test loss: 5.461`) |
| **Stage 1:** `data/` *(random)* | Fine-Tuned (`200 iters`) | **96.0%** | **61.0%** | Rapid dialect alignment (`Val loss: 5.358 → 0.621`) |
| **Stage 2:** `data_hard/` *(500 rows)* | Base Model | 84.0% | 4.0% | Harder multi-table `JOIN` / `GROUP BY` baseline |
| **Stage 2:** `data_hard/` *(500 rows)* | Fine-Tuned (`250 iters`) | 77.0% | 27.0% | Exact Match +23%, but 5 dirty schemas + 16 alias swaps |
| **Stage 3:** `data_hard_clean/` *(1,500 rows)* | Base Model | 86.0% | 3.0% | Clean hard-query baseline (0 dirty schemas) |
| **Stage 3:** `data_hard_clean/` *(1,500 rows)* | Fine-Tuned (`400 iters, lr 5e-6`) | **85.0%** | **36.0%** | Exact Match +33% with Valid SQL held flat; remaining 15 errors are `T1`/`T2` alias swaps |

### `Qwen3-4B-4bit`

| Stage / Dataset | Run Type | Valid SQL (SQLite) | Exact Match | Key Observation |
| :--- | :--- | :---: | :---: | :--- |
| **Stage 1:** `data/` *(random)* | Base Model | **98.0%** | 2.0% | Near-perfect baseline SQLite syntax |
| **Stage 1:** `data/` *(random)* | Fine-Tuned (`./adapters`) | 96.0% | **62.0%** | +60% Exact Match gain over base |
| **Stage 2:** `data_hard/` *(500 rows)* | Base Model | **92.0%** | 8.0% | +8% Valid SQL and 2x Exact Match vs. 1.7B base |
| **Stage 2:** `data_hard/` *(500 rows)* | Fine-Tuned (`./adapters_hard`) | 84.0% | 27.0% | +7% Valid SQL vs. 1.7B fine-tuned; same Exact Match |
| **Stage 3:** `data_hard_clean/` *(1,500 rows)* | Base Model | **99.0%** | 13.0% | Near-flawless SQLite syntax on clean hard queries (+13% Valid SQL vs. 1.7B base) |
| **Stage 3:** `data_hard_clean/` *(1,500 rows)* | Fine-Tuned (`./adapters_hard_clean`) | 84.0% | **36.0%** | +23% Exact Match, but -15% Valid SQL (likely slight overfitting / lr too high for 4B) |

---

## Key Takeaways

* **Disable Qwen3 Thinking for Direct SQL Evals:** Qwen3 emits `<think>...</think>` blocks by default. Passing `enable_thinking=False` to `tokenizer.apply_chat_template()` ensures a fair baseline comparison and prevents `max_tokens` truncation.
* **Always Inspect Failure Modes:** Grouping SQLite exceptions immediately exposed dirty dataset schemas in Stage 2 and isolated the remaining Stage 3 bottleneck to left-to-right table alias tracking.
* **Memory Hygiene on 16 GB Macs:** Close heavy browser tabs before training. With `rank 8` across `16 layers`, only **0.289% (~4.98M)** of `Qwen3-1.7B`'s parameters are trained, keeping memory well within 16 GB unified RAM.
* **99.0% Valid SQL (4B Base):** Scaling from 1.7B to 4B nearly eliminated syntax/schema errors out of the box (86.0% → 99.0%), while fine-tuning with the 1.7B hyperparameters actually pulled 4B's Valid SQL *down* to 84.0% to chase `b-mc2`'s exact `T1`/`T2` formatting.