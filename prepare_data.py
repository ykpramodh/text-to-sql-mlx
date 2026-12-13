import json
from pathlib import Path
from datasets import load_dataset

# 1. Load and shuffle with a fixed seed for reproducibility
ds = load_dataset("b-mc2/sql-create-context", split="train")
ds = ds.shuffle(seed=42).select(range(700))

SYSTEM_PROMPT = (
    "You are a Text-to-SQL assistant. Given a SQLite schema and a question, "
    "return ONLY the valid SQL query with no markdown fences or explanation."
)

def to_chat_format(row):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Schema:\n{row['context']}\n\nQuestion:\n{row['question']}",
            },
            {"role": "assistant", "content": row["answer"]},
        ]
    }

# 2. Split into train (500), valid (100), and held-out test (100)
splits = {
    "train": ds.select(range(0, 500)),
    "valid": ds.select(range(500, 600)),
    "test": ds.select(range(600, 700)),
}

Path("data").mkdir(exist_ok=True)
for name, subset in splits.items():
    with open(f"data/{name}.jsonl", "w") as f:
        for row in subset:
            f.write(json.dumps(to_chat_format(row)) + "\n")

print("Saved data/train.jsonl, data/valid.jsonl, and data/test.jsonl")
