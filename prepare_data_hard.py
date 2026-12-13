import json
from pathlib import Path
from datasets import load_dataset

ds = load_dataset("b-mc2/sql-create-context", split="train")

def is_hard(row):
    sql = row["answer"].upper()
    return (
        " JOIN " in sql
        or "GROUP BY" in sql
        or "HAVING" in sql
        or sql.count("SELECT") > 1
    )

hard_ds = ds.filter(is_hard).shuffle(seed=99)
print(f"Found {len(hard_ds)} hard queries")

# Take 700 rows (500 train / 100 valid / 100 test)
hard_ds = hard_ds.select(range(700))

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

out_dir = Path("data_hard")
out_dir.mkdir(exist_ok=True)

splits = {
    "train": hard_ds.select(range(0, 500)),
    "valid": hard_ds.select(range(500, 600)),
    "test": hard_ds.select(range(600, 700)),
}

for name, subset in splits.items():
    with open(out_dir / f"{name}.jsonl", "w") as f:
        for row in subset:
            f.write(json.dumps(to_chat_format(row)) + "\n")

print("Saved data_hard/train.jsonl, valid.jsonl, and test.jsonl")
