import json
import sqlite3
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

def is_clean_sqlite(row):
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(row["context"])
        conn.execute(row["answer"])
        return True
    except Exception:
        return False
    finally:
        conn.close()

# 1. Filter for hard queries and shuffle deterministically
hard_ds = ds.filter(is_hard).shuffle(seed=99)

# 2. Collect 1,700 rows with verified SQLite schemas + gold queries
target_total = 1700
clean_rows = []
skipped = 0

for row in hard_ds:
    if is_clean_sqlite(row):
        clean_rows.append(row)
        if len(clean_rows) == target_total:
            break
    else:
        skipped += 1

print(f"Collected {len(clean_rows)} clean hard rows (skipped {skipped} broken schemas)")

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

out_dir = Path("data_hard_clean")
out_dir.mkdir(exist_ok=True)

splits = {
    "train": clean_rows[0:1500],
    "valid": clean_rows[1500:1600],
    "test": clean_rows[1600:1700],
}

for name, subset in splits.items():
    with open(out_dir / f"{name}.jsonl", "w") as f:
        for row in subset:
            f.write(json.dumps(to_chat_format(row)) + "\n")

print("Saved data_hard_clean/train.jsonl, valid.jsonl, and test.jsonl")
