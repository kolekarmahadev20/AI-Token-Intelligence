import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient
from sklearn.model_selection import GroupShuffleSplit

root = Path(__file__).resolve().parents[2]
load_dotenv(root / ".env")
db = MongoClient(os.getenv("MONGO_URI"))[os.getenv("MONGO_DB")]

fields = {"_id": 0, "record_id": 1, "model": 1, "output_tokens": 1, "language": 1, "prompt_text": 1}
wildchat = pd.DataFrame(list(db["processed_wildchat"].find({}, fields)))
arena = pd.DataFrame(list(db["processed_token_member_2"].find({}, fields)))

language_names = {"en": "English", "zh": "Chinese", "ru": "Russian", "es": "Spanish", "fr": "French", "de": "German", "ja": "Japanese", "ko": "Korean", "pt": "Portuguese", "it": "Italian"}
arena["language"] = arena["language"].map(language_names).fillna("Other")
data = pd.concat([wildchat, arena], ignore_index=True)

groups = data["record_id"].str.replace(r"_(a|b)$", "", regex=True)
train_index, test_index = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(data, data["output_tokens"], groups))

test = data.iloc[test_index]
test = test[test["prompt_text"].str.len().between(10, 1500)]
sample = test.sample(100, random_state=42)

sample = sample.rename(columns={"prompt_text": "prompt", "output_tokens": "actual_output_tokens"})
sample[["prompt", "model", "language", "actual_output_tokens"]].to_csv(root / "dashboard" / "sample_check.csv", index=False)
print("Saved", len(sample), "rows to dashboard/sample_check.csv")