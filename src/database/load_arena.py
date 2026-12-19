# Load Chatbot Arena battles from Hugging Face into raw_token_member_2, check and clean them, and save the clean battles to clean_token_member_2
import os
import sys
from itertools import islice
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv
from pymongo import MongoClient, UpdateOne

root = Path(__file__).resolve().parents[2]
load_dotenv(root / ".env")
db = MongoClient(os.getenv("MONGO_URI"))[os.getenv("MONGO_DB")]

test_mode = "--test" in sys.argv
sample_size = 200 if test_mode else 8000
raw_name = "test_raw_arena" if test_mode else "raw_token_member_2"
clean_name = "test_clean_arena" if test_mode else "clean_token_member_2"

required = {
    "id": str,
    "model_a": str,
    "model_b": str,
    "winner": str,
    "conversation_a": list,
    "conversation_b": list,
    "language": str,
    "is_code": bool,
}
winners = {"model_a", "model_b", "tie", "both_bad"}

dataset = load_dataset("lmarena-ai/arena-human-preference-140k", split="train", streaming=True, token=os.getenv("HF_TOKEN"))

raw = db[raw_name]
raw.create_index("id", unique=True)
batch = []
for record in islice(dataset, sample_size):
    record["timestamp"] = str(record.get("timestamp"))
    batch.append(UpdateOne({"id": record["id"]}, {"$set": record}, upsert=True))
    if len(batch) == 500:
        raw.bulk_write(batch)
        batch = []
if batch:
    raw.bulk_write(batch)
print("Raw battles in", raw_name + ":", raw.count_documents({}))

problems = {"missing field": 0, "wrong type": 0, "unknown winner": 0, "empty conversation": 0, "duplicate id": 0}
seen = set()
clean_rows = []

for doc in raw.find({}, {"_id": 0}):
    missing = [field for field in required if doc.get(field) is None]
    if missing:
        problems["missing field"] += 1
        continue
    if any(not isinstance(doc[field], kind) for field, kind in required.items()):
        problems["wrong type"] += 1
        continue
    if doc["winner"] not in winners:
        problems["unknown winner"] += 1
        continue
    if len(doc["conversation_a"]) < 2 or len(doc["conversation_b"]) < 2:
        problems["empty conversation"] += 1
        continue
    if doc["id"] in seen:
        problems["duplicate id"] += 1
        continue
    seen.add(doc["id"])
    clean_rows.append(doc)

print("Problems found:", problems)

clean = db[clean_name]
clean.create_index("id", unique=True)
batch = [UpdateOne({"id": doc["id"]}, {"$set": doc}, upsert=True) for doc in clean_rows]
for start in range(0, len(batch), 500):
    clean.bulk_write(batch[start:start + 500])
print("Clean battles in", clean_name + ":", clean.count_documents({}))
