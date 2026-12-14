import os

import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
db = MongoClient(os.getenv("MONGO_URI"))[os.getenv("MONGO_DB")]

prices = {}
for doc in db["pricing_snapshots"].find({"status": "mapped"}, {"_id": 0}):
    prices[doc["model"]] = doc


def calculate_cost(model_name, input_tokens, output_tokens):
    if model_name not in prices:
        return None
    price = prices[model_name]
    input_cost = input_tokens * price["input_per_million"] / 1000000
    output_cost = output_tokens * price["output_per_million"] / 1000000
    return round(input_cost + output_cost, 6)


def compare_models(input_tokens, output_tokens):
    rows = []
    for model_name in prices:
        rows.append({"model": model_name, "cost_usd": calculate_cost(model_name, input_tokens, output_tokens)})
    return pd.DataFrame(rows).sort_values("cost_usd").reset_index(drop=True)


if __name__ == "__main__":
    print("GPT-4, 100 in / 700 out:", calculate_cost("gpt-4-0314", 100, 700))
    print("GPT-3.5, 100 in / 700 out:", calculate_cost("gpt-3.5-turbo-0301", 100, 700))
    print("Unpriced model:", calculate_cost("qwq-32b", 100, 700))
    print()
    print(compare_models(100, 700).head(5))
    print()
    print(compare_models(100, 700).tail(5))