from pymongo import UpdateOne

from src.cost_engine.cost import calculate_cost, db

collections = [
    ("processed_wildchat", "model", "input_tokens", "output_tokens"),
    ("processed_token_member_2", "model", "input_tokens", "output_tokens"),
    ("processed_token_member_3", "Model", "Request tokens", "Response tokens")
]

for name, model_field, input_field, output_field in collections:
    batch = []
    priced = 0
    unpriced = 0
    for doc in db[name].find({}, {model_field: 1, input_field: 1, output_field: 1}):
        cost = calculate_cost(doc[model_field], doc[input_field], doc[output_field])
        if cost is None:
            unpriced += 1
        else:
            priced += 1
        batch.append(UpdateOne({"_id": doc["_id"]}, {"$set": {"cost_usd": cost}}))
        if len(batch) == 1000:
            db[name].bulk_write(batch)
            batch = []
    if batch:
        db[name].bulk_write(batch)
    print(name, "- priced:", priced, "| no price:", unpriced)