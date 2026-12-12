import os
from pymongo import MongoClient
from dotenv import load_dotenv
from pprint import pprint

load_dotenv()

client = MongoClient(os.getenv("MONGO_URI"))

db = client["AI-Token-Intelligence"]

print("\n========== MONGODB COLLECTIONS ==========")

collections = db.list_collection_names()

for name in collections:
    collection = db[name]

    print(f"\nCollection: {name}")
    print(f"Total Documents: {collection.count_documents({})}")

    print("\nSample Document:")
    pprint(collection.find_one())

client.close()