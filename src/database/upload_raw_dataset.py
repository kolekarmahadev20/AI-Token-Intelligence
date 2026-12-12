import os
import pandas as pd
import certifi

from dotenv import load_dotenv
from pymongo import MongoClient


# 1. Load environment variables
load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB")


# 2. Load first 100,000 CSV records
df = pd.read_csv(
    "data/raw/raw_Member_3.csv",
    nrows=100000
)

print("Dataset loaded successfully!")
print("Total records:", len(df))


# 3. Connect to MongoDB
client = MongoClient(
    MONGO_URI,
    tlsCAFile=certifi.where()
)

db = client[MONGO_DB]

# Create a separate collection
collection = db["raw_token_member_3"]


# 4. Remove previous sample upload, if any
collection.delete_many({})


# 5. Insert records in batches
batch_size = 10000

for start in range(0, len(df), batch_size):

    batch = df.iloc[start:start + batch_size]

    records = batch.to_dict(orient="records")

    collection.insert_many(records)

    print("Uploaded:", min(start + batch_size, len(df)))


# 6. Verify uploaded records
mongodb_count = collection.count_documents({})

print("\n========== UPLOAD SUMMARY ==========")

print("CSV records:", len(df))
print("MongoDB records:", mongodb_count)

if len(df) == mongodb_count:
    print("Verification successful!")
else:
    print("Verification failed!")


# 7. Close connection
client.close()