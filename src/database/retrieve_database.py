import os
import pandas as pd
import certifi

from dotenv import load_dotenv
from pymongo import MongoClient

# 1. Load environment variables
load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB")


def retrieve_dataset():

    # 2. Connect to MongoDB
    client = MongoClient(
        MONGO_URI,
        tlsCAFile=certifi.where()
    )

    try:
        db = client[MONGO_DB]

        # 3. Access uploaded collection
        collection = db["raw_token_member_3"]

        # 4. Verify document count
        total_records = collection.count_documents({})

        print("\n========== MONGODB DATA RETRIEVAL ==========")
        print("Database:", MONGO_DB)
        print("Collection:", collection.name)
        print("Total Documents:", total_records)

        # 5. Retrieve records
        records = list(
            collection.find({}, {"_id": 0})
        )

        df = pd.DataFrame(records)

        print("\nDataset Shape:")
        print(df.shape)

        print("\nDataset Information:")
        df.info()

        print("\nFirst Five Records:")
        print(df.head())

        return df

    finally:
        client.close()


if __name__ == "__main__":

    df = retrieve_dataset()