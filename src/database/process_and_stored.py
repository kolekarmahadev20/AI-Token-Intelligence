import os
import pandas as pd
import certifi

from dotenv import load_dotenv
from pymongo import MongoClient


# 1. Load environment variables
load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB")


def process_and_store():

    client = MongoClient(
        MONGO_URI,
        tlsCAFile=certifi.where()
    )

    try:

        db = client[MONGO_DB]

        # 2. Access raw and processed collections
        raw_collection = db["raw_token_member_3"]

        processed_collection = db[
            "processed_token_member_3"
        ]

        # 3. Retrieve raw records
        records = list(
            raw_collection.find({}, {"_id": 0})
        )

        df = pd.DataFrame(records)

        print("\n========== RAW DATA ==========")
        print("Original records:", len(df))

        if df.empty:
            print("No records found in the raw collection.")
            return

        # 4. Handle missing values
        df.replace(r"^\s*$", pd.NA, regex=True, inplace=True)

        # 5. Convert data types
        df["Timestamp"] = pd.to_numeric(
            df["Timestamp"], errors="coerce"
        )

        df["Model"] = df["Model"].astype("string").str.strip()

        df["Log Type"] = df["Log Type"].astype("string").str.strip()

        token_columns = [
            "Request tokens",
            "Response tokens",
            "Total tokens"
        ]

        for column in token_columns:

            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

        # 6. Remove records containing missing values
        df.dropna(inplace=True)

        # 7. Remove negative token values
        df = df[
            (df["Request tokens"] >= 0) &
            (df["Response tokens"] >= 0) &
            (df["Total tokens"] >= 0)
        ]

        # 8. Validate total tokens
        df = df[
            df["Total tokens"] ==
            df["Request tokens"] + df["Response tokens"]
        ]

        # 9. Remove duplicate records
        df.drop_duplicates(inplace=True)

        # 10. Reset index
        df.reset_index(drop=True, inplace=True)

        # 11. Convert numeric columns to integer
        for column in token_columns:
            df[column] = df[column].astype("int64")

        df["Timestamp"] = df["Timestamp"].astype("int64")

        print("\n========== PROCESSING SUMMARY ==========")

        print("Processed records:", len(df))

        print("Removed records:",
              len(records) - len(df))

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nDuplicate records:", df.duplicated().sum())

        print("\nProcessed dataset shape:", df.shape)

        print("\nFirst five processed records:")
        print(df.head())

        # 12. Clear previous processed collection data
        processed_collection.delete_many({})

        # 13. Store processed records in MongoDB
        batch_size = 10000

        for start in range(0, len(df), batch_size):

            batch = df.iloc[start:start + batch_size]

            documents = batch.to_dict(orient="records")

            processed_collection.insert_many(documents)

            print(
                "Stored:",
                min(start + batch_size, len(df))
            )

        # 14. Verify MongoDB records
        stored_count = processed_collection.count_documents({})

        print("\n========== MONGODB STORAGE SUMMARY ==========")

        print("Processed DataFrame records:", len(df))
        print("MongoDB stored records:", stored_count)

        if len(df) == stored_count:
            print("Verification successful!")
        else:
            print("Verification failed!")

    finally:
        client.close()


if __name__ == "__main__":
    process_and_store()