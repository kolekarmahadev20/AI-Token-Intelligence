import datetime
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

root = Path(__file__).resolve().parents[2]
load_dotenv(root / ".env")
db = MongoClient(os.getenv("MONGO_URI"))[os.getenv("MONGO_DB")]

fields = {"_id": 0, "record_id": 1, "model": 1, "input_tokens": 1, "output_tokens": 1, "prompt_chars": 1, "language": 1}
wildchat = pd.DataFrame(list(db["processed_wildchat"].find({}, fields)))
arena = pd.DataFrame(list(db["processed_token_member_2"].find({}, fields)))

language_names = {"en": "English", "zh": "Chinese", "ru": "Russian", "es": "Spanish", "fr": "French", "de": "German", "ja": "Japanese", "ko": "Korean", "pt": "Portuguese", "it": "Italian"}
arena["language"] = arena["language"].map(language_names).fillna("Other")
data = pd.concat([wildchat, arena], ignore_index=True)

top_languages = list(data["language"].value_counts().head(8).index)
data["language"] = data["language"].where(data["language"].isin(top_languages), "Other")
top_models = list(data["model"].value_counts().head(20).index)
data["model"] = data["model"].where(data["model"].isin(top_models), "Other")

X = pd.get_dummies(data[["input_tokens", "prompt_chars", "language", "model"]], columns=["language", "model"])
y = data["output_tokens"]
groups = data["record_id"].str.replace(r"_(a|b)$", "", regex=True)
train_index, test_index = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups))

embedding_file = root / "data" / "processed" / "prompt_embeddings.npy"
if embedding_file.exists():
    embeddings = np.load(embedding_file)
    print("Loaded saved embeddings")
else:
    texts = {}
    for name in ["processed_wildchat", "processed_token_member_2"]:
        for doc in db[name].find({}, {"_id": 0, "record_id": 1, "prompt_text": 1}):
            texts[doc["record_id"]] = doc["prompt_text"]
    prompts = data["record_id"].map(texts).fillna("").str[:2000].tolist()
    print("Creating embeddings, this takes about 12 minutes")
    embeddings = SentenceTransformer("all-MiniLM-L6-v2").encode(prompts, batch_size=64, show_progress_bar=True)
    np.save(embedding_file, embeddings)

if len(embeddings) != len(data):
    raise ValueError("The saved embeddings do not match the data. Delete prompt_embeddings.npy and run again.")

pca = PCA(n_components=20, random_state=42)
pca.fit(embeddings[train_index])
reduced = pd.DataFrame(pca.transform(embeddings), columns=["emb_" + str(i) for i in range(20)])
X_b = pd.concat([X, reduced], axis=1)

forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1)
forest.fit(X_b.iloc[train_index], y.iloc[train_index])

y_test = y.iloc[test_index]
prediction = forest.predict(X_b.iloc[test_index])
baseline_mae = mean_absolute_error(y_test, np.full(len(y_test), y.iloc[train_index].mean()))
mae = mean_absolute_error(y_test, prediction)
rmse = np.sqrt(mean_squared_error(y_test, prediction))
total_difference = (prediction.sum() / y_test.sum() - 1) * 100

print("Training rows:", len(train_index), "| Test rows:", len(test_index))
print("Baseline MAE:", round(baseline_mae, 1))
print("Random Forest B MAE:", round(mae, 1), "| RMSE:", round(rmse, 1))
print("Total tokens difference:", round(total_difference, 1), "%")

joblib.dump({"model": forest, "pca": pca, "columns": list(X_b.columns), "top_languages": top_languages, "top_models": top_models}, root / "models" / "forest_b.joblib")

db["model_results"].insert_one({
    "task": "output_token_prediction_final",
    "features": "input_tokens, prompt_chars, language, model, 20 embedding components (turns removed)",
    "train_rows": len(train_index),
    "test_rows": len(test_index),
    "baseline_mae": round(float(baseline_mae), 1),
    "mae": round(float(mae), 1),
    "rmse": round(float(rmse), 1),
    "total_difference_pct": round(float(total_difference), 1),
    "run_at": datetime.datetime.now()
})
print("Model saved to models/forest_b.joblib and result saved to model_results")