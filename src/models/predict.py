from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tiktoken
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

model_file = Path(__file__).resolve().parents[2] / "models" / "forest_b.joblib"
saved = joblib.load(model_file)

forest = saved["model"]
pca = saved["pca"]
columns = saved["columns"]
top_languages = saved["top_languages"]
top_models = saved["top_models"]

encoder = tiktoken.get_encoding("cl100k_base")
embedder = SentenceTransformer("all-MiniLM-L6-v2")


def predict_tokens(prompt, model_name, language="English", turns=1):
    known_model = model_name in top_models
    if language not in top_languages:
        language = "Other"
    if not known_model:
        model_name = "Other"

    row = {
        "input_tokens": len(encoder.encode(prompt, disallowed_special=())),
        "prompt_chars": len(prompt),
        "turns": turns,
        "language_" + language: 1,
        "model_" + model_name: 1
    }

    vector = pca.transform(embedder.encode([prompt[:2000]]))[0]
    for i in range(len(vector)):
        row["emb_" + str(i)] = vector[i]

    features = pd.DataFrame([row]).reindex(columns=columns, fill_value=0)

    tree_predictions = [tree.predict(features.values)[0] for tree in forest.estimators_]

    return {
        "input_tokens": row["input_tokens"],
        "predicted_output_tokens": round(float(np.mean(tree_predictions))),
        "low": round(float(np.percentile(tree_predictions, 5))),
        "high": round(float(np.percentile(tree_predictions, 95))),
        "range_note": "About 8 in 10 real answers fall inside this range (measured on test data).",
        "known_model": known_model
    }


if __name__ == "__main__":
    print(predict_tokens("Explain machine learning and its practical applications.", "gpt-4-0314"))
    print(predict_tokens("What is 2 + 2?", "gpt-3.5-turbo-0301"))
    print(predict_tokens("Write a Python function to sort a list.", "qwq-32b"))