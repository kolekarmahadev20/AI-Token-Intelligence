import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st

from src.cost_engine.cost import calculate_cost
from src.models.predict import predict_tokens

st.set_page_config(page_title="Check Your Data", layout="wide")
st.title("Check Your Data")
st.write("Upload a CSV of your prompts to get the predicted answer length and cost for each one. If you also add the real answer length, the page shows how accurate our predictions were.")

st.markdown("""
**CSV columns**
- `prompt` (required): the text you send to the AI
- `model` (optional): for example gpt-4-0314
- `language` (optional): for example English
- `actual_output_tokens` (optional): the real length of the answer, to check our accuracy
""")

sample_file = Path(__file__).resolve().parents[1] / "sample_check.csv"
if sample_file.exists():
    st.download_button("Download a sample CSV (100 test prompts with real answer lengths)", sample_file.read_bytes(), "sample_check.csv", "text/csv")

default_model = st.selectbox("Model to use when a row has no model", ["gpt-4-0314", "gpt-3.5-turbo-0301", "gemini-2.5-flash", "claude-sonnet-4-20250514"])
uploaded = st.file_uploader("Upload your CSV", type="csv")

if uploaded is None:
    st.stop()

try:
    data = pd.read_csv(uploaded)
except Exception:
    st.error("This file could not be read as a CSV.")
    st.stop()

if "prompt" not in data.columns:
    st.error("The CSV needs a column called prompt.")
    st.stop()

data["prompt"] = data["prompt"].fillna("").astype(str)
data = data[data["prompt"].str.strip() != ""].head(300).reset_index(drop=True)
if data.empty:
    st.error("No prompts found in the file.")
    st.stop()

if "model" not in data.columns:
    data["model"] = default_model
data["model"] = data["model"].fillna(default_model)
if "language" not in data.columns:
    data["language"] = "English"
data["language"] = data["language"].fillna("English")

results = []
progress = st.progress(0.0, "Predicting...")
for i, row in data.iterrows():
    result = predict_tokens(row["prompt"], row["model"], row["language"])
    result["cost_usd"] = calculate_cost(row["model"], result["input_tokens"], result["predicted_output_tokens"])
    results.append(result)
    progress.progress((i + 1) / len(data), f"Predicting... {i + 1} of {len(data)}")
progress.empty()

results = pd.DataFrame(results)
table = pd.concat([data, results[["input_tokens", "predicted_output_tokens", "low", "high", "cost_usd", "known_model"]]], axis=1)

first, second, third = st.columns(3)
first.metric("Prompts", len(table))
second.metric("Predicted answer tokens in total", f"{table['predicted_output_tokens'].sum():,}")
third.metric("Predicted cost in total (USD)", f"${table['cost_usd'].sum():,.4f}")
if table["cost_usd"].isna().any():
    st.warning(f"{table['cost_usd'].isna().sum()} rows use a model with no price, so they are left out of the total cost.")

if "actual_output_tokens" in table.columns:
    checked = table.dropna(subset=["actual_output_tokens"])
    if not checked.empty:
        st.subheader("How accurate were the predictions?")
        baseline = 694.3
        error = (checked["predicted_output_tokens"] - checked["actual_output_tokens"]).abs()
        baseline_error = (baseline - checked["actual_output_tokens"]).abs()
        inside = ((checked["actual_output_tokens"] >= checked["low"]) & (checked["actual_output_tokens"] <= checked["high"])).mean() * 100
        total_difference = (checked["predicted_output_tokens"].sum() / checked["actual_output_tokens"].sum() - 1) * 100

        a, b, c, d = st.columns(4)
        a.metric("Our average error (MAE)", f"{error.mean():.0f} tokens")
        b.metric("Error if we always guess the average", f"{baseline_error.mean():.0f} tokens")
        c.metric("Real answers inside our range", f"{inside:.0f}%")
        d.metric("Total tokens: predicted vs real", f"{total_difference:+.1f}%")

        if error.mean() < baseline_error.mean():
            st.success(f"Our model's error is {(1 - error.mean() / baseline_error.mean()) * 100:.0f}% smaller than always guessing the average ({baseline:.0f} tokens).")
        else:
            st.warning("On this file our model did not beat always guessing the average.")

        top = max(checked["actual_output_tokens"].max(), checked["predicted_output_tokens"].max())
        points = alt.Chart(checked).mark_circle(size=60, opacity=0.6).encode(
            x=alt.X("actual_output_tokens", title="Real answer tokens"),
            y=alt.Y("predicted_output_tokens", title="Predicted answer tokens"),
            tooltip=["prompt", "model", "actual_output_tokens", "predicted_output_tokens"]
        )
        perfect = alt.Chart(pd.DataFrame({"x": [0, top], "y": [0, top]})).mark_line(color="gray", strokeDash=[4, 4]).encode(x="x", y="y")
        st.altair_chart(points + perfect)
        st.caption("Each dot is one prompt. Dots on the dashed line were predicted perfectly.")

st.subheader("Results")
st.dataframe(table, hide_index=True)
st.download_button("Download the results as CSV", table.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")