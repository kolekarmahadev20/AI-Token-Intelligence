# Check your data page: upload a CSV of prompts to get predicted tokens and costs, and see how accurate the predictions are
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.title(":material/upload_file: Check Your Data")
st.caption("Predict the answer length and cost for many prompts at once, and see how accurate our predictions are.")

with st.spinner("Loading the prediction model. The first time takes about 30 seconds..."):
    from src.cost_engine.cost import calculate_cost
    from src.models.predict import predict_tokens

with st.expander(":material/help: How to use this page", expanded=True):
    st.markdown("""
1. **Get a file:** download the sample CSV below (100 real prompts our model never saw in training, with their real answer lengths), or use the empty template for your own prompts
2. **Upload it** in step 2
3. **Read the results:** if the file has real answer lengths, you will see how close our predictions were
""")

sample_file = Path(__file__).resolve().parents[1] / "sample_check.csv"
template = pd.DataFrame({"prompt": ["What is the capital of Ireland?", "Explain how a neural network learns."], "model": ["gpt-4-0314", "gpt-3.5-turbo-0301"], "language": ["English", "English"], "actual_output_tokens": [None, None]})

with st.container(border=True):
    st.markdown("#### Step 1: Get a CSV file")
    left, right = st.columns(2)
    if sample_file.exists():
        left.download_button("Sample CSV (100 prompts)", sample_file.read_bytes(), "sample_check.csv", "text/csv", icon=":material/download:", width="stretch")
    right.download_button("Empty template", template.to_csv(index=False).encode("utf-8"), "template.csv", "text/csv", icon=":material/description:", width="stretch")
    st.markdown("""
| Column | Needed? | Example |
|---|---|---|
| `prompt` | **Yes** | What is the capital of Ireland? |
| `model` | No | gpt-4-0314 |
| `language` | No | English |
| `actual_output_tokens` | No, only to check accuracy | 230 |
""")

with st.container(border=True):
    st.markdown("#### Step 2: Upload it")
    default_model = st.selectbox("Model to use when a row has no model", ["gpt-4-0314", "gpt-3.5-turbo-0301", "gemini-2.5-flash", "claude-sonnet-4-20250514"])
    uploaded = st.file_uploader("Your CSV file (up to 300 prompts)", type="csv")

if uploaded is None:
    st.info("Upload a CSV file to see the results here.", icon=":material/arrow_upward:")
    st.stop()

try:
    data = pd.read_csv(uploaded)
except Exception:
    st.error("This file could not be read as a CSV. Try saving it again as CSV (comma separated).")
    st.stop()

if "prompt" not in data.columns:
    st.error("The CSV needs a column called **prompt**. Download the template to see the right format.")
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

st.markdown("#### Step 3: Results")
first, second, third = st.columns(3)
first.metric("Prompts", len(table), border=True)
second.metric("Predicted answer tokens in total", f"{table['predicted_output_tokens'].sum():,}", border=True)
third.metric("Predicted cost in total", f"${table['cost_usd'].sum():,.4f}", help="Rows with an unpriced model are left out.", border=True)
if table["cost_usd"].isna().any():
    st.warning(f"{table['cost_usd'].isna().sum()} rows use a model with no price, so they are left out of the total cost.")

has_actual = "actual_output_tokens" in table.columns and table["actual_output_tokens"].notna().any()
tab_names = [":material/verified: How accurate were we?", ":material/table: All results"] if has_actual else [":material/table: All results"]
tabs = st.tabs(tab_names)

if has_actual:
    with tabs[0]:
        checked = table.dropna(subset=["actual_output_tokens"])
        baseline = 694.3
        error = (checked["predicted_output_tokens"] - checked["actual_output_tokens"]).abs()
        baseline_error = (baseline - checked["actual_output_tokens"]).abs()
        inside = ((checked["actual_output_tokens"] >= checked["low"]) & (checked["actual_output_tokens"] <= checked["high"])).mean() * 100
        total_difference = (checked["predicted_output_tokens"].sum() / checked["actual_output_tokens"].sum() - 1) * 100

        a, b, c, d = st.columns(4)
        a.metric("Our average error", f"{error.mean():.0f} tokens", help="Mean Absolute Error (MAE): on average, how far our prediction was from the real answer length.", border=True)
        b.metric("Error of a simple guess", f"{baseline_error.mean():.0f} tokens", help="The error if we always guessed the average answer length (694 tokens). Our model should beat this.", border=True)
        c.metric("Real answers inside our range", f"{inside:.0f}%", help="How often the real answer length was between our low and high estimate. We aim for about 80%.", border=True)
        d.metric("Total tokens: predicted vs real", f"{total_difference:+.1f}%", help="Useful for budgets: how close the total for all prompts was.", border=True)

        if error.mean() < baseline_error.mean():
            st.info(f"Our model's error is **{(1 - error.mean() / baseline_error.mean()) * 100:.0f}% smaller** than always guessing the average ({baseline:.0f} tokens).", icon=":material/check_circle:")
        else:
            st.warning("On this file our model did not beat always guessing the average.")

        with st.container(border=True):
            st.markdown("**Predicted vs real answer length**")
            top = max(checked["actual_output_tokens"].max(), checked["predicted_output_tokens"].max())
            points = alt.Chart(checked).mark_circle(size=70, opacity=0.6, color="#1D4ED8").encode(
                x=alt.X("actual_output_tokens", title="Real answer tokens"),
                y=alt.Y("predicted_output_tokens", title="Predicted answer tokens"),
                tooltip=["prompt", "model", alt.Tooltip("actual_output_tokens", title="Real"), alt.Tooltip("predicted_output_tokens", title="Predicted")]
            )
            perfect = alt.Chart(pd.DataFrame({"x": [0, top], "y": [0, top]})).mark_line(color="gray", strokeDash=[4, 4]).encode(x="x", y="y")
            st.altair_chart(points + perfect, width="stretch")
            st.caption("Each dot is one prompt. Dots on the dashed line were predicted perfectly. Very long answers are usually under-predicted, because they are rare in the training data.")

with tabs[-1]:
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "prompt": st.column_config.TextColumn("Prompt", width="large"),
            "model": "Model",
            "language": "Language",
            "actual_output_tokens": st.column_config.NumberColumn("Real answer tokens", format="%d"),
            "input_tokens": "Prompt tokens",
            "predicted_output_tokens": "Predicted answer tokens",
            "low": "Low estimate",
            "high": "High estimate",
            "cost_usd": st.column_config.NumberColumn("Predicted cost", format="$%.5f"),
            "known_model": st.column_config.CheckboxColumn("Model in training data")
        }
    )
    st.download_button("Download the results as CSV", table.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv", icon=":material/download:")
