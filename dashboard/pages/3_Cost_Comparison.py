import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import streamlit as st

from src.cost_engine.cost import compare_models, prices
from src.recommendations.recommend import win_rates

st.set_page_config(page_title="Cost Comparison", layout="wide")
st.title("Cost Comparison")
st.write("Enter the size of a request to see what it would cost on each AI model.")

first, second, third = st.columns(3)
input_tokens = first.number_input("Prompt tokens", min_value=0, value=100, step=50)
output_tokens = second.number_input("Answer tokens", min_value=0, value=700, step=50)
requests_per_day = third.number_input("Requests per day", min_value=1, value=10000, step=1000)

table = compare_models(input_tokens, output_tokens)
table = table[~table["model"].isin(["ChatGPT", "GPT-4"])].reset_index(drop=True)
table["cost per day (USD)"] = (table["cost_usd"] * requests_per_day).round(2)
table["price per 1M prompt tokens"] = table["model"].map(lambda name: prices[name]["input_per_million"])
table["price per 1M answer tokens"] = table["model"].map(lambda name: prices[name]["output_per_million"])
table["Arena win rate %"] = table["model"].map(win_rates)
table = table.rename(columns={"cost_usd": "cost per request (USD)"})

cheapest = table.iloc[0]
dearest = table.iloc[-1]
left, middle, right = st.columns(3)
left.metric("Cheapest model", cheapest["model"], f"${cheapest['cost per day (USD)']:,.2f} per day", delta_color="off")
middle.metric("Most expensive model", dearest["model"], f"${dearest['cost per day (USD)']:,.2f} per day", delta_color="off")
if cheapest["cost per request (USD)"] > 0:
    right.metric("Difference", f"{dearest['cost per request (USD)'] / cheapest['cost per request (USD)']:,.0f}x")

st.subheader("Cost per day for each model")
st.bar_chart(table.set_index("model")["cost per day (USD)"], horizontal=True, sort=False)

st.subheader("All models")
st.dataframe(table, hide_index=True)
st.caption("Prices: LiteLLM snapshot in US dollars. Win rate: share of Chatbot Arena battles the model won (only models with 100+ battles). A cheaper model may give worse answers, so check the quality for your task.")