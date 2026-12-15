import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
db = MongoClient(os.getenv("MONGO_URI"))[os.getenv("MONGO_DB")]

st.set_page_config(page_title="Usage Analytics", layout="wide")
st.title("Usage Analytics")
st.write("How many tokens AI requests use, what they cost, and which models use the most.")


@st.cache_data
def load_burstgpt():
    fields = {"_id": 0, "Timestamp": 1, "Model": 1, "Request tokens": 1, "Response tokens": 1, "cost_usd": 1}
    return pd.DataFrame(list(db["processed_token_member_3"].find({}, fields)))


@st.cache_data
def load_chats():
    fields = {"_id": 0, "model": 1, "input_tokens": 1, "output_tokens": 1}
    wildchat = pd.DataFrame(list(db["processed_wildchat"].find({}, fields)))
    arena = pd.DataFrame(list(db["processed_token_member_2"].find({}, fields)))
    return pd.concat([wildchat, arena], ignore_index=True)


with st.spinner("Loading data from MongoDB..."):
    burst = load_burstgpt()
    chats = load_chats()

burst["tokens"] = burst["Request tokens"] + burst["Response tokens"]
burst["hour"] = burst["Timestamp"] // 3600

prompt_share = burst["Request tokens"].sum() / burst["tokens"].sum() * 100
first, second, third, fourth = st.columns(4)
first.metric("Requests", f"{len(burst):,}")
second.metric("Total tokens", f"{burst['tokens'].sum():,}")
third.metric("Total cost (USD)", f"${burst['cost_usd'].sum():,.2f}")
fourth.metric("Tokens that are prompt", f"{prompt_share:.0f}%")

st.subheader("Usage per hour")
hourly = burst.groupby("hour")[["tokens", "cost_usd"]].sum()
left, right = st.columns(2)
left.write("Tokens per hour")
left.line_chart(hourly["tokens"])
right.write("Cost per hour (USD)")
right.line_chart(hourly["cost_usd"])
st.caption("BurstGPT log: about 10 days of real ChatGPT and GPT-4 usage. Hour 0 is the start of the log.")

st.subheader("ChatGPT vs GPT-4")
by_model = burst.groupby("Model").agg(requests=("tokens", "count"), tokens=("tokens", "sum"), cost_usd=("cost_usd", "sum"))
by_model["% of requests"] = (by_model["requests"] / by_model["requests"].sum() * 100).round(1)
by_model["% of cost"] = (by_model["cost_usd"] / by_model["cost_usd"].sum() * 100).round(1)
by_model["cost_usd"] = by_model["cost_usd"].round(2)
st.dataframe(by_model)
gpt4 = by_model.loc["GPT-4"]
st.write(f"GPT-4 is only **{gpt4['% of requests']}%** of the requests but **{gpt4['% of cost']}%** of the cost.")

st.subheader("Prompt and answer length by model")
top_models = chats["model"].value_counts().head(10).index
averages = chats[chats["model"].isin(top_models)].groupby("model")[["input_tokens", "output_tokens"]].mean().round(0)
averages = averages.sort_values("output_tokens", ascending=False)
st.bar_chart(averages, stack=False)
st.caption("WildChat and Chatbot Arena: average prompt and answer tokens for the 10 models with the most records.")