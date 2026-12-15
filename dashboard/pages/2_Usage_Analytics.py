# Usage analytics page: token usage and cost over time and by model
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
db = MongoClient(os.getenv("MONGO_URI"))[os.getenv("MONGO_DB")]

st.title(":material/monitoring: Usage Analytics")
st.caption("How real people use AI: how many tokens, how much money, and which models cost the most.")

with st.expander(":material/help: What am I looking at?"):
    st.markdown("""
- **BurstGPT** is a real log of about 90,000 ChatGPT and GPT-4 requests over 10 days. We use it for the totals, the hourly charts and the model comparison
- **WildChat** and **Chatbot Arena** are real conversations. We use them to compare prompt and answer lengths across models
- Costs are worked out with today's prices from the LiteLLM price list
""")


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
first.metric("Requests", f"{len(burst) / 1000:.0f}K", help=f"{len(burst):,} AI requests in the BurstGPT log.", border=True)
second.metric("Tokens", f"{burst['tokens'].sum() / 1000000:.1f}M", help=f"{burst['tokens'].sum():,} tokens: prompt tokens + answer tokens for all requests.", border=True)
third.metric("Cost", f"${burst['cost_usd'].sum():,.0f}", help=f"${burst['cost_usd'].sum():,.2f}: what all these requests would cost at today's prices.", border=True)
fourth.metric("In prompts", f"{prompt_share:.0f}%", help="Share of all tokens that were in the prompts. The rest were in the answers.", border=True)

by_model = burst.groupby("Model").agg(requests=("tokens", "count"), tokens=("tokens", "sum"), cost_usd=("cost_usd", "sum"))
by_model["share_requests"] = by_model["requests"] / by_model["requests"].sum() * 100
by_model["share_cost"] = by_model["cost_usd"] / by_model["cost_usd"].sum() * 100
gpt4 = by_model.loc["GPT-4"]
st.info(f"**Key finding:** GPT-4 was only **{gpt4['share_requests']:.0f}%** of the requests but **{gpt4['share_cost']:.0f}%** of the cost. Choosing the right model matters more than anything else for saving money.", icon=":material/key:")

time_tab, model_tab, length_tab = st.tabs([":material/schedule: Over time", ":material/compare: ChatGPT vs GPT-4", ":material/straighten: Prompt vs answer length"])

with time_tab:
    hourly = burst.groupby("hour")[["tokens", "cost_usd"]].sum()
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Tokens per hour**")
        st.line_chart(hourly["tokens"], x_label="Hour since the log started", y_label="Tokens")
    with right.container(border=True):
        st.markdown("**Cost per hour (USD)**")
        st.line_chart(hourly["cost_usd"], x_label="Hour since the log started", y_label="US dollars")
    st.caption("You can see a daily pattern (busy and quiet hours) and a big burst of usage near the end of the log. The Anomalies page explains the unusual hours.")

with model_tab:
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Share of requests (%)**")
        st.bar_chart(by_model["share_requests"], y_label="% of requests")
    with right.container(border=True):
        st.markdown("**Share of cost (%)**")
        st.bar_chart(by_model["share_cost"], y_label="% of cost")
    st.dataframe(
        by_model.reset_index(),
        hide_index=True,
        width="stretch",
        column_config={
            "Model": "Model",
            "requests": st.column_config.NumberColumn("Requests", format="%d"),
            "tokens": st.column_config.NumberColumn("Tokens", format="%d"),
            "cost_usd": st.column_config.NumberColumn("Cost", format="$%.2f"),
            "share_requests": st.column_config.NumberColumn("% of requests", format="%.1f%%"),
            "share_cost": st.column_config.NumberColumn("% of cost", format="%.1f%%")
        }
    )

with length_tab:
    top_models = chats["model"].value_counts().head(10).index
    averages = chats[chats["model"].isin(top_models)].groupby("model")[["input_tokens", "output_tokens"]].mean().round(0)
    averages = averages.sort_values("output_tokens", ascending=False)
    averages.columns = ["Prompt tokens", "Answer tokens"]
    with st.container(border=True):
        st.markdown("**Average prompt and answer length for the 10 most used models**")
        st.bar_chart(averages, stack=False, y_label="Average tokens")
    st.caption("From WildChat and Chatbot Arena. Some models give much longer answers to the same kind of prompt, which makes them cost more.")
