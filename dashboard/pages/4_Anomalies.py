# Anomalies page: hours with unusual AI usage in the BurstGPT log and why they were flagged
import os

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
db = MongoClient(os.getenv("MONGO_URI"))[os.getenv("MONGO_DB")]

st.title(":material/warning: Anomalies")
st.caption("Hours when AI usage looked unusual, such as sudden spikes, cost jumps, many failed requests or no requests at all.")

with st.expander(":material/help: What is an anomaly and how do we find it?"):
    st.markdown("""
An **anomaly** is an hour that looks very different from a normal hour. It could mean a bug sending too many requests, a sudden rise in cost, or an outage.

**How we find them:**
1. We split the 10-day BurstGPT log into **236 hours**
2. For each hour we measure the number of requests, tokens, cost, prompt and answer length, the share of GPT-4 requests and the share of failed requests
3. An **Isolation Forest** (a machine learning model) learns what normal hours look like and flags the strangest ones
4. Hours with **no requests at all** are flagged by a simple rule, because they may be an outage
5. Each flagged hour gets a plain-English **reason**
""")


@st.cache_data
def load_hourly():
    rows = db["processed_token_member_3"].find({}, {"_id": 0, "Timestamp": 1})
    hours = pd.DataFrame(list(rows))["Timestamp"] // 3600
    counts = hours.value_counts().reindex(range(hours.max() + 1), fill_value=0)
    return pd.DataFrame({"hour": counts.index, "requests": counts.values})


@st.cache_data
def load_anomalies():
    fields = {"_id": 0, "hour": 1, "method": 1, "requests": 1, "total_tokens": 1, "cost_usd": 1, "anomaly_score": 1, "also_flagged_by_rule": 1, "reason": 1}
    return pd.DataFrame(list(db["anomaly_results"].find({}, fields)))


with st.spinner("Loading data from MongoDB..."):
    hourly = load_hourly()
    anomalies = load_anomalies()

anomalies["type"] = anomalies["method"].map({"isolation_forest": "Unusual hour", "no_requests_rule": "No requests"})
forest = anomalies[anomalies["method"] == "isolation_forest"]
empty = anomalies[anomalies["method"] == "no_requests_rule"]

first, second, third = st.columns(3)
first.metric(":material/schedule: Hours checked", len(hourly), help="The BurstGPT log covers about 10 days.", border=True)
second.metric(":material/error: Unusual hours", len(forest), help="Found by the Isolation Forest model.", border=True)
third.metric(":material/cloud_off: Empty hours", len(empty), help="Hours with no requests at all: possible outages or gaps in the log.", border=True)

top = forest.sort_values("anomaly_score", ascending=False).iloc[0]
st.info(f"**Most unusual hour: {top['hour']}**: {top['reason']}.", icon=":material/priority_high:")

with st.container(border=True):
    st.markdown("**Requests per hour** (hover over a dot to see why that hour was flagged)")
    line = alt.Chart(hourly).mark_line(color="#1D4ED8").encode(
        x=alt.X("hour", title="Hour since the log started"),
        y=alt.Y("requests", title="Requests")
    )
    points = alt.Chart(anomalies).mark_circle(size=110, opacity=0.9).encode(
        x="hour",
        y="requests",
        color=alt.Color("type", title="Flag", scale=alt.Scale(domain=["Unusual hour", "No requests"], range=["#DC2626", "#F59E0B"])),
        tooltip=[alt.Tooltip("hour", title="Hour"), alt.Tooltip("requests", title="Requests"), alt.Tooltip("reason", title="Why")]
    )
    st.altair_chart(line + points, width="stretch")
    st.caption("Red dots: unusual hours found by the model. Orange dots: hours with no requests.")

st.subheader("Why each hour was flagged")
unusual_tab, empty_tab = st.tabs([f":material/error: Unusual hours ({len(forest)})", f":material/cloud_off: No requests ({len(empty)})"])

with unusual_tab:
    st.dataframe(
        forest.sort_values("anomaly_score", ascending=False)[["hour", "reason", "requests", "total_tokens", "cost_usd", "anomaly_score", "also_flagged_by_rule"]],
        hide_index=True,
        width="stretch",
        column_config={
            "hour": "Hour",
            "reason": st.column_config.TextColumn("Why it was flagged", width="large"),
            "requests": "Requests",
            "total_tokens": st.column_config.NumberColumn("Tokens", format="%d"),
            "cost_usd": st.column_config.NumberColumn("Cost", format="$%.2f"),
            "anomaly_score": st.column_config.ProgressColumn("How unusual", min_value=0.5, max_value=0.7, format="%.3f", help="Isolation Forest score. Higher means more unusual."),
            "also_flagged_by_rule": st.column_config.CheckboxColumn("Rule agrees", help="A simple rule (more than 3x a normal hour) flagged this hour too.")
        }
    )
    st.caption("Hours with only a few requests (for example 1 or 4) can look unusual by chance, so their reason says so.")

with empty_tab:
    st.dataframe(
        empty.sort_values("hour")[["hour", "reason"]],
        hide_index=True,
        width="stretch",
        column_config={"hour": "Hour", "reason": st.column_config.TextColumn("Why it was flagged", width="large")}
    )
