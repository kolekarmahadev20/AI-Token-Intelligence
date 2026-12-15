import os

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
db = MongoClient(os.getenv("MONGO_URI"))[os.getenv("MONGO_DB")]

st.set_page_config(page_title="Anomalies", layout="wide")
st.title("Anomalies")
st.write("Hours where AI usage looked unusual, found by an Isolation Forest model, plus hours with no requests at all.")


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

forest = anomalies[anomalies["method"] == "isolation_forest"]
empty = anomalies[anomalies["method"] == "no_requests_rule"]

first, second, third = st.columns(3)
first.metric("Hours checked", len(hourly))
second.metric("Unusual hours (Isolation Forest)", len(forest))
third.metric("Hours with no requests", len(empty))

st.subheader("Requests per hour")
line = alt.Chart(hourly).mark_line().encode(x="hour", y="requests")
points = alt.Chart(anomalies).mark_circle(size=90, color="red").encode(x="hour", y="requests", tooltip=["hour", "requests", "reason"])
st.altair_chart(line + points)
st.caption("Red dots are flagged hours. Hover over a dot to see why it was flagged.")

st.subheader("Why each hour was flagged")
show = st.radio("Show", ["Unusual hours", "Hours with no requests"], horizontal=True)
if show == "Unusual hours":
    table = forest.sort_values("anomaly_score", ascending=False)
    table = table[["hour", "requests", "total_tokens", "cost_usd", "anomaly_score", "also_flagged_by_rule", "reason"]]
else:
    table = empty.sort_values("hour")[["hour", "reason"]]
st.dataframe(table, hide_index=True)
st.caption("Anomaly score: higher means more unusual. 'Also flagged by rule' means a simple rule (3x the usual hour) agreed with the model.")