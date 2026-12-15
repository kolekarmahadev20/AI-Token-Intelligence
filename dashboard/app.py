# Start of the app: sets up the page style and the sidebar menu, then shows the page the user picked
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import streamlit as st

st.set_page_config(page_title="AI Token Intelligence", page_icon=":material/token:", layout="wide")

home = st.Page("home.py", title="Home", icon=":material/home:", default=True)
prediction = st.Page("views/1_Token_Prediction.py", title="Token Prediction", icon=":material/psychology:")
comparison = st.Page("views/3_Cost_Comparison.py", title="Cost Comparison", icon=":material/payments:")
check = st.Page("views/5_Check_Your_Data.py", title="Check Your Data", icon=":material/upload_file:")
analytics = st.Page("views/2_Usage_Analytics.py", title="Usage Analytics", icon=":material/monitoring:")
anomalies = st.Page("views/4_Anomalies.py", title="Anomalies", icon=":material/warning:")

menu = st.navigation({
    "Start here": [home],
    "Plan a request": [prediction, comparison, check],
    "Understand usage": [analytics, anomalies]
})

with st.sidebar:
    st.caption(":material/lightbulb: **What is a token?** A small piece of text, about 3/4 of a word. AI companies charge for every token in your prompt and in the answer.")

menu.run()
