# Home page: explains what the app does, what tokens are and where to start
import streamlit as st

st.title(":material/token: AI Token Intelligence Assistant")
st.markdown("##### Know how long an AI answer will be, what it will cost and how to pay less, **before** you send the prompt.")

st.write("")
first, second, third, fourth = st.columns(4)
first.metric("Conversations", "26K", help="25,883 real prompts and answers from WildChat and Chatbot Arena.", border=True)
second.metric("Requests", "90K", help="90,051 real ChatGPT and GPT-4 requests from the BurstGPT log.", border=True)
third.metric("Models priced", "34", help="AI models with a price. Prices from the LiteLLM price list, in US dollars.", border=True)
fourth.metric("Accuracy gain", "24%", help="Our model's average error is 24% smaller than always guessing the average answer length (measured on unseen test data).", border=True)

st.write("")
with st.container(border=True):
    st.subheader(":material/lightbulb: New here? Start with this")
    left, right = st.columns(2)
    left.markdown("""
**What is a token?**
AI models read and write text in small pieces called **tokens**. One token is about 3/4 of an English word, so 100 tokens is roughly 75 words.

**Why does it matter?**
AI companies charge **per token**, for both your prompt and the answer. Long answers and expensive models can make costs grow very fast.
""")
    right.markdown("""
**What does this app do?**
1. Counts the tokens in your prompt
2. **Predicts** how long the answer will be, using a machine learning model
3. Works out the **cost** on the model you choose
4. Suggests ways to **pay less**, such as a cheaper model with similar quality
""")

st.write("")
st.subheader("Where do you want to go?")
row_one = st.columns(3)
row_two = st.columns(3)

pages = [
    (row_one[0], "views/1_Token_Prediction.py", ":material/psychology:", "Token Prediction", "Type a prompt and see the predicted answer length, the cost and money-saving tips.", "Best place to start"),
    (row_one[1], "views/3_Cost_Comparison.py", ":material/payments:", "Cost Comparison", "Compare what the same request costs on 34 AI models, from cheapest to most expensive.", "Pick a model"),
    (row_one[2], "views/5_Check_Your_Data.py", ":material/upload_file:", "Check Your Data", "Upload a CSV of prompts to predict all of them at once and test how accurate we are.", "Proof that it works"),
    (row_two[0], "views/2_Usage_Analytics.py", ":material/monitoring:", "Usage Analytics", "See how real AI usage and cost change over time and which model costs the most.", "Big picture"),
    (row_two[1], "views/4_Anomalies.py", ":material/warning:", "Anomalies", "Find hours with unusual usage, like sudden spikes or outages, and see why.", "Spot problems")
]

for column, path, icon, title, text, tag in pages:
    with column.container(border=True):
        st.markdown(f"#### {icon} {title}")
        st.caption(tag)
        st.write(text)
        st.page_link(path, label=f"Open {title}", icon=":material/arrow_forward:")

with row_two[2].container(border=True):
    st.markdown("#### :material/database: Where the data comes from")
    st.markdown("""
- **WildChat**: real ChatGPT conversations
- **Chatbot Arena**: answers from many models, with votes on which was better
- **BurstGPT**: a 10-day log of real API usage
- **LiteLLM**: model prices in US dollars
""")

st.divider()
st.caption("MSc in Artificial Intelligence project, National College of Ireland. Predictions are estimates: real answers can be shorter or longer.")
