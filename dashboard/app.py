import streamlit as st

st.set_page_config(page_title="AI Token Intelligence Assistant", layout="wide")

st.title("AI Token Intelligence Assistant")
st.write("Know how many tokens an AI answer will use, what it will cost and how to pay less, before you send the prompt.")

st.subheader("What you can do")
st.markdown("""
- **Token Prediction**: type a prompt and see the likely answer length, cost and money-saving tips
- **Usage Analytics**: see token usage and cost over time and by model
- **Cost Comparison**: compare the cost of the same request across AI models
- **Anomalies**: see hours with unusual usage and why they were flagged
- **Check Your Data**: upload a CSV of your own usage to get costs and test our predictions
""")

st.caption("Data: WildChat, Chatbot Arena and BurstGPT. Prices: LiteLLM snapshot, in US dollars.")