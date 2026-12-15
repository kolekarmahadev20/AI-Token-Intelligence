# Cost comparison page: the cost of the same request on every priced model, cheapest first
import streamlit as st

from src.cost_engine.cost import compare_models, prices
from src.recommendations.recommend import win_rates

st.title(":material/payments: Cost Comparison")
st.caption("See what the same request would cost on each AI model, so you can pick one that fits your budget.")

with st.expander(":material/help: How to use this page"):
    st.markdown("""
1. Enter how many tokens your prompt and the answer have. Not sure? Use **Token Prediction** first, or keep the example numbers
2. Enter how many requests you send per day
3. Read the chart and table: the cheapest models are at the top

**Tip:** the cheapest model is not always the best. Look at the **win rate** too: it shows how often people preferred that model's answers.
""")

with st.container(border=True):
    first, second, third = st.columns(3)
    input_tokens = first.number_input("Prompt tokens", min_value=0, value=100, step=50, help="Tokens in the text you send. 100 tokens is about 75 words.")
    output_tokens = second.number_input("Answer tokens", min_value=0, value=700, step=50, help="Tokens in the AI's answer. Answers are usually longer than prompts.")
    requests_per_day = third.number_input("Requests per day", min_value=1, value=10000, step=1000, help="How many times a day you send a request like this.")

table = compare_models(input_tokens, output_tokens)
table = table[~table["model"].isin(["ChatGPT", "GPT-4"])].reset_index(drop=True)
table["cost_per_day"] = table["cost_usd"] * requests_per_day
table["prompt_price"] = table["model"].map(lambda name: prices[name]["input_per_million"])
table["answer_price"] = table["model"].map(lambda name: prices[name]["output_per_million"])
table["win_rate"] = table["model"].map(win_rates)

cheapest = table.iloc[0]
dearest = table.iloc[-1]
left, middle, right = st.columns(3)
with left.container(border=True, height="stretch"):
    st.caption(":material/thumb_up: Cheapest model")
    st.markdown(f"**{cheapest['model']}**")
    st.markdown(f"#### ${cheapest['cost_per_day']:,.2f} per day")
with middle.container(border=True, height="stretch"):
    st.caption(":material/thumb_down: Most expensive model")
    st.markdown(f"**{dearest['model']}**")
    st.markdown(f"#### ${dearest['cost_per_day']:,.2f} per day")
if cheapest["cost_usd"] > 0:
    with right.container(border=True, height="stretch"):
        st.caption(":material/compare_arrows: Price difference")
        st.markdown("**Most expensive vs cheapest**")
        st.markdown(f"#### {dearest['cost_usd'] / cheapest['cost_usd']:,.0f}x more")
    st.info(f"Choosing **{cheapest['model']}** instead of **{dearest['model']}** would save about **\\${(dearest['cost_per_day'] - cheapest['cost_per_day']) * 30:,.2f} per month** at {requests_per_day:,} requests a day.")

chart_tab, table_tab = st.tabs([":material/bar_chart: Chart", ":material/table: Full table"])

with chart_tab:
    st.bar_chart(table.set_index("model")["cost_per_day"], horizontal=True, sort=False, x_label="Cost per day (USD)", y_label="", height=760)

with table_tab:
    st.dataframe(
        table[["model", "cost_usd", "cost_per_day", "prompt_price", "answer_price", "win_rate"]],
        hide_index=True,
        width="stretch",
        column_config={
            "model": "Model",
            "cost_usd": st.column_config.NumberColumn("Cost per request", format="$%.5f"),
            "cost_per_day": st.column_config.NumberColumn("Cost per day", format="$%.2f"),
            "prompt_price": st.column_config.NumberColumn("Price per 1M prompt tokens", format="$%.2f"),
            "answer_price": st.column_config.NumberColumn("Price per 1M answer tokens", format="$%.2f"),
            "win_rate": st.column_config.ProgressColumn("Arena win rate", format="%.1f%%", min_value=0, max_value=100, help="How often people preferred this model's answer in Chatbot Arena. Empty means fewer than 100 battles.")
        }
    )

st.caption("Prices: LiteLLM price list in US dollars. Win rate: from Chatbot Arena, only for models with 100+ battles.")
