# Token prediction page: predict the answer length, its cost and money-saving tips for a prompt
import streamlit as st

st.title(":material/psychology: Token Prediction")
st.caption("Find out how long the AI's answer will probably be and what it will cost, before you send your prompt.")

with st.spinner("Loading the prediction model. The first time takes about 30 seconds..."):
    from src.cost_engine.cost import calculate_cost, prices
    from src.models.predict import predict_tokens, top_languages, top_models
    from src.recommendations.recommend import recommend

with st.expander(":material/help: How to use this page"):
    st.markdown("""
1. Type your prompt in the box, or click one of the example prompts
2. Choose the AI model you plan to use and the language of your prompt
3. Click **Predict** and wait a few seconds

**How it works:** a Random Forest model learned from 25,883 real conversations how long answers usually are. It looks at your prompt's length, its meaning, the model and the language.
""")

examples = {
    "Short question": "What is the capital of Ireland?",
    "Explain a topic": "Explain machine learning and its practical applications.",
    "Write code": "Write a Python function that reads a CSV file and returns the average of each column.",
    "Write an essay": "Write a 1000 word essay about the impact of artificial intelligence on jobs in Europe."
}

if "prompt" not in st.session_state:
    st.session_state["prompt"] = ""


def use_example(text):
    st.session_state["prompt"] = text


model_names = sorted((set(top_models) | set(prices.keys())) - {"ChatGPT", "GPT-4"})
languages = sorted(set(top_languages) | {"Other"})

with st.container(border=True):
    st.markdown("**Try an example:**")
    buttons = st.columns(len(examples))
    for column, (label, text) in zip(buttons, examples.items()):
        column.button(label, on_click=use_example, args=(text,), width="stretch")

    prompt = st.text_area("Your prompt", key="prompt", height=130, placeholder="Type the prompt you want to send to the AI...")
    left, right = st.columns(2)
    model_name = left.selectbox("AI model", model_names, index=model_names.index("gpt-4-0314"), help="The model changes both the answer length and the price.")
    language = right.selectbox("Language of the prompt", languages, index=languages.index("English"))
    clicked = st.button("Predict", type="primary", icon=":material/auto_awesome:", width="stretch")

if clicked and not prompt.strip():
    st.warning("Please type a prompt first, or click one of the examples.")

if clicked and prompt.strip():
    with st.spinner("Reading your prompt and predicting..."):
        result = predict_tokens(prompt, model_name, language)
    cost = calculate_cost(model_name, result["input_tokens"], result["predicted_output_tokens"])

    st.subheader("Prediction")
    first, second, third = st.columns(3)
    first.metric("Prompt tokens", result["input_tokens"], help="How many tokens your prompt uses. Counted exactly with tiktoken.", border=True)
    second.metric("Predicted answer tokens", result["predicted_output_tokens"], help="Our model's best guess for the length of the answer.", border=True)
    third.metric("Estimated cost per request", f"${cost:.5f}" if cost is not None else "No price", help="Prompt tokens x prompt price + answer tokens x answer price, in US dollars.", border=True)

    with st.container(border=True):
        st.markdown(f"**Likely answer length:** between **{result['low']}** and **{result['high']}** tokens (about {round(result['low'] * 0.75)} to {round(result['high'] * 0.75)} words)")
        st.caption(result["range_note"] + " Answers vary a lot, so treat the prediction as an estimate.")
        if cost is not None:
            daily = st.columns(3)
            daily[0].metric("100 requests a day", f"${cost * 100:,.2f}")
            daily[1].metric("10,000 requests a day", f"${cost * 10000:,.2f}")
            daily[2].metric("10,000 a day for a month", f"${cost * 10000 * 30:,.2f}")
        else:
            st.info("We have no price for this model, so the cost cannot be worked out. The answer length prediction still works.")

    if not result["known_model"]:
        st.warning("This model was not in our training data, so the prediction is less reliable.")

    st.subheader(":material/savings: How to pay less")
    for tip in recommend(model_name, result["input_tokens"], result["predicted_output_tokens"]):
        st.info(tip.replace("$", "\\$"), icon=":material/tips_and_updates:")
    st.caption("Win rate: how often people preferred that model's answer in Chatbot Arena battles. A higher win rate usually means better answers.")
