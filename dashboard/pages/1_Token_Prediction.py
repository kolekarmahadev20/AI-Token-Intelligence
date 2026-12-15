import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import streamlit as st

from src.cost_engine.cost import calculate_cost, prices
from src.models.predict import predict_tokens, top_languages, top_models
from src.recommendations.recommend import recommend

st.set_page_config(page_title="Token Prediction", layout="wide")
st.title("Token Prediction")
st.write("Type a prompt and choose a model to see how long the answer will probably be and what it will cost.")

model_names = sorted((set(top_models) | set(prices.keys())) - {"ChatGPT", "GPT-4"})
languages = sorted(set(top_languages) | {"Other"})

prompt = st.text_area("Your prompt", height=150)
left, right = st.columns(2)
model_name = left.selectbox("Model", model_names, index=model_names.index("gpt-4-0314"))
language = right.selectbox("Language", languages, index=languages.index("English"))

if st.button("Predict"):
    if not prompt.strip():
        st.warning("Please type a prompt first.")
    else:
        with st.spinner("Predicting..."):
            result = predict_tokens(prompt, model_name, language)
        cost = calculate_cost(model_name, result["input_tokens"], result["predicted_output_tokens"])

        first, second, third = st.columns(3)
        first.metric("Prompt tokens", result["input_tokens"])
        second.metric("Predicted answer tokens", result["predicted_output_tokens"])
        third.metric("Estimated cost (USD)", f"${cost:.5f}" if cost is not None else "Not available")

        st.write(f"Likely range: **{result['low']} to {result['high']} tokens**. {result['range_note']}")
        if not result["known_model"]:
            st.warning("This model was not in the training data, so the prediction is less reliable.")
        if cost is not None:
            st.write(f"For 10,000 requests like this a day, that is about **\\${cost * 10000:,.2f} per day**.")

        st.subheader("Tips to save money")
        for tip in recommend(model_name, result["input_tokens"], result["predicted_output_tokens"]):
            st.write("- " + tip.replace("$", "\\$"))