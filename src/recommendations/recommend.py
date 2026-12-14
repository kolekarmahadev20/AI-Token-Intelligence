# Give simple money-saving tips for a request using its tokens, its cost and cheaper models with their Arena win rates
from src.cost_engine.cost import calculate_cost, compare_models, db

win_rates = {}
for row in db["processed_token_member_2"].aggregate([{"$group": {"_id": "$model", "battles": {"$sum": 1}, "wins": {"$sum": {"$cond": ["$won", 1, 0]}}}}]):
    if row["battles"] >= 100:
        win_rates[row["_id"]] = round(row["wins"] / row["battles"] * 100, 1)


def recommend(model_name, input_tokens, output_tokens):
    tips = []
    cost = calculate_cost(model_name, input_tokens, output_tokens)

    if cost is None:
        tips.append("No price is available for " + model_name + ", so its cost cannot be estimated.")
        return tips

    if input_tokens > 1000:
        saving = cost - calculate_cost(model_name, int(input_tokens * 0.7), output_tokens)
        tips.append("Your prompt is long (" + str(input_tokens) + " tokens). Cutting it by 30% would save about $" + f"{saving:.5f}" + " per request.")

    if output_tokens > 800:
        tips.append("The answer is expected to be long (" + str(output_tokens) + " tokens). Ask for a shorter answer or set a maximum output length.")

    cheaper = compare_models(input_tokens, output_tokens)
    cheaper = cheaper[(cheaper["cost_usd"] < cost * 0.5) & (cheaper["model"].isin(win_rates.keys()))]
    for _, row in cheaper.head(3).iterrows():
        tips.append(row["model"] + " would cost $" + f"{row['cost_usd']:.5f}" + " instead of $" + f"{cost:.5f}" + " (Arena win rate " + str(win_rates[row["model"]]) + "%). Check that its quality is good enough for your task.")

    if not tips:
        tips.append("This request already looks cost-efficient.")
    return tips


if __name__ == "__main__":
    for tip in recommend("gpt-4-0314", 1500, 900):
        print("-", tip)
    print()
    for tip in recommend("gemini-2.5-flash", 50, 200):
        print("-", tip)