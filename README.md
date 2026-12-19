# AI Token Intelligence Assistant

This app helps people plan and control the cost of using AI chat models.
Before you send a prompt, it predicts how long the answer will be, how much it will cost,
and how you can pay less. It also shows how AI is used over time and finds unusual usage.

MSc in Artificial Intelligence, National College of Ireland (module H9PAI).

## Team

| Name | Student number | Dataset |
|---|---|---|
| Mahadev Kolekar | x26141302 | WildChat |
| Sahil Yadav | x26140501 | BurstGPT |
| Pornima Chakurkar | x24196975 | Chatbot Arena |

## What the app does

The app has a home page and five pages:

| Page | What it does |
|---|---|
| Token Prediction | Type a prompt and get the predicted answer length, a likely range, the cost and tips to save money. |
| Cost Comparison | See what the same request costs on 34 different AI models. |
| Check Your Data | Upload a CSV of prompts to get predictions for all of them and see how accurate the model is. |
| Usage Analytics | See tokens and cost over time, and compare ChatGPT with GPT-4. |
| Anomalies | See hours with unusual usage and the reason each one was flagged. |

## Datasets

| Dataset | Source | Records used |
|---|---|---|
| WildChat-1M | Hugging Face: allenai/WildChat-1M | 9,887 chats |
| Chatbot Arena | Hugging Face: lmarena-ai/arena-human-preference-140k | 8,000 battles (15,996 answers) |
| BurstGPT | GitHub: HPMLL/BurstGPT | 90,051 requests |

All data is stored in MongoDB Atlas. Each dataset has a raw collection and a cleaned (processed) collection.

## Main results

| Result | Value |
|---|---|
| Average error of our model (MAE) | 422.5 tokens |
| Average error of a simple guess (the mean) | 553.1 tokens |
| Improvement over the simple guess | 23.6% |
| Real answers inside the predicted range | 82.2% |
| Models with a price | 36 of 56 (95.5% of records) |
| Unusual hours found | 12 of 236 |

## Project folders

| Folder | What is inside |
|---|---|
| dashboard/ | The Streamlit app. app.py is the menu, home.py is the home page, views/ has the five pages. |
| notebooks/wildchat_dataset/ | Loading and cleaning WildChat, training and testing the prediction model. |
| notebooks/arena_dataset/ | Cleaning Chatbot Arena and matching models to prices. |
| notebooks/burstgpt_dataset/ | Finding unusual usage hours in BurstGPT. |
| src/database/ | Loading and cleaning Arena (load_arena.py), and uploading, cleaning and reading BurstGPT, in MongoDB. |
| src/models/ | Training the model (train_model.py) and making predictions (predict.py). |
| src/cost_engine/ | Working out the cost of each request. |
| src/recommendations/ | Tips to reduce cost. |
| models/ | The trained model (forest_b.joblib). |
| data/raw/ | The raw data we used, exported from MongoDB: wildchat_raw.jsonl (9,930 chats), arena_raw.jsonl (8,000 battles) and raw_Member_3.csv (100,000 BurstGPT requests). |
| data/processed/ | The cleaned data, exported from MongoDB: wildchat_processed.csv (9,887 rows), arena_processed.csv (15,996 rows) and burstgpt_processed.csv (90,051 rows). It also has prompt_embeddings.npy, used for training. If that file is missing, train_model.py creates it again (about 12 minutes). |
| reports/ | Charts used in the report. |

## What you need

- Python 3.12
- A MongoDB Atlas database (the free tier is enough)
- A Hugging Face account and token (only to load WildChat again in the notebooks)

## How to set up

1. Open a terminal in the project folder.

2. Create and activate an environment:

```
conda create -n ai-token-intelligence python=3.12
conda activate ai-token-intelligence
```

3. Install the libraries:

```
pip install -r requirements.txt
```

4. Create a new file called `.env` in the project folder and add these lines with your own values:

```
MONGO_URI=mongodb+srv://<username>:<password>@<your-cluster>.mongodb.net/
MONGO_DB=ai_token_intelligence
HF_TOKEN=<your Hugging Face token>
```

Never share or upload your `.env` file. It contains your password.

## How to run the app

```
streamlit run dashboard/app.py
```

Then open http://localhost:8501 in your browser.
The Token Prediction page takes about 20 to 30 seconds to load the first time.
To stop the app, press Ctrl + C in the terminal.

## How to run the steps again

Run the notebooks in this order to load, clean and analyse the data:

1. notebooks/wildchat_dataset/01_wildchat_load_and_process.ipynb
2. Arena: run `python src/database/load_arena.py` to load 8,000 battles from Hugging Face (lmarena-ai/arena-human-preference-140k) into raw_token_member_2, check and clean them, and save them to clean_token_member_2. Then run notebooks/arena_dataset/02_arena_process.ipynb. Add `--test` to try the script on 200 battles in separate test collections first.
3. BurstGPT: download the CSV from GitHub, save it as data/raw/raw_Member_3.csv, then run `python src/database/upload_raw_dataset.py` and `python src/database/process_and_stored.py`
4. notebooks/arena_dataset/03_pricing.ipynb
5. notebooks/wildchat_dataset/02_token_prediction.ipynb to 04_evaluation.ipynb
6. notebooks/burstgpt_dataset/02_anomaly_detection.ipynb

You can also run the scripts from the project folder:

| Command | What it does |
|---|---|
| `python -m src.models.train_model` | Trains the model again and saves it to models/forest_b.joblib |
| `python -m src.models.predict` | Shows three example predictions |
| `python -m src.cost_engine.add_costs` | Adds a cost to every record in MongoDB |
| `python -m src.cost_engine.cost` | Shows example costs and the cheapest models |
| `python -m src.recommendations.recommend` | Shows example money-saving tips |

If the models folder is empty, run `python -m src.models.train_model` before starting the app.

## Main tools

Python, MongoDB Atlas, PyMongo, pandas, tiktoken, scikit-learn, sentence-transformers (all-MiniLM-L6-v2), Streamlit and GitHub.
