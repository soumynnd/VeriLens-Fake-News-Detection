# Fake News Detection Web Application

A complete end-to-end Fake News Detection application featuring an NLP & machine learning training pipeline (`train.py`), a FastAPI prediction API (`app.py`) with free live Google News RSS cross-checking (`google_check.py`), and a responsive single-page web UI (`static/index.html`) served from a single port.

---

## Project Structure

```text
.
├── app.py                  # FastAPI backend (CORS, POST /predict, GET /health, static UI)
├── train.py                # Dataset loader, NLP pipeline comparison, joblib model export
├── nlp_utils.py            # Shared text preprocessing & WordEmbeddingVectorizer
├── google_check.py         # Free Google News RSS cross-checking & relevance scoring
├── requirements.txt        # Python dependencies
├── Dockerfile              # Free container deployment (Hugging Face Spaces / Docker)
├── render.yaml             # Render free-tier Blueprint
├── static/
│   └── index.html          # Responsive UI with analyzing animation & Google cross-check
├── data/                   # Optional CSV dataset directory (sample_news.csv auto-generated)
└── models/                 # Saved joblib model artifact (fake_news_model.joblib)
```

---

## 1. Setup & Installation

Create and activate a virtual environment (recommended), then install dependencies:

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## 2. Train & Evaluate the Model (`train.py`)

Run the training pipeline:

```bash
python train.py
```

### What `train.py` does:
1. **Dataset Loading**: Automatically looks for `data/news.csv`, `news.csv`, `fake_or_real_news.csv`, or Kaggle's `Fake.csv` + `True.csv` (in `data/` or root). If none are present, it generates a balanced fallback dataset (`data/sample_news.csv`) so the pipeline runs immediately. You can also pass a custom CSV:
   ```bash
   python train.py --data path/to/your_dataset.csv
   ```
2. **Text Preprocessing**: Lowercases text, strips URLs/HTML/punctuation, and removes English stopwords.
3. **Feature & Model Comparison (80/20 stratified split)**:
   - `TF-IDF (Unigrams + Bigrams)` + `Logistic Regression`
   - `TF-IDF (Unigrams + Bigrams)` + `Random Forest`
   - `Word Embeddings (Avg Word Vectors)` + `Logistic Regression` *(uses Gensim Word2Vec when installed, or Co-occurrence PPMI + SVD dense word vectors)*
   - `Word Embeddings (Avg Word Vectors)` + `Random Forest`
4. **Model Persistence**: Prints Accuracy, Precision, Recall, and F1-score for all four combinations and saves the best-performing pipeline to `models/fake_news_model.joblib`.

---

## 3. Run Locally

Start the FastAPI server (serves both the REST API and the frontend UI on port `8000`):

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open your browser at:
- **Web UI**: `http://127.0.0.1:8000`
- **Interactive API Docs (Swagger)**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/health`

### Example `POST /predict` Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"title": "Federal Reserve Leaves Interest Rates Unchanged Amid Inflation Outlook", "text": "Monetary policymakers voted on Wednesday to hold the benchmark overnight lending rate steady."}'
```

Response includes the NLP prediction (`prediction`, `confidence`, `model_used`) plus a `google_check` summary with matching Google News headlines and links (pass `"cross_check": false` to skip the live RSS lookup).

---

## 4. Deploy Live for Free

Because Google News cross-checking uses Google's public RSS endpoint (`news.google.com/rss/search`) via Python's standard library, **no paid API keys or billing accounts are required**, and the app runs as a single web service.

### Option A: Render (Free Tier)
1. Push this project to a GitHub repository.
2. On [Render](https://render.com), create a **New Blueprint** (uses `render.yaml` automatically) or a **New Web Service** (`plan: Free`):
   - **Build Command**: `pip install -r requirements.txt && python train.py`
   - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`

### Option B: Hugging Face Spaces (Free Docker Space, Always-On CPU)
1. Create a new Space on [Hugging Face Spaces](https://huggingface.co/spaces) and select **Docker** as the SDK.
2. Push this repository (including the included `Dockerfile`, which exposes port `7860` and pre-trains the model at build time).

### Option C: Local Docker
```bash
docker build -t fake-news-detector .
docker run -p 7860:7860 fake-news-detector
```
Then visit `http://127.0.0.1:7860`.
