"""FastAPI backend serving the Fake News Detection model and static frontend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import re
from typing import Any, Dict, List, Literal, Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from google_check import cross_check_google_news
from nlp_utils import preprocess_text
from train import DEFAULT_MODEL_PATH, train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

model_bundle: Dict[str, Any] = {}


def load_or_train_model() -> Dict[str, Any]:
    """Load the saved joblib artifact, training the fallback model if missing."""
    if not DEFAULT_MODEL_PATH.exists():
        return train_and_evaluate(model_path=DEFAULT_MODEL_PATH)
    return joblib.load(DEFAULT_MODEL_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model_bundle
    model_bundle = load_or_train_model()
    yield
    model_bundle.clear()


app = FastAPI(
    title="Fake News Detection API",
    description="NLP-powered API classifying news articles as Real or Fake based on linguistic patterns.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    title: str = Field(default="", description="Headline of the news article.")
    text: str = Field(default="", description="Body content of the news article.")
    cross_check: bool = Field(default=True, description="Whether to cross-check claims via Google News RSS.")


class GoogleSourceItem(BaseModel):
    title: str
    source: str
    published_at: str
    url: str
    relevance: float


class GoogleCheckResult(BaseModel):
    status: Literal["corroborated", "related_coverage", "unverified", "unavailable"]
    query: str
    summary: str
    match_count: int
    top_similarity: float
    sources: List[GoogleSourceItem]
    google_search_url: str


class SignalItem(BaseModel):
    term: str
    impact: float
    direction: Literal["Fake", "Real"]


class LinguisticStats(BaseModel):
    word_count: int
    sentence_count: int
    uppercase_ratio: float
    exclamation_count: int
    avg_word_length: float


class PredictResponse(BaseModel):
    prediction: Literal["Fake", "Real"]
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model probability for the predicted class (0.0 to 1.0).")
    model_used: str
    probabilities: Dict[str, float]
    top_signals: List[SignalItem]
    linguistic_stats: LinguisticStats
    metrics: Optional[Dict[str, Any]] = None
    all_results: List[Dict[str, Any]] = Field(default_factory=list)
    google_check: Optional[GoogleCheckResult] = None


_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_WORD_SPLIT_RE = re.compile(r"\b[A-Za-z0-9']+\b")


def _compute_linguistic_stats(raw_text: str) -> LinguisticStats:
    """Compute surface stylistic features (uppercase ratio, exclamations, lengths) from raw text."""
    words = raw_text.split()
    word_count = len(words)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(raw_text) if s.strip()]
    sentence_count = max(1, len(sentences)) if raw_text.strip() else 0

    alpha_words = [re.sub(r"[^A-Za-z]", "", w) for w in words]
    alpha_words = [w for w in alpha_words if len(w) >= 2]
    upper_words = [w for w in alpha_words if w.isupper()]
    uppercase_ratio = round(len(upper_words) / max(1, len(alpha_words)), 4)

    token_words = _WORD_SPLIT_RE.findall(raw_text)
    avg_word_length = round(
        sum(len(w) for w in token_words) / max(1, len(token_words)),
        2,
    )

    return LinguisticStats(
        word_count=word_count,
        sentence_count=sentence_count,
        uppercase_ratio=uppercase_ratio,
        exclamation_count=raw_text.count("!"),
        avg_word_length=avg_word_length,
    )


def _extract_top_signals(
    pipeline: Any,
    cleaned_text: str,
    prediction_label: str,
    label_map: Dict[int, str],
    top_k: int = 8,
) -> List[SignalItem]:
    """Extract top influential n-grams/tokens from the submitted text."""
    named_steps = getattr(pipeline, "named_steps", {})
    vectorizer = named_steps.get("features")
    clf = named_steps.get("clf")

    if vectorizer is not None and hasattr(vectorizer, "get_feature_names_out"):
        vec_row = vectorizer.transform([cleaned_text])
        feature_names = vectorizer.get_feature_names_out()
        nonzero_cols = vec_row.nonzero()[1]

        if clf is not None and hasattr(clf, "coef_") and hasattr(clf, "classes_"):
            classes = list(clf.classes_)
            # Positive coef_ corresponds to classes[1] in binary LogisticRegression
            pos_label = label_map.get(int(classes[1]), "Fake" if int(classes[1]) == 1 else "Real")
            fake_sign = 1.0 if pos_label == "Fake" else -1.0
            coefs = clf.coef_[0]

            scored: List[tuple[float, str, str]] = []
            for col in nonzero_cols:
                raw_contrib = float(vec_row[0, col] * coefs[col]) * fake_sign
                direction = "Fake" if raw_contrib >= 0 else "Real"
                scored.append((abs(raw_contrib), str(feature_names[col]), direction))

            scored.sort(key=lambda x: x[0], reverse=True)
            return [
                SignalItem(term=term, impact=round(mag, 4), direction=direction)  # type: ignore[arg-type]
                for mag, term, direction in scored[:top_k]
                if mag > 0
            ]

        scored_tfidf = [
            (float(vec_row[0, col]), str(feature_names[col]))
            for col in nonzero_cols
        ]
        scored_tfidf.sort(key=lambda x: x[0], reverse=True)
        return [
            SignalItem(term=term, impact=round(score, 4), direction=prediction_label)  # type: ignore[arg-type]
            for score, term in scored_tfidf[:top_k]
        ]

    # Fallback for dense WordEmbeddingVectorizer pipelines: surface most frequent cleaned tokens
    tokens = cleaned_text.split()
    if not tokens:
        return []
    counts: Dict[str, int] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    total = float(len(tokens))
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [
        SignalItem(term=tok, impact=round(cnt / total, 4), direction=prediction_label)  # type: ignore[arg-type]
        for tok, cnt in ranked
    ]


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Health check endpoint for monitoring and cloud deployments."""
    return {
        "status": "ok",
        "model_loaded": bool(model_bundle),
        "model_used": model_bundle.get("model_used", "unknown"),
        "metrics": model_bundle.get("metrics"),
    }


@app.get("/model-info")
def get_model_info() -> Dict[str, Any]:
    """Return active model details, metrics, and 4-pipeline benchmark results."""
    if not model_bundle:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    return {
        "model_used": model_bundle.get("model_used", "unknown"),
        "dataset_source": model_bundle.get(
            "dataset_source", "Labeled News Dataset (80/20 Stratified Split)"
        ),
        "metrics": model_bundle.get("metrics"),
        "all_results": model_bundle.get("all_results", []),
    }


@app.post("/predict", response_model=PredictResponse)
def predict_news(payload: PredictRequest) -> PredictResponse:
    """Classify a news article from its title and body text."""
    if not model_bundle:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    combined = f"{payload.title or ''} {payload.text or ''}".strip()
    if not combined:
        raise HTTPException(
            status_code=400,
            detail="Please provide an article headline, article body, or both.",
        )

    cleaned = preprocess_text(combined)
    if not cleaned:
        raise HTTPException(
            status_code=400,
            detail="Input contains no analyzable words after removing URLs, punctuation, and stopwords.",
        )

    pipeline = model_bundle["pipeline"]
    label_map: Dict[int, str] = model_bundle.get("label_map", {0: "Real", 1: "Fake"})
    model_used: str = str(model_bundle.get("model_used", "NLP Classifier"))

    pred_class = int(pipeline.predict([cleaned])[0])
    probabilities: Dict[str, float] = {"Real": 0.0, "Fake": 0.0}
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([cleaned])[0]
        classes = [int(c) for c in pipeline.classes_]
        for idx, cls_id in enumerate(classes):
            lbl = label_map.get(cls_id, "Fake" if cls_id == 1 else "Real")
            probabilities[lbl] = round(float(probs[idx]), 4)
        class_idx = classes.index(pred_class)
        confidence = float(probs[class_idx])
    else:
        confidence = 1.0
        pred_lbl = label_map.get(pred_class, "Fake" if pred_class == 1 else "Real")
        probabilities[pred_lbl] = 1.0

    prediction_label = label_map.get(pred_class, "Fake" if pred_class == 1 else "Real")
    if prediction_label not in ("Fake", "Real"):
        prediction_label = "Fake" if pred_class == 1 else "Real"

    top_signals = _extract_top_signals(pipeline, cleaned, prediction_label, label_map, top_k=8)
    linguistic_stats = _compute_linguistic_stats(combined)

    google_result = None
    if payload.cross_check:
        google_result = GoogleCheckResult(
            **cross_check_google_news(payload.title or "", payload.text or "")
        )

    return PredictResponse(
        prediction=prediction_label,  # type: ignore[arg-type]
        confidence=round(confidence, 4),
        model_used=model_used,
        probabilities=probabilities,
        top_signals=top_signals,
        linguistic_stats=linguistic_stats,
        metrics=model_bundle.get("metrics"),
        all_results=model_bundle.get("all_results", []),
        google_check=google_result,
    )


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    """Serve the single-page frontend interface."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_file)
