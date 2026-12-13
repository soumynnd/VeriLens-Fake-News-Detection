"""Shared NLP preprocessing and feature-extraction components."""

from __future__ import annotations

import re
from typing import Iterable, List, Optional

import numpy as np
from scipy.sparse import coo_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer

try:
    from gensim.models import Word2Vec  # type: ignore

    GENSIM_AVAILABLE = True
except ImportError:
    Word2Vec = None
    GENSIM_AVAILABLE = False

# Built-in English stopword list so preprocessing works offline with zero downloads.
STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "aren", "arent", "as", "at", "be", "because", "been", "before",
        "being", "below", "between", "both", "but", "by", "can", "cant", "cannot",
        "could", "couldn", "couldnt", "did", "didn", "didnt", "do", "does", "doesn",
        "doesnt", "doing", "don", "dont", "down", "during", "each", "few", "for",
        "from", "further", "had", "hadn", "hadnt", "has", "hasn", "hasnt", "have",
        "haven", "havent", "having", "he", "her", "here", "hers", "herself", "him",
        "himself", "his", "how", "i", "if", "in", "into", "is", "isn", "isnt", "it",
        "its", "itself", "just", "ll", "m", "ma", "me", "mightn", "mightnt", "more",
        "most", "mustn", "mustnt", "my", "myself", "needn", "neednt", "no", "nor",
        "not", "now", "o", "of", "off", "on", "once", "only", "or", "other", "our",
        "ours", "ourselves", "out", "over", "own", "re", "s", "same", "shan", "shant",
        "she", "should", "shouldn", "shouldnt", "so", "some", "such", "t", "than",
        "that", "the", "their", "theirs", "them", "themselves", "then", "there",
        "these", "they", "this", "those", "through", "to", "too", "under", "until",
        "up", "ve", "very", "was", "wasn", "wasnt", "we", "were", "weren", "werent",
        "what", "when", "where", "which", "while", "who", "whom", "why", "will",
        "with", "won", "wont", "would", "wouldn", "wouldnt", "y", "you", "your",
        "yours", "yourself", "yourselves",
    }
)

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def preprocess_text(text: str) -> str:
    """Lowercase text, strip URLs/HTML/punctuation, and remove English stopwords."""
    if not isinstance(text, str):
        return ""
    cleaned = text.lower()
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _HTML_RE.sub(" ", cleaned)
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""
    tokens = [tok for tok in cleaned.split(" ") if len(tok) > 1 and tok not in STOPWORDS]
    return " ".join(tokens)


class WordEmbeddingVectorizer(BaseEstimator, TransformerMixin):
    """Document vectorizer using averaged dense word embeddings.

    Uses Gensim Word2Vec when installed, or falls back to a GloVe-style
    co-occurrence PPMI + TruncatedSVD word embedding model so training and
    inference remain dependency-light across Python versions.
    """

    def __init__(
        self,
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 1,
        max_vocab_size: int = 15000,
        epochs: int = 25,
        random_state: int = 42,
    ) -> None:
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.max_vocab_size = max_vocab_size
        self.epochs = epochs
        self.random_state = random_state

    def fit(self, raw_documents: Iterable[str], y: Optional[Iterable[int]] = None) -> "WordEmbeddingVectorizer":
        docs: List[List[str]] = [doc.split() for doc in raw_documents]
        self.word_vectors_: dict[str, np.ndarray] = {}

        if GENSIM_AVAILABLE and Word2Vec is not None:
            non_empty = [tokens for tokens in docs if tokens]
            if non_empty:
                model = Word2Vec(
                    sentences=non_empty,
                    vector_size=self.vector_size,
                    window=self.window,
                    min_count=self.min_count,
                    workers=1,
                    epochs=self.epochs,
                    seed=self.random_state,
                    sg=1,
                )
                self.word_vectors_ = {
                    word: model.wv[word].astype(np.float32)
                    for word in model.wv.index_to_key
                }
            self.backend_ = "Word2Vec (Gensim Skip-Gram)"
            self.effective_dim_ = self.vector_size
            return self

        # Pure scikit-learn/SciPy fallback: sliding-window co-occurrence -> PPMI -> SVD
        joined_docs = [" ".join(tokens) for tokens in docs if tokens]
        if not joined_docs:
            self.backend_ = "Dense Word Vectors (PPMI + SVD)"
            self.effective_dim_ = self.vector_size
            return self

        cv = CountVectorizer(
            min_df=self.min_count,
            max_features=self.max_vocab_size,
            token_pattern=r"(?u)\b\w+\b",
        )
        cv.fit(joined_docs)
        vocab = cv.vocabulary_
        vocab_size = len(vocab)

        if vocab_size < 2:
            self.backend_ = "Dense Word Vectors (PPMI + SVD)"
            self.effective_dim_ = self.vector_size
            return self

        rows_idx: List[int] = []
        cols_idx: List[int] = []
        weights: List[float] = []
        for tokens in docs:
            ids = [vocab[t] for t in tokens if t in vocab]
            n = len(ids)
            for idx, center_id in enumerate(ids):
                start = max(0, idx - self.window)
                end = min(n, idx + self.window + 1)
                for ctx_idx in range(start, end):
                    if ctx_idx != idx:
                        rows_idx.append(center_id)
                        cols_idx.append(ids[ctx_idx])
                        weights.append(1.0 / abs(ctx_idx - idx))

        cooc = coo_matrix(
            (weights, (rows_idx, cols_idx)),
            shape=(vocab_size, vocab_size),
            dtype=np.float64,
        ).tocsr()
        cooc.sum_duplicates()

        total = float(cooc.sum())
        if total > 0:
            row_sums = np.asarray(cooc.sum(axis=1)).ravel()
            col_sums = np.asarray(cooc.sum(axis=0)).ravel()
            cooc_coo = cooc.tocoo()
            expected = (row_sums[cooc_coo.row] * col_sums[cooc_coo.col]) / total
            pmi_data = np.log2(cooc_coo.data / np.maximum(expected, 1e-12))
            ppmi_data = np.maximum(pmi_data, 0.0)
            ppmi = coo_matrix(
                (ppmi_data, (cooc_coo.row, cooc_coo.col)),
                shape=(vocab_size, vocab_size),
                dtype=np.float64,
            ).tocsr()
        else:
            ppmi = cooc

        n_components = min(self.vector_size, vocab_size - 1)
        svd = TruncatedSVD(n_components=n_components, random_state=self.random_state)
        embeddings = svd.fit_transform(ppmi)

        # Pad to vector_size if vocabulary is smaller than vector_size
        if n_components < self.vector_size:
            pad = np.zeros((vocab_size, self.vector_size - n_components), dtype=np.float64)
            embeddings = np.hstack([embeddings, pad])

        # L2-normalize each word vector
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        embeddings = (embeddings / norms).astype(np.float32)

        for word, idx in vocab.items():
            self.word_vectors_[word] = embeddings[idx]

        self.backend_ = "Dense Word Vectors (Co-occurrence PPMI + SVD)"
        self.effective_dim_ = self.vector_size
        return self

    def transform(self, raw_documents: Iterable[str]) -> np.ndarray:
        doc_list = list(raw_documents)
        matrix = np.zeros((len(doc_list), self.vector_size), dtype=np.float32)
        for i, doc in enumerate(doc_list):
            tokens = doc.split() if isinstance(doc, str) else []
            vecs = [self.word_vectors_[t] for t in tokens if t in self.word_vectors_]
            if vecs:
                avg_vec = np.mean(vecs, axis=0)
                norm = np.linalg.norm(avg_vec)
                matrix[i] = avg_vec / norm if norm > 0 else avg_vec
        return matrix
