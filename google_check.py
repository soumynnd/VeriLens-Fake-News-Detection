"""Free, zero-API-key Google News RSS cross-checking helper."""

from __future__ import annotations

import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List

from nlp_utils import preprocess_text

_CLICKBAIT_NOISE = frozenset(
    {
        "breaking", "shocking", "urgent", "exposed", "bombshell", "exclusive",
        "leaked", "miracle", "alert", "warning", "secret", "cover", "outrageous",
        "speechless", "furious", "unbelievable", "viral", "share", "censored",
    }
)

_SENTENCE_SPLIT_RE = re.compile(r"[.!?\n]+")


def _extract_query_tokens(title: str, text: str, max_tokens: int = 5) -> List[str]:
    """Extract concise, high-signal search keywords from headline and body."""
    title_tokens = [t for t in preprocess_text(title).split() if t not in _CLICKBAIT_NOISE]
    if len(title_tokens) < 3:
        title_tokens = preprocess_text(title).split()

    seen: set[str] = set()
    ordered: List[str] = []
    for tok in title_tokens:
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)

    if len(ordered) < 4 and text:
        first_chunk = " ".join(_SENTENCE_SPLIT_RE.split(text.strip())[:2])
        body_tokens = [t for t in preprocess_text(first_chunk).split() if t not in _CLICKBAIT_NOISE]
        for tok in body_tokens:
            if tok not in seen:
                seen.add(tok)
                ordered.append(tok)
            if len(ordered) >= max_tokens:
                break

    return ordered[:max_tokens]


def cross_check_google_news(
    title: str,
    text: str,
    max_results: int = 5,
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Query Google News RSS for corroborating articles and score headline relevance."""
    query_tokens = _extract_query_tokens(title, text)
    query = " ".join(query_tokens).strip()
    if not query:
        return {
            "status": "unverified",
            "query": "",
            "summary": "Not enough distinct keywords to run a Google News search.",
            "match_count": 0,
            "top_similarity": 0.0,
            "sources": [],
            "google_search_url": "https://news.google.com/",
        }

    encoded_q = urllib.parse.quote_plus(query)
    rss_url = f"https://news.google.com/rss/search?q={encoded_q}&hl=en-US&gl=US&ceid=US:en"
    google_search_url = f"https://news.google.com/search?q={encoded_q}&hl=en-US&gl=US&ceid=US:en"

    try:
        req = urllib.request.Request(
            rss_url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; FakeNewsDetector/1.0)",
                "Accept": "application/rss+xml, application/xml, text/xml",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
    except (urllib.error.URLError, TimeoutError, ET.ParseError, OSError):
        return {
            "status": "unavailable",
            "query": query,
            "summary": "Google News cross-check could not be reached right now; showing NLP analysis only.",
            "match_count": 0,
            "top_similarity": 0.0,
            "sources": [],
            "google_search_url": google_search_url,
        }

    query_set = set(query_tokens)
    input_tokens = set(preprocess_text(f"{title} {text[:600]}").split())

    scored_items: List[Dict[str, Any]] = []
    for item in root.findall("./channel/item")[:25]:
        raw_title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source_name = source_el.text.strip() if source_el is not None and source_el.text else ""

        # Google News RSS titles append " - Publisher Name"; strip it for cleaner comparison
        clean_headline = raw_title
        if source_name and raw_title.endswith(f" - {source_name}"):
            clean_headline = raw_title[: -len(f" - {source_name}")].strip()
        elif " - " in raw_title and not source_name:
            parts = raw_title.rsplit(" - ", 1)
            clean_headline, source_name = parts[0].strip(), parts[1].strip()

        item_tokens = set(preprocess_text(clean_headline).split())
        if not item_tokens:
            continue

        shared_query = len(item_tokens & query_set)
        if shared_query < 2 and len(query_set) >= 3:
            continue

        query_overlap = shared_query / max(1, len(query_set))
        input_overlap = len(item_tokens & input_tokens) / max(1, min(len(input_tokens), 12))
        relevance = round(min(1.0, 0.65 * query_overlap + 0.35 * input_overlap), 4)

        if relevance >= 0.22:
            scored_items.append(
                {
                    "title": clean_headline,
                    "source": source_name or "Google News",
                    "published_at": pub_date,
                    "url": link,
                    "relevance": relevance,
                }
            )

    scored_items.sort(key=lambda x: x["relevance"], reverse=True)
    top_matches = scored_items[:max_results]

    if not top_matches:
        return {
            "status": "unverified",
            "query": query,
            "summary": "No closely matching coverage found on Google News for these keywords.",
            "match_count": 0,
            "top_similarity": 0.0,
            "sources": [],
            "google_search_url": google_search_url,
        }

    distinct_sources = len({m["source"].lower() for m in top_matches if m["source"]})
    top_sim = top_matches[0]["relevance"]

    if len(top_matches) >= 2 and top_sim >= 0.35 and distinct_sources >= 2:
        status = "corroborated"
        summary = f"Found {len(top_matches)} matching articles across {distinct_sources} outlets on Google News."
    else:
        status = "related_coverage"
        summary = f"Found {len(top_matches)} partially matching article(s) on Google News; verify key claims directly."

    return {
        "status": status,
        "query": query,
        "summary": summary,
        "match_count": len(top_matches),
        "top_similarity": top_sim,
        "sources": top_matches,
        "google_search_url": google_search_url,
    }
