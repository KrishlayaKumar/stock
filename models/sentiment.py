"""
models/sentiment.py
FinBERT sentiment analysis engine.

- Loads FinBERT model locally (downloads once, reuses forever)
- Reads news articles from DB that have no sentiment yet
- Labels each article: POSITIVE / NEGATIVE / NEUTRAL
- Saves scores back to DB
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
from sqlalchemy.orm import Session
from database.db import NewsArticle, SessionLocal
import time

MODEL_NAME = "ProsusAI/finbert"

# Global model cache — load once, reuse for entire session
_tokenizer = None
_model = None


def load_finbert():
    """
    Load FinBERT model and tokenizer.
    First time: downloads ~400MB from HuggingFace (once only).
    After that: loads from local cache instantly.
    """
    global _tokenizer, _model

    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

    print("🤖 Loading FinBERT model (first time may take a minute)...")
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    _model     = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    _model.eval()  # inference mode — no training
    print("✅ FinBERT loaded successfully.")
    return _tokenizer, _model


def analyze_text(text: str) -> dict:
    """
    Run FinBERT on a single piece of text.
    Returns: { label: "POSITIVE"/"NEGATIVE"/"NEUTRAL", score: 0.0-1.0 }
    """
    tokenizer, model = load_finbert()

    # Truncate to 512 tokens (FinBERT's max input length)
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    # Convert logits to probabilities
    probs = F.softmax(outputs.logits, dim=-1)
    probs = probs.squeeze().tolist()

    # FinBERT label order: positive, negative, neutral
    labels = ["POSITIVE", "NEGATIVE", "NEUTRAL"]
    scores = {labels[i]: round(probs[i], 4) for i in range(3)}

    # Pick the label with highest probability
    top_label = max(scores, key=scores.get)
    top_score = scores[top_label]

    return {
        "label": top_label,
        "score": top_score,
        "all_scores": scores
    }


def run_sentiment_on_pending(ticker: str, db: Session) -> list:
    """
    Find all news articles for a ticker that don't have sentiment yet.
    Run FinBERT on each one and save results to DB.
    """
    ticker = ticker.upper()

    # Get articles without sentiment
    pending = (
        db.query(NewsArticle)
        .filter(NewsArticle.ticker == ticker)
        .filter(NewsArticle.sentiment_label == None)
        .order_by(NewsArticle.fetched_at.desc())
        .all()
    )

    if not pending:
        print(f"✅ All articles for {ticker} already have sentiment scores.")
        return []

    print(f"\n🔍 Running FinBERT on {len(pending)} articles for {ticker}...")
    results = []

    for i, article in enumerate(pending):
        # Combine title + description for richer analysis
        text = article.title or ""
        if article.description and article.description != article.published_at:
            text = text + ". " + article.description

        if not text.strip():
            continue

        result = analyze_text(text)

        # Save back to DB
        article.sentiment_label = result["label"]
        article.sentiment_score = result["score"]
        results.append(result)

        # Progress indicator
        label_emoji = {"POSITIVE": "🟢", "NEGATIVE": "🔴", "NEUTRAL": "⚪"}.get(result["label"], "⚪")
        print(f"  [{i+1}/{len(pending)}] {label_emoji} {result['label']} ({result['score']:.2f}) — {article.title[:60]}...")

    db.commit()
    print(f"\n✅ Sentiment analysis complete. {len(results)} articles processed.")
    return results


def calculate_overall_sentiment(ticker: str, days: int, db: Session) -> dict:
    """
    Calculate the overall weighted sentiment score for a stock
    based on recent articles.

    Weighting logic:
    - More recent articles get higher weight
    - POSITIVE → contributes positively to score
    - NEGATIVE → contributes negatively
    - NEUTRAL  → small neutral contribution

    Returns a dict with:
      - overall_score: 0.0 (very negative) to 1.0 (very positive)
      - label: POSITIVE / NEGATIVE / NEUTRAL
      - article_count: how many articles were used
      - breakdown: counts of each label
    """
    from datetime import datetime, timedelta
    from database.db import NewsArticle

    cutoff = datetime.utcnow() - timedelta(days=days)

    articles = (
        db.query(NewsArticle)
        .filter(NewsArticle.ticker == ticker.upper())
        .filter(NewsArticle.sentiment_label != None)
        .filter(NewsArticle.fetched_at >= cutoff)
        .order_by(NewsArticle.fetched_at.desc())
        .all()
    )

    if not articles:
        return {
            "overall_score": 0.5,
            "label": "NEUTRAL",
            "article_count": 0,
            "breakdown": {"POSITIVE": 0, "NEGATIVE": 0, "NEUTRAL": 0}
        }

    total_articles = len(articles)
    breakdown = {"POSITIVE": 0, "NEGATIVE": 0, "NEUTRAL": 0}
    weighted_sum = 0.0
    weight_total = 0.0

    for i, article in enumerate(articles):
        # Recency weight: newest article gets weight 1.0, oldest gets lower weight
        recency_weight = 1.0 - (i / total_articles) * 0.5  # ranges from 1.0 to 0.5

        label = article.sentiment_label
        score = article.sentiment_score or 0.5

        breakdown[label] = breakdown.get(label, 0) + 1

        # Convert label to numeric contribution
        if label == "POSITIVE":
            numeric = 0.5 + (score * 0.5)   # maps to 0.5 → 1.0
        elif label == "NEGATIVE":
            numeric = 0.5 - (score * 0.5)   # maps to 0.0 → 0.5
        else:
            numeric = 0.5                   # neutral stays at 0.5

        weighted_sum  += numeric * recency_weight
        weight_total  += recency_weight

    overall_score = round(weighted_sum / weight_total, 4) if weight_total > 0 else 0.5

    # Determine label
    if overall_score >= 0.58:
        label = "POSITIVE"
    elif overall_score <= 0.42:
        label = "NEGATIVE"
    else:
        label = "NEUTRAL"

    return {
        "overall_score": overall_score,
        "label": label,
        "article_count": total_articles,
        "breakdown": breakdown
    }


if __name__ == "__main__":
    # Quick test with a sample sentence
    test_sentences = [
        "Apple reports record earnings, beating all analyst expectations.",
        "Apple faces antitrust lawsuit and could be forced to break up.",
        "Apple announces new product event scheduled for next month.",
    ]

    print("🧪 Testing FinBERT sentiment analysis...\n")
    for sentence in test_sentences:
        result = analyze_text(sentence)
        emoji = {"POSITIVE": "🟢", "NEGATIVE": "🔴", "NEUTRAL": "⚪"}[result["label"]]
        print(f"{emoji} {result['label']} ({result['score']:.2f})")
        print(f"   {sentence}\n")
