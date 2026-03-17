"""
models/predictor.py
Phase 4 — Final Prediction Engine.

Combines:
  - Sentiment score from FinBERT (Phase 2)
  - Historical pattern baseline from FAISS (Phase 3)
  - Recent price momentum (from price data)

Into one final prediction:
  - Direction: UP / DOWN / NEUTRAL
  - Estimated % move range (low to high)
  - Confidence score (0–100)
  - Plain English explanation
"""

from sqlalchemy.orm import Session
from database.db import DailyPrice, SessionLocal
from models.sentiment import calculate_overall_sentiment
from models.pattern_matcher import find_similar_patterns


# ── WEIGHTS ──────────────────────────────────────────────
# How much each signal contributes to the final score.
# Historical patterns are weighted higher — markets repeat more than sentiment predicts.
WEIGHT_SENTIMENT  = 0.35
WEIGHT_HISTORICAL = 0.45
WEIGHT_MOMENTUM   = 0.20


def calculate_momentum_score(ticker: str, db: Session) -> dict:
    """
    Calculate short-term price momentum signal.

    Logic:
    - If stock is trending up over last 5 days  → positive momentum
    - If stock is trending down over last 5 days → negative momentum
    - Compares recent 5-day avg return vs 14-day avg return

    Returns a score from 0.0 (strong downtrend) to 1.0 (strong uptrend).
    """
    prices = (
        db.query(DailyPrice)
        .filter(DailyPrice.ticker == ticker.upper())
        .order_by(DailyPrice.date.desc())
        .limit(14)
        .all()
    )
    prices = prices[::-1]

    if len(prices) < 5:
        return {"score": 0.5, "label": "NEUTRAL", "recent_return": 0.0}

    recent_returns   = [p.daily_return for p in prices[-5:]]
    long_returns     = [p.daily_return for p in prices]

    avg_recent = sum(recent_returns) / len(recent_returns)
    avg_long   = sum(long_returns) / len(long_returns)

    # Momentum: is recent trend stronger than historical average?
    momentum_diff = avg_recent - avg_long

    # Map to 0.0 - 1.0 scale
    # momentum_diff of +1.0% → score ~0.75, -1.0% → score ~0.25
    score = 0.5 + (momentum_diff / 4.0)
    score = max(0.0, min(1.0, score))  # clamp to [0, 1]

    if score > 0.58:
        label = "POSITIVE"
    elif score < 0.42:
        label = "NEGATIVE"
    else:
        label = "NEUTRAL"

    # Cumulative return over last 5 days
    start = prices[-5].close
    end   = prices[-1].close
    recent_return = round((end - start) / start * 100, 2) if start != 0 else 0.0

    return {
        "score":         round(score, 4),
        "label":         label,
        "recent_return": recent_return,
        "avg_daily":     round(avg_recent, 4)
    }


def historical_to_score(pattern_result: dict) -> float:
    """
    Convert historical pattern result into a 0.0–1.0 score.

    Uses avg_return and confidence to determine score:
    - avg_return of +2% with 80% confidence → high score (~0.75)
    - avg_return of -2% with 80% confidence → low score (~0.25)
    - neutral/flat → ~0.50
    """
    if "error" in pattern_result:
        return 0.5  # no data → neutral

    avg_return = pattern_result["avg_return"]
    confidence = pattern_result["confidence"] / 100.0  # normalize to 0-1

    # Map avg_return to contribution: ±5% return maps to ±0.25 score shift
    return_contribution = avg_return / 20.0   # +5% → +0.25, -5% → -0.25

    # Weight by confidence: low confidence → closer to neutral
    score = 0.5 + (return_contribution * confidence)
    score = max(0.0, min(1.0, score))
    return round(score, 4)


def estimate_move_range(avg_historical: float, sentiment_score: float, momentum_score: float) -> tuple:
    """
    Estimate the likely % move range (low, high).

    Base range comes from historical avg.
    Sentiment and momentum widen or narrow the range.
    """
    base = abs(avg_historical) if avg_historical != 0 else 0.5

    # Widen range if sentiment and history agree strongly
    agreement_bonus = 0.0
    if sentiment_score > 0.6 and avg_historical > 0:
        agreement_bonus = 0.3
    elif sentiment_score < 0.4 and avg_historical < 0:
        agreement_bonus = 0.3

    low  = round(base * 0.6, 2)
    high = round(base * 1.4 + agreement_bonus, 2)

    # Minimum range of 0.1% to 0.3%
    low  = max(low, 0.1)
    high = max(high, 0.3)

    return low, high


def generate_explanation(
    ticker: str,
    company_name: str,
    direction: str,
    confidence: int,
    sentiment: dict,
    pattern: dict,
    momentum: dict,
    move_low: float,
    move_high: float
) -> str:
    """
    Generate a plain English explanation of the prediction.
    No AI API needed — built from structured data.
    """
    lines = []

    dir_phrase = {
        "UP":      f"move upward between +{move_low}% and +{move_high}%",
        "DOWN":    f"move downward between -{move_low}% and -{move_high}%",
        "NEUTRAL": f"remain relatively flat (within ±{move_high}%)"
    }.get(direction, "remain flat")

    lines.append(f"{company_name} ({ticker}) is predicted to {dir_phrase} over the next 7 days.")
    lines.append(f"Confidence: {confidence}%.")
    lines.append("")

    # Sentiment explanation
    s_label = sentiment.get("label", "NEUTRAL")
    s_score = sentiment.get("overall_score", 0.5)
    s_count = sentiment.get("article_count", 0)
    if s_count > 0:
        lines.append(f"News Sentiment: {s_label} ({s_score:.2f}/1.00) based on {s_count} recent articles.")
    else:
        lines.append("News Sentiment: No recent news articles found.")

    # Momentum explanation
    m_return = momentum.get("recent_return", 0)
    m_label  = momentum.get("label", "NEUTRAL")
    lines.append(f"Price Momentum: {m_label} — stock has moved {m_return:+.2f}% over the last 5 days.")

    # Historical explanation
    if "error" not in pattern:
        avg   = pattern.get("avg_return", 0)
        conf  = pattern.get("confidence", 0)
        count = len(pattern.get("matches", []))
        lines.append(f"Historical Patterns: In {count} similar past periods, the stock moved an average of {avg:+.2f}% over 7 days ({conf}% agreement).")

        # Show best matching date
        matches = pattern.get("matches", [])
        if matches:
            best = matches[0]
            lines.append(f"Closest historical match: period starting {best['start_date']} (similarity: {best['similarity']}%) → resulted in {best['outcome_pct']:+.2f}%.")

    return "\n  ".join(lines)


def run_prediction(ticker: str, db: Session) -> dict:
    """
    Main prediction function.
    Combines all signals into a final prediction.
    """
    ticker = ticker.upper()
    print(f"\n🎯 Running prediction engine for {ticker}...")

    # ── Get company name ──
    from database.db import CompanyProfile
    profile = db.query(CompanyProfile).filter(CompanyProfile.ticker == ticker).first()
    company_name = profile.company_name if profile else ticker

    # ── Signal 1: Sentiment ──
    sentiment = calculate_overall_sentiment(ticker, days=7, db=db)
    s_score   = sentiment["overall_score"]
    print(f"  ✅ Sentiment score    : {s_score:.3f}  ({sentiment['label']})")

    # ── Signal 2: Historical patterns ──
    pattern   = find_similar_patterns(ticker, db, window_size=14, top_k=5)
    h_score   = historical_to_score(pattern)
    print(f"  ✅ Historical score   : {h_score:.3f}  ({pattern.get('direction', 'N/A')})")

    # ── Signal 3: Momentum ──
    momentum  = calculate_momentum_score(ticker, db)
    m_score   = momentum["score"]
    print(f"  ✅ Momentum score     : {m_score:.3f}  ({momentum['label']})")

    # ── Final combined score ──
    final_score = (
        s_score * WEIGHT_SENTIMENT  +
        h_score * WEIGHT_HISTORICAL +
        m_score * WEIGHT_MOMENTUM
    )
    final_score = round(final_score, 4)
    print(f"  ✅ Final score        : {final_score:.3f}")

    # ── Determine direction ──
    if final_score >= 0.56:
        direction = "UP"
    elif final_score <= 0.44:
        direction = "DOWN"
    else:
        direction = "NEUTRAL"

    # ── Confidence: based on signal agreement ──
    signals_agree = sum([
        1 if s_score > 0.55 else (-1 if s_score < 0.45 else 0),
        1 if h_score > 0.55 else (-1 if h_score < 0.45 else 0),
        1 if m_score > 0.55 else (-1 if m_score < 0.45 else 0),
    ])
    base_confidence = int(abs(final_score - 0.5) * 200)    # distance from neutral → confidence
    agreement_bonus = abs(signals_agree) * 8                # bonus for signal agreement
    confidence      = min(95, max(30, base_confidence + agreement_bonus + 40))

    # ── Move range estimate ──
    avg_historical = pattern.get("avg_return", 0.5) if "error" not in pattern else 0.5
    move_low, move_high = estimate_move_range(avg_historical, s_score, m_score)

    # ── Plain English explanation ──
    explanation = generate_explanation(
        ticker, company_name, direction, confidence,
        sentiment, pattern, momentum, move_low, move_high
    )

    return {
        "ticker":       ticker,
        "company_name": company_name,
        "direction":    direction,
        "move_low":     move_low,
        "move_high":    move_high,
        "confidence":   confidence,
        "final_score":  final_score,
        "signals": {
            "sentiment":  {"score": s_score,  "label": sentiment["label"]},
            "historical": {"score": h_score,  "label": pattern.get("direction", "N/A")},
            "momentum":   {"score": m_score,  "label": momentum["label"]},
        },
        "pattern":      pattern,
        "sentiment":    sentiment,
        "momentum":     momentum,
        "explanation":  explanation,
    }


if __name__ == "__main__":
    db     = SessionLocal()
    result = run_prediction("AAPL", db)
    print(f"\n{'='*50}")
    print(f"  PREDICTION: {result['company_name']}")
    print(f"{'='*50}")
    print(f"  Direction  : {result['direction']}")
    print(f"  Move Range : {result['move_low']}% — {result['move_high']}%")
    print(f"  Confidence : {result['confidence']}%")
    print(f"  Final Score: {result['final_score']}")
    print(f"\n  {result['explanation']}")
    db.close()
