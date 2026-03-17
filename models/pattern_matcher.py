"""
models/pattern_matcher.py
Phase 3 — Historical Pattern Matching using FAISS.

How it works:
- Takes last 14 days of price data for a stock
- Converts it into a "fingerprint" (a vector of price movements + volatility)
- Searches through ALL historical windows in the database for similar fingerprints
- Returns top 5 most similar past periods and what happened after them
- This gives us the historical baseline prediction
"""

import numpy as np
import faiss
from sqlalchemy.orm import Session
from database.db import DailyPrice, SessionLocal


def build_price_vector(prices: list) -> np.ndarray:
    """
    Convert a list of DailyPrice records into a numeric fingerprint vector.

    Features captured:
    - Daily returns (% change each day)        → direction and momentum
    - Cumulative return over the window         → overall trend strength
    - Volatility (std dev of returns)           → how choppy the movement is
    - Volume trend (normalized)                 → is volume rising or falling

    Returns a 1D numpy float32 array.
    """
    if len(prices) < 2:
        return None

    returns    = [p.daily_return for p in prices]
    closes     = [p.close for p in prices]
    volumes    = [p.volume for p in prices]

    # Normalize returns to [-1, 1] range for fair comparison
    max_abs = max(abs(r) for r in returns) or 1.0
    norm_returns = [r / max_abs for r in returns]

    # Cumulative return: (last_close - first_close) / first_close * 100
    cum_return = (closes[-1] - closes[0]) / closes[0] * 100 if closes[0] != 0 else 0.0

    # Volatility: standard deviation of returns
    volatility = float(np.std(returns))

    # Volume trend: compare average of last 3 days vs first 3 days
    vol_early = np.mean(volumes[:3]) if len(volumes) >= 3 else volumes[0]
    vol_late  = np.mean(volumes[-3:]) if len(volumes) >= 3 else volumes[-1]
    vol_trend = (vol_late - vol_early) / (vol_early + 1)  # +1 to avoid division by zero

    # Build final vector: normalized returns + summary stats
    vector = norm_returns + [cum_return / 10.0, volatility, vol_trend]
    return np.array(vector, dtype=np.float32)


def get_all_historical_windows(ticker: str, window_size: int, db: Session):
    """
    Slice the full price history into overlapping windows.

    Example with window_size=14:
    - Days 1-14   → window 0
    - Days 2-15   → window 1
    - Days 3-16   → window 2
    ...and so on

    For each window, also record what happened in the NEXT 7 days
    (this is our "ground truth" for the prediction).

    Returns:
        windows     : list of price vectors (numpy arrays)
        outcomes    : list of % returns in the following 7 days
        start_dates : list of start dates for each window (for display)
    """
    all_prices = (
        db.query(DailyPrice)
        .filter(DailyPrice.ticker == ticker.upper())
        .order_by(DailyPrice.date.asc())
        .all()
    )

    if len(all_prices) < window_size + 7:
        return [], [], []

    windows     = []
    outcomes    = []
    start_dates = []

    # Slide window across entire history
    for i in range(len(all_prices) - window_size - 7):
        window_prices  = all_prices[i : i + window_size]
        future_prices  = all_prices[i + window_size : i + window_size + 7]

        vector = build_price_vector(window_prices)
        if vector is None:
            continue

        # Outcome: % change from end of window to end of future period
        start_close  = window_prices[-1].close
        end_close    = future_prices[-1].close
        future_return = (end_close - start_close) / start_close * 100 if start_close != 0 else 0.0

        windows.append(vector)
        outcomes.append(round(future_return, 4))
        start_dates.append(window_prices[0].date)

    return windows, outcomes, start_dates


def find_similar_patterns(ticker: str, db: Session, window_size: int = 14, top_k: int = 5) -> dict:
    """
    Main function — find historical periods most similar to RIGHT NOW.

    Steps:
    1. Get current window (last `window_size` days of prices)
    2. Build its fingerprint vector
    3. Build FAISS index from all historical windows
    4. Search for top_k most similar past windows
    5. Return what happened after each of those windows

    Returns a dict with:
      - matches        : list of top similar past periods with dates + outcomes
      - avg_return     : average % return across all matches
      - direction      : UP / DOWN / NEUTRAL based on average
      - confidence     : how much the matches agree (0-100)
      - current_window : the current price fingerprint info
    """
    ticker = ticker.upper()
    print(f"\n🔍 Building historical pattern index for {ticker}...")

    # ── STEP 1: Get current window ──
    current_prices = (
        db.query(DailyPrice)
        .filter(DailyPrice.ticker == ticker)
        .order_by(DailyPrice.date.desc())
        .limit(window_size)
        .all()
    )
    current_prices = current_prices[::-1]  # chronological order

    if len(current_prices) < window_size:
        return {"error": f"Not enough recent data. Need {window_size} days, have {len(current_prices)}."}

    current_vector = build_price_vector(current_prices)
    if current_vector is None:
        return {"error": "Could not build vector from current prices."}

    # ── STEP 2: Build historical windows ──
    windows, outcomes, start_dates = get_all_historical_windows(ticker, window_size, db)

    if len(windows) < top_k:
        return {"error": f"Not enough historical data for pattern matching. Have {len(windows)} windows."}

    print(f"✅ Built {len(windows)} historical windows for comparison.")

    # ── STEP 3: Build FAISS index ──
    vectors_matrix = np.stack(windows).astype(np.float32)
    dim            = vectors_matrix.shape[1]

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(vectors_matrix)
    query = current_vector.reshape(1, -1).copy()
    faiss.normalize_L2(query)

    # Build flat index (exact search — fine for <10k vectors)
    index = faiss.IndexFlatIP(dim)   # Inner Product = cosine similarity after normalization
    index.add(vectors_matrix)

    # ── STEP 4: Search ──
    distances, indices = index.search(query, top_k)

    # ── STEP 5: Build results ──
    matches = []
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        if idx < 0:
            continue

        outcome       = outcomes[idx]
        start_date    = start_dates[idx]
        similarity    = round(float(dist) * 100, 1)  # convert to percentage

        matches.append({
            "rank":        rank + 1,
            "start_date":  start_date,
            "similarity":  similarity,
            "outcome_pct": outcome,
            "direction":   "UP" if outcome > 0.3 else "DOWN" if outcome < -0.3 else "FLAT"
        })

    if not matches:
        return {"error": "No matches found."}

    # ── STEP 6: Summarize ──
    avg_return   = round(sum(m["outcome_pct"] for m in matches) / len(matches), 2)
    up_count     = sum(1 for m in matches if m["direction"] == "UP")
    down_count   = sum(1 for m in matches if m["direction"] == "DOWN")
    flat_count   = len(matches) - up_count - down_count

    # Direction based on majority vote
    if up_count > down_count and up_count > flat_count:
        direction = "UP"
    elif down_count > up_count and down_count > flat_count:
        direction = "DOWN"
    else:
        direction = "NEUTRAL"

    # Confidence: how much do the top matches agree?
    majority_count = max(up_count, down_count, flat_count)
    confidence     = round((majority_count / len(matches)) * 100)

    # Current window summary
    current_return     = current_prices[-1].close - current_prices[0].close
    current_return_pct = round(current_return / current_prices[0].close * 100, 2) if current_prices[0].close != 0 else 0

    print(f"✅ Pattern matching complete. Found {len(matches)} similar historical periods.")

    return {
        "ticker":           ticker,
        "matches":          matches,
        "avg_return":       avg_return,
        "direction":        direction,
        "confidence":       confidence,
        "up_count":         up_count,
        "down_count":       down_count,
        "flat_count":       flat_count,
        "current_window": {
            "start_date":   current_prices[0].date,
            "end_date":     current_prices[-1].date,
            "return_pct":   current_return_pct
        }
    }


if __name__ == "__main__":
    db     = SessionLocal()
    ticker = "AAPL"
    result = find_similar_patterns(ticker, db)

    if "error" in result:
        print(f"❌ {result['error']}")
    else:
        print(f"\n📊 Pattern Match Results for {ticker}")
        print(f"Current window: {result['current_window']['start_date']} → {result['current_window']['end_date']}")
        print(f"Current 14-day return: {result['current_window']['return_pct']:+.2f}%")
        print(f"\nTop {len(result['matches'])} similar historical periods:")
        for m in result['matches']:
            arrow = "📈" if m['direction'] == "UP" else "📉" if m['direction'] == "DOWN" else "➡️"
            print(f"  {m['rank']}. {m['start_date']} | Similarity: {m['similarity']}% | {arrow} {m['outcome_pct']:+.2f}% after 7 days")
        print(f"\n🎯 Historical Baseline: {result['direction']} | Avg move: {result['avg_return']:+.2f}% | Confidence: {result['confidence']}%")

    db.close()
