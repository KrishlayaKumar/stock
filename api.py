"""
Stock Prep — FastAPI Backend
Run with: uvicorn api:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import traceback

# ── Database ──
from database.db import init_db, SessionLocal

# ── Data pipeline ──  (get_or_create_profile & update_last_searched live HERE, not in db.py)
from data.stock_fetcher import get_or_create_profile, fetch_and_store_prices, get_recent_prices, update_last_searched
from data.news_fetcher  import fetch_and_store_news

# ── Models ──  (run_sentiment_analysis does not exist — correct names below)
from models.sentiment       import run_sentiment_on_pending, calculate_overall_sentiment
from models.pattern_matcher import find_similar_patterns          # build_pattern_index does not exist
from models.predictor       import run_prediction
from models.verdict         import run_full_verdict

# ── Init DB on startup ──
init_db()

app = FastAPI(title="Stock Prep API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_frontend():
    return FileResponse("stockprep_final.html")


# ══════════════════════════════════════════
#  MAIN ENDPOINT — Full Analysis Pipeline
# ══════════════════════════════════════════

@app.get("/analyse/{ticker}")
def analyse(ticker: str):
    ticker = ticker.upper().strip()
    db = SessionLocal()          # create session here, pass into every function

    try:
        # ── Phase 1: Data Pipeline ──
        profile = get_or_create_profile(ticker, db)
        fetch_and_store_prices(ticker, db)
        fetch_and_store_news(ticker, db)
        update_last_searched(ticker, db)

        # ── Phase 2: Sentiment ──
        run_sentiment_on_pending(ticker, db)                       # label pending articles
        sentiment = calculate_overall_sentiment(ticker, days=7, db=db)

        # ── Phase 3: Pattern Matching ──
        pattern = find_similar_patterns(ticker, db, window_size=14, top_k=5)

        # ── Phase 4: Prediction ──
        prediction = run_prediction(ticker, db)

        # ── Phase 5: Long-Term Verdict ──
        short_dir  = prediction["direction"]
        short_conf = prediction["confidence"]
        verdict    = run_full_verdict(ticker, short_dir, short_conf, db)

        return build_response(ticker, profile, sentiment, prediction, pattern, verdict, db)

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()


# ══════════════════════════════════════════
#  HELPER — Build JSON Response
# ══════════════════════════════════════════

def build_response(ticker, profile, sentiment, prediction, pattern, verdict, db):
    from datetime import datetime

    tech = verdict.get("technicals", {})
    proj = verdict.get("projections", {})
    verd = verdict.get("verdict", {})
    curr = tech.get("current", 0.0)

    # ── Last 7 days prices ──
    prices_raw = get_recent_prices(ticker, 7, db)
    prices = []
    for p in prices_raw:
        date_str = p.date if isinstance(p.date, str) else str(p.date)
        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d")
            label = dt.strftime("%b %d").replace(" 0", " ")   # "Mar 9" not "Mar 09"
        except Exception:
            label = date_str
        prices.append({
            "date":   label,
            "close":  round(float(p.close), 2),
            "change": round(float(p.daily_return or 0), 2)     # real field name is daily_return
        })

    # ── Daily change ──
    daily_change = prices[-1]["change"] if prices else 0.0
    change_dir   = "up" if daily_change >= 0 else "down"

    # ── Sentiment breakdown ──
    sent_score = sentiment.get("overall_score", 0.5)
    sent_label = sentiment.get("label", "NEUTRAL")
    sent_bd    = sentiment.get("breakdown", {})

    # ── Signals ──
    sig     = prediction.get("signals", {})
    s_score = sig.get("sentiment",  {}).get("score", sent_score)
    h_score = sig.get("historical", {}).get("score", 0.5)
    m_score = sig.get("momentum",   {}).get("score", 0.5)

    def sig_label(score):
        return "UP" if score >= 0.56 else ("DOWN" if score <= 0.44 else "NEUTRAL")

    # ── Pattern matches ──
    matches_out = []
    for m in (pattern.get("matches") or [])[:5]:
        ret = m.get("outcome_pct", 0)
        matches_out.append({
            "date":       str(m.get("start_date", "")),
            "similarity": f"{m.get('similarity', 0)}%",
            "outcome":    f"{'+' if ret >= 0 else ''}{round(ret, 2)}%",
            "up":         ret >= 0
        })

    # ── Long-term projections & verdicts ──
    s6m   = proj.get("six_months", {})
    s1y   = proj.get("one_year",   {})
    s5y   = proj.get("five_years", {})
    v6m_d = verd.get("six_months",  {})
    v1y_d = verd.get("one_year",    {})
    v5y_d = verd.get("five_years",  {})

    def fmt_proj(proj_d):
        base = proj_d.get("base", 0)
        pct  = proj_d.get("base_pct", 0)
        sign = "+" if pct >= 0 else ""
        return f"${round(base, 2)} ({sign}{round(pct, 1)}%)"

    def fmt_range(proj_d):
        lo = round(proj_d.get("low",  0), 0)
        hi = round(proj_d.get("high", 0), 0)
        return f"${int(lo)}—${int(hi)}"

    def fmt_sell(verd_d):
        sell = verd_d.get("sell_at", 0)
        pct  = verd_d.get("sell_at_pct", 0)
        return f"${round(sell, 2)} (+{round(pct, 1)}%)"

    def verd_label(verd_d):
        return verd_d.get("action", "HOLD")

    # ── Overall verdict string ──
    overall_str = verd.get("overall", "HOLD 🟡")

    # ── News headlines from DB ──
    news_items = []
    from data.news_fetcher import get_recent_news
    raw_news = get_recent_news(ticker, 7, db)
    for a in raw_news[:4]:
        lbl   = (a.sentiment_label or "neutral").upper()
        s_key = "pos" if lbl == "POSITIVE" else ("neg" if lbl == "NEGATIVE" else "neu")
        news_items.append({"sentiment": s_key, "headline": (a.title or "")[:80]})

    # ── MA trend count ──
    ma_count = sum([
        1 if tech.get("above_ma20")  else 0,
        1 if tech.get("above_ma50")  else 0,
        1 if tech.get("above_ma200") else 0,
    ])

    return {
        # Company
        "ticker":        ticker,
        "company_name":  profile.company_name or ticker,
        "sector":        f"{profile.sector or '—'} · {profile.exchange or '—'}",
        "current_price": round(curr, 2),
        "daily_change":  round(daily_change, 2),
        "change_dir":    change_dir,

        # Verdict
        "overall_verdict": overall_str,
        "confidence":      prediction.get("confidence", 50),
        "final_score":     round(prediction.get("final_score", 0.5), 4),
        "direction":       prediction.get("direction", "NEUTRAL"),
        "move_low":        round(prediction.get("move_low",  0), 2),
        "move_high":       round(prediction.get("move_high", 0), 2),

        # Signals
        "signals": {
            "sentiment":  {"score": round(s_score, 3), "label": sig_label(s_score),
                           "positive_count": sent_bd.get("POSITIVE", 0),
                           "negative_count": sent_bd.get("NEGATIVE", 0),
                           "neutral_count":  sent_bd.get("NEUTRAL",  0)},
            "historical": {"score": round(h_score, 3), "label": sig_label(h_score)},
            "momentum":   {"score": round(m_score, 3), "label": sig_label(m_score)},
        },

        # Technicals — cast everything to native Python types (numpy types break JSON serialization)
        "technicals": {
            "rsi":         float(tech.get("rsi",        0)),
            "cagr":        float(tech.get("cagr",        0)),
            "ma_20":       float(tech.get("ma_20",       0)),
            "ma_50":       float(tech.get("ma_50",       0)),
            "ma_200":      float(tech.get("ma_200",      0)),
            "high_52w":    float(tech.get("high_52w",    0)),
            "low_52w":     float(tech.get("low_52w",     0)),
            "above_ma20":  bool(tech.get("above_ma20",  False)),
            "above_ma50":  bool(tech.get("above_ma50",  False)),
            "above_ma200": bool(tech.get("above_ma200", False)),
        },
        "ma_trend": f"{ma_count}/3",

        # Prices (last 7 days)
        "prices": prices,

        # Pattern
        "pattern": {
            "matches":    matches_out,
            "avg_return": pattern.get("avg_return",  0),
            "direction":  pattern.get("direction",   "NEUTRAL"),
            "confidence": pattern.get("confidence",  0),
        },

        # Sentiment counts
        "sentiment_counts": {
            "positive": sent_bd.get("POSITIVE", 0),
            "negative": sent_bd.get("NEGATIVE", 0),
            "neutral":  sent_bd.get("NEUTRAL",  0),
            "total":    sentiment.get("article_count", 0),
        },

        # Long-term verdicts (structured) — cast numpy types to native Python
        "verdict": {
            "overall":    overall_str,
            "six_months": {k: (float(v) if hasattr(v, 'item') else v) for k, v in {**s6m, "verdict": verd_label(v6m_d), "label": verd_label(v6m_d)}.items()},
            "one_year":   {k: (float(v) if hasattr(v, 'item') else v) for k, v in {**s1y, "verdict": verd_label(v1y_d), "label": verd_label(v1y_d)}.items()},
            "five_years": {k: (float(v) if hasattr(v, 'item') else v) for k, v in {**s5y, "verdict": verd_label(v5y_d), "label": verd_label(v5y_d)}.items()},
        },

        # Long-term formatted strings (used directly by mapApiToDash in HTML)
        "v6m": verd_label(v6m_d), "p6m": fmt_proj(s6m), "r6m": fmt_range(s6m), "s6m": fmt_sell(v6m_d),
        "v1y": verd_label(v1y_d), "p1y": fmt_proj(s1y), "r1y": fmt_range(s1y), "s1y": fmt_sell(v1y_d),
        "v5y": verd_label(v5y_d), "p5y": fmt_proj(s5y), "r5y": fmt_range(s5y), "s5y": fmt_sell(v5y_d),

        # News
        "news": news_items,

        # Explanation
        "explanation": prediction.get("explanation", "Analysis complete."),
    }


# ══════════════════════════════════════════
#  BONUS ENDPOINTS
# ══════════════════════════════════════════

@app.get("/health")
def health():
    return {"status": "ok", "message": "Stock Prep API is running"}


@app.get("/news/{ticker}")
def get_news(ticker: str, limit: int = 10):
    db = SessionLocal()
    try:
        from data.news_fetcher import get_recent_news
        articles = get_recent_news(ticker.upper(), 7, db)[:limit]
        return {"ticker": ticker, "articles": [
            {
                "title":     a.title,
                "source":    a.source,
                "published": a.published_at,
                "sentiment": a.sentiment_label,
            }
            for a in articles
        ]}
    finally:
        db.close()
