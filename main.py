"""
main.py — Stock Intelligence Platform
Phases 1–4 + Long-Term Verdict
"""

from database.db import init_db, SessionLocal
from data.stock_fetcher import get_or_create_profile, fetch_and_store_prices, get_recent_prices, update_last_searched
from data.news_fetcher import fetch_and_store_news, get_recent_news
from models.sentiment import run_sentiment_on_pending
from models.predictor import run_prediction
from models.verdict import run_full_verdict


def print_verdict_row(label: str, v: dict, current: float):
    action  = v["action"]
    emoji   = v["emoji"]
    base    = v["projected_base"]
    low     = v["projected_low"]
    high    = v["projected_high"]
    bpct    = v["base_pct"]
    lpct    = v["low_pct"]
    hpct    = v["high_pct"]
    sell_at = v["sell_at"]
    spct    = v["sell_at_pct"]

    print(f"""
  ┌─ {label} {'─'*(43-len(label))}┐
  │  Verdict      : {emoji}  {action:<28}│
  │  Projected    : ${base:<8.2f}  ({bpct:+.1f}%)              │
  │  Range        : ${low:.2f} — ${high:.2f}  ({lpct:+.1f}% to {hpct:+.1f}%)  │
  │  Sell Target  : ${sell_at:.2f}  (take profit at {spct:+.1f}%)   │
  └{'─'*47}┘""")


def run_pipeline(ticker: str):
    print("\n" + "="*55)
    print(f"  STOCK INTELLIGENCE PLATFORM")
    print(f"  Ticker: {ticker.upper()}")
    print("="*55)

    db = SessionLocal()

    try:
        # ── PHASE 1 ──────────────────────────────────────
        print("\n📦 PHASE 1 — Data Pipeline")
        print("\n[1/4] Checking company profile...")
        profile = get_or_create_profile(ticker, db)

        print("\n[2/4] Fetching stock price data...")
        fetch_and_store_prices(ticker, db)

        print("\n[3/4] Fetching news articles...")
        fetch_and_store_news(ticker, db, days_back=7)

        print("\n[4/4] Updating profile...")
        update_last_searched(ticker, db)

        # ── PHASE 2 ──────────────────────────────────────
        print("\n\n🧠 PHASE 2 — Sentiment Analysis")
        run_sentiment_on_pending(ticker, db)

        # ── PHASE 3 + 4 ──────────────────────────────────
        print("\n\n🎯 PHASE 3 + 4 — Pattern Matching & Short-Term Prediction")
        result  = run_prediction(ticker, db)
        current = result["signals"]["momentum"]
        price   = get_recent_prices(ticker, 1, db)
        current_price = price[-1].close if price else 0

        # ── VERDICT ──────────────────────────────────────
        verdict_data = run_full_verdict(
            ticker,
            short_direction=result["direction"],
            short_confidence=result["confidence"],
            db=db
        )

        # ── FINAL REPORT ─────────────────────────────────
        recent_prices = get_recent_prices(ticker, 7, db)
        recent_news   = get_recent_news(ticker, 7, db)
        v             = verdict_data.get("verdict", {})
        tech          = verdict_data.get("technicals", {})
        cur           = verdict_data.get("current", current_price)

        dir_icon = {"UP": "📈", "DOWN": "📉", "NEUTRAL": "➡️"}.get(result["direction"], "➡️")

        print("\n\n" + "="*55)
        print(f"  📋 FULL INVESTMENT REPORT: {profile.company_name}")
        print(f"  Current Price: ${cur:.2f}")
        print("="*55)

        # ── OVERALL VERDICT ──
        print(f"""
  ╔═══════════════════════════════════════════╗
  ║  OVERALL VERDICT:  {v.get('overall', 'N/A'):<24} ║
  ╚═══════════════════════════════════════════╝""")

        # ── SHORT TERM ──
        sigs = result["signals"]
        print(f"""
  📍 SHORT TERM PREDICTION (7 days)
  ─────────────────────────────────────────────
  Direction  : {dir_icon}  {result['direction']}
  Move Range : {result['move_low']:+.2f}%  to  {result['move_high']:+.2f}%
  Confidence : {result['confidence']}%
  Score      : {result['final_score']:.3f} / 1.000

  Signals:
    Sentiment  : {sigs['sentiment']['score']:.3f}  →  {sigs['sentiment']['label']}   (35%)
    Historical : {sigs['historical']['score']:.3f}  →  {sigs['historical']['label']}   (45%)
    Momentum   : {sigs['momentum']['score']:.3f}  →  {sigs['momentum']['label']}   (20%)""")

        # ── LONG TERM VERDICTS ──
        print(f"\n  📅 LONG-TERM ANALYSIS & VERDICTS")
        print(f"  ─────────────────────────────────────────────")
        print(f"  Technicals: RSI {tech.get('rsi','?')} | CAGR {tech.get('cagr','?')}%/yr | "
              f"MA Trend {tech.get('trend_score','?')}/3")
        print(f"  52W Range : ${tech.get('low_52w','?')} — ${tech.get('high_52w','?')}")
        print(f"  MA 20/50/200: ${tech.get('ma_20','?')} / ${tech.get('ma_50','?')} / ${tech.get('ma_200','?')}")

        print_verdict_row("6 MONTHS",  v.get("six_months", {}),  cur)
        print_verdict_row("1 YEAR",    v.get("one_year", {}),    cur)
        print_verdict_row("5 YEARS",   v.get("five_years", {}),  cur)

        # ── HISTORICAL MATCHES ──
        pat = result["pattern"]
        if "error" not in pat:
            print(f"\n  🔎 Top Historical Pattern Matches:")
            for m in pat["matches"]:
                arrow = "📈" if m["direction"] == "UP" else "📉" if m["direction"] == "DOWN" else "➡️"
                print(f"     {m['rank']}. {m['start_date']}  |  {m['similarity']}% similar  |  {arrow} {m['outcome_pct']:+.2f}% after 7d")

        # ── RECENT PRICES ──
        print(f"\n  💹 Last 7 days:")
        for p in recent_prices:
            icon = "🟢" if p.daily_return > 0 else "🔴" if p.daily_return < 0 else "⚪"
            print(f"     {icon} {p.date}  ${p.close:.2f}  {p.daily_return:+.2f}%")

        # ── NEWS ──
        if recent_news:
            print(f"\n  📰 Key news articles:")
            for n in recent_news[:5]:
                icon  = {"POSITIVE": "🟢", "NEGATIVE": "🔴", "NEUTRAL": "⚪"}.get(n.sentiment_label, "❓")
                score = f"{n.sentiment_score:.2f}" if n.sentiment_score else "?"
                print(f"     {icon} [{score}] {n.title[:60]}...")

        # ── EXPLANATION ──
        print(f"\n  📝 Analysis Summary:")
        print(f"  {result['explanation']}")

        print(f"\n  ⚠️  This is a decision-support tool, not financial advice.")
        print("="*55 + "\n")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise e
    finally:
        db.close()


if __name__ == "__main__":
    init_db()
    print("\n🚀 Stock Intelligence Platform")
    ticker = input("Enter stock ticker (e.g. AAPL, TSLA, XOM, RELIANCE.NS): ").strip().upper()
    if ticker:
        run_pipeline(ticker)
    else:
        print("❌ No ticker entered.")
