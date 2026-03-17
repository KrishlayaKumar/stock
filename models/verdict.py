"""
models/verdict.py
Long-term prediction + Buy/Sell/Hold verdict engine.

Timeframes:
  - Short term  : 7 days
  - Medium term : 6 months
  - Long term   : 1 year
  - Extended    : 5 years

Verdict: BUY / HOLD / SELL with target sell price and % gain
"""

import numpy as np
from sqlalchemy.orm import Session
from database.db import DailyPrice, CompanyProfile, SessionLocal


def get_price_history(ticker: str, db: Session) -> list:
    return (
        db.query(DailyPrice)
        .filter(DailyPrice.ticker == ticker.upper())
        .order_by(DailyPrice.date.asc())
        .all()
    )


def calculate_technicals(prices: list) -> dict:
    """
    Calculate key technical indicators from price history.
    Used for long-term projections.
    """
    closes  = [p.close for p in prices]
    volumes = [p.volume for p in prices]

    if len(closes) < 50:
        return {}

    # Moving averages
    ma_20  = np.mean(closes[-20:])
    ma_50  = np.mean(closes[-50:])
    ma_200 = np.mean(closes[-200:]) if len(closes) >= 200 else np.mean(closes)

    current = closes[-1]

    # RSI (14-day)
    gains, losses = [], []
    for i in range(1, min(15, len(closes))):
        diff = closes[-i] - closes[-i-1]
        (gains if diff > 0 else losses).append(abs(diff))
    avg_gain = np.mean(gains) if gains else 0
    avg_loss = np.mean(losses) if losses else 0.001
    rsi = 100 - (100 / (1 + avg_gain / avg_loss))

    # Historical annual return (CAGR)
    if len(closes) >= 252:
        years = len(closes) / 252
        cagr = ((closes[-1] / closes[0]) ** (1 / years) - 1) * 100
    else:
        cagr = 0

    # Average daily return and volatility
    returns    = [(closes[i] - closes[i-1]) / closes[i-1] * 100 for i in range(1, len(closes))]
    avg_daily  = np.mean(returns)
    volatility = np.std(returns)

    # 52-week high/low
    year_prices = closes[-252:] if len(closes) >= 252 else closes
    high_52w    = max(year_prices)
    low_52w     = min(year_prices)

    # Trend: is price above key moving averages?
    above_ma20  = current > ma_20
    above_ma50  = current > ma_50
    above_ma200 = current > ma_200

    trend_score = sum([above_ma20, above_ma50, above_ma200])  # 0, 1, 2, or 3

    return {
        "current":      round(current, 2),
        "ma_20":        round(ma_20, 2),
        "ma_50":        round(ma_50, 2),
        "ma_200":       round(ma_200, 2),
        "rsi":          round(rsi, 1),
        "cagr":         round(cagr, 2),
        "avg_daily":    round(avg_daily, 4),
        "volatility":   round(volatility, 4),
        "high_52w":     round(high_52w, 2),
        "low_52w":      round(low_52w, 2),
        "trend_score":  trend_score,
        "above_ma20":   above_ma20,
        "above_ma50":   above_ma50,
        "above_ma200":  above_ma200,
    }


def project_price(current_price: float, avg_daily_return: float,
                  volatility: float, trading_days: int, cagr: float) -> dict:
    """
    Project a price target for a future period.

    Uses:
    - Historical CAGR as the base growth engine
    - Volatility to define an upper/lower band
    - Conservative and optimistic scenarios

    Returns: base, low, high projected prices and % changes.
    """
    # Base: compound the average daily return
    base_price = current_price * ((1 + avg_daily_return / 100) ** trading_days)

    # Also use CAGR-based projection (more reliable for longer periods)
    annual_days = 252
    cagr_price  = current_price * ((1 + cagr / 100) ** (trading_days / annual_days))

    # Blend: short term uses daily momentum, long term uses CAGR
    blend_weight = min(trading_days / 252, 1.0)  # 0 = short term, 1 = long term
    blended      = base_price * (1 - blend_weight) + cagr_price * blend_weight

    # Uncertainty band: wider for longer timeframes
    uncertainty = volatility * np.sqrt(trading_days) / 100
    low_price   = blended * (1 - uncertainty * 0.8)
    high_price  = blended * (1 + uncertainty * 0.8)

    def pct(target):
        return round((target - current_price) / current_price * 100, 1)

    return {
        "base":     round(blended, 2),
        "low":      round(low_price, 2),
        "high":     round(high_price, 2),
        "base_pct": pct(blended),
        "low_pct":  pct(low_price),
        "high_pct": pct(high_price),
    }


def determine_verdict(tech: dict, short_direction: str, short_confidence: int,
                      proj_6m: dict, proj_1y: dict, proj_5y: dict) -> dict:
    """
    Generate BUY / HOLD / SELL verdict for each timeframe.

    Rules:
    - BUY  : projected upside > 5%, trend score >= 2, RSI not overbought (< 75)
    - SELL : projected downside, trend score <= 1, RSI overbought (> 70)
    - HOLD : everything in between
    """
    current = tech["current"]
    rsi     = tech["rsi"]
    trend   = tech["trend_score"]  # 0-3

    def single_verdict(proj: dict, days: int) -> dict:
        base_pct = proj["base_pct"]

        # RSI adjustment
        rsi_penalty  = rsi > 72   # overbought → reduce buy signal
        rsi_boost    = rsi < 35   # oversold  → boost buy signal

        # Scoring: each factor adds/removes points
        score = 0
        score += trend                           # 0-3 for MA alignment
        score += 1 if base_pct > 5 else 0        # projected growth
        score += 1 if base_pct > 15 else 0       # strong growth bonus
        score += 1 if rsi_boost else 0            # oversold bonus
        score -= 1 if rsi_penalty else 0          # overbought penalty
        score -= 1 if base_pct < 0 else 0         # projected loss penalty
        score -= 1 if base_pct < -10 else 0       # strong loss penalty

        if score >= 4:
            action = "STRONG BUY"
            emoji  = "🟢🟢"
        elif score >= 2:
            action = "BUY"
            emoji  = "🟢"
        elif score == 1:
            action = "HOLD"
            emoji  = "🟡"
        elif score == 0:
            action = "WEAK HOLD"
            emoji  = "🟡"
        else:
            action = "SELL"
            emoji  = "🔴"

        # Target sell price: base projection + 10% buffer for long term
        if days >= 252:
            sell_target     = round(proj["high"] * 0.92, 2)   # sell before hitting high
        else:
            sell_target     = round(proj["base"] * 1.05, 2)   # short term: 5% above base

        sell_target_pct = round((sell_target - current) / current * 100, 1)

        return {
            "action":          action,
            "emoji":           emoji,
            "score":           score,
            "sell_at":         sell_target,
            "sell_at_pct":     sell_target_pct,
            "projected_base":  proj["base"],
            "projected_low":   proj["low"],
            "projected_high":  proj["high"],
            "base_pct":        proj["base_pct"],
            "low_pct":         proj["low_pct"],
            "high_pct":        proj["high_pct"],
        }

    # Short term uses sentiment-based prediction direction
    short_score_adj = 1 if short_direction == "UP" else -1 if short_direction == "DOWN" else 0
    short_proj = project_price(current, tech["avg_daily"], tech["volatility"], 7, tech["cagr"])
    short      = single_verdict(short_proj, 7)
    short["score"] += short_score_adj

    v_6m  = single_verdict(proj_6m,  126)
    v_1y  = single_verdict(proj_1y,  252)
    v_5y  = single_verdict(proj_5y,  1260)

    # Overall verdict: weighted average of timeframes
    # Long term matters more for investment decisions
    overall_score = (
        short["score"] * 0.15 +
        v_6m["score"]  * 0.25 +
        v_1y["score"]  * 0.35 +
        v_5y["score"]  * 0.25
    )

    if overall_score >= 3.5:
        overall = "STRONG BUY 🟢🟢"
    elif overall_score >= 2.0:
        overall = "BUY 🟢"
    elif overall_score >= 0.5:
        overall = "HOLD 🟡"
    else:
        overall = "SELL 🔴"

    return {
        "overall":      overall,
        "short_term":   short,
        "six_months":   v_6m,
        "one_year":     v_1y,
        "five_years":   v_5y,
    }


def run_full_verdict(ticker: str, short_direction: str,
                     short_confidence: int, db: Session) -> dict:
    """
    Main function. Run complete long-term analysis and verdict.
    Called from main.py with the short-term prediction result.
    """
    ticker = ticker.upper()
    print(f"\n📅 Running long-term analysis for {ticker}...")

    prices = get_price_history(ticker, db)
    if len(prices) < 30:
        return {"error": "Not enough price history for long-term analysis."}

    tech = calculate_technicals(prices)
    if not tech:
        return {"error": "Could not calculate technical indicators."}

    current = tech["current"]
    avg_d   = tech["avg_daily"]
    vol     = tech["volatility"]
    cagr    = tech["cagr"]

    # Project prices for each timeframe
    proj_6m = project_price(current, avg_d, vol, 126,  cagr)   # ~6 months
    proj_1y = project_price(current, avg_d, vol, 252,  cagr)   # ~1 year
    proj_5y = project_price(current, avg_d, vol, 1260, cagr)   # ~5 years

    print(f"  ✅ Technicals calculated  | RSI: {tech['rsi']} | CAGR: {tech['cagr']}%")
    print(f"  ✅ Projections computed   | 6M: {proj_6m['base_pct']:+.1f}% | 1Y: {proj_1y['base_pct']:+.1f}% | 5Y: {proj_5y['base_pct']:+.1f}%")

    verdict = determine_verdict(
        tech, short_direction, short_confidence,
        proj_6m, proj_1y, proj_5y
    )

    return {
        "ticker":      ticker,
        "current":     current,
        "technicals":  tech,
        "projections": {
            "six_months": proj_6m,
            "one_year":   proj_1y,
            "five_years": proj_5y,
        },
        "verdict":     verdict,
    }
