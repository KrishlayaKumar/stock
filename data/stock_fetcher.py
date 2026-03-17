"""
data/stock_fetcher.py
Handles all stock price data fetching using yfinance (100% free).

Logic:
- First time a stock is searched → fetch 5 years of historical data
- Returning search → detect gap from last_searched date → fill only missing days
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from database.db import CompanyProfile, DailyPrice, SessionLocal


def get_or_create_profile(ticker: str, db: Session) -> CompanyProfile:
    """
    Check if company profile exists.
    If yes → return it.
    If no → fetch company info from yfinance and create it.
    """
    ticker = ticker.upper().strip()
    profile = db.query(CompanyProfile).filter(CompanyProfile.ticker == ticker).first()

    if profile:
        print(f"✅ Found existing profile for {ticker}")
        return profile

    # First time — fetch company info
    print(f"🆕 New company detected: {ticker}. Creating profile...")
    stock = yf.Ticker(ticker)
    info = stock.info

    profile = CompanyProfile(
        ticker       = ticker,
        company_name = info.get("longName", ticker),
        sector       = info.get("sector", "Unknown"),
        industry     = info.get("industry", "Unknown"),
        exchange     = info.get("exchange", "Unknown"),
        country      = info.get("country", "Unknown"),
        created_at   = datetime.utcnow(),
        last_updated = datetime.utcnow(),
        last_searched= datetime.utcnow(),
        total_searches = 0
    )
    db.add(profile)
    db.commit()
    print(f"✅ Profile created: {profile.company_name} | {profile.sector} | {profile.exchange}")
    return profile


def fetch_and_store_prices(ticker: str, db: Session):
    """
    Main function — decides whether to do a full historical load or gap fill.
    
    FIRST TIME:
        → Fetch last 5 years of data
        → Store all rows with is_historical = True
    
    RETURNING (gap detected):
        → Detect last date stored in DB
        → Fetch only from that date to today
        → Store new rows with is_historical = False
    """
    ticker = ticker.upper().strip()

    # Check what data we already have
    last_record = (
        db.query(DailyPrice)
        .filter(DailyPrice.ticker == ticker)
        .order_by(DailyPrice.date.desc())
        .first()
    )

    if last_record is None:
        # ── FIRST TIME ──
        print(f"📥 First time for {ticker}. Fetching 5 years of historical data...")
        start_date = datetime.today() - timedelta(days=5 * 365)
        is_historical = True
    else:
        # ── RETURNING ──
        last_date = datetime.strptime(last_record.date, "%Y-%m-%d")
        gap_days = (datetime.today() - last_date).days

        if gap_days <= 1:
            print(f"✅ {ticker} data is already up to date.")
            return

        print(f"🔄 Gap detected for {ticker}: {gap_days} days missing. Filling from {last_record.date}...")
        start_date = last_date + timedelta(days=1)
        is_historical = False

    # Fetch from yfinance
    stock = yf.Ticker(ticker)
    df = stock.history(start=start_date.strftime("%Y-%m-%d"))

    if df.empty:
        print(f"⚠️ No data returned for {ticker}. Market might have been closed.")
        return

    # Calculate daily returns
    df["daily_return"] = df["Close"].pct_change() * 100  # percentage

    # Store each row
    rows_added = 0
    for date, row in df.iterrows():
        date_str = date.strftime("%Y-%m-%d")

        # Skip if already exists (avoid duplicates)
        exists = db.query(DailyPrice).filter(
            DailyPrice.ticker == ticker,
            DailyPrice.date == date_str
        ).first()

        if exists:
            continue

        price = DailyPrice(
            ticker       = ticker,
            date         = date_str,
            open         = round(float(row["Open"]), 4),
            high         = round(float(row["High"]), 4),
            low          = round(float(row["Low"]), 4),
            close        = round(float(row["Close"]), 4),
            volume       = float(row["Volume"]),
            daily_return = round(float(row["daily_return"]) if not pd.isna(row["daily_return"]) else 0.0, 4),
            is_historical= is_historical
        )
        db.add(price)
        rows_added += 1

    db.commit()
    print(f"✅ Stored {rows_added} new price records for {ticker}.")


def get_recent_prices(ticker: str, days: int, db: Session) -> list:
    """
    Returns the last N days of price data for a stock.
    Used by the prediction engine.
    """
    records = (
        db.query(DailyPrice)
        .filter(DailyPrice.ticker == ticker.upper())
        .order_by(DailyPrice.date.desc())
        .limit(days)
        .all()
    )
    return records[::-1]  # return in chronological order


def update_last_searched(ticker: str, db: Session):
    """Update the last_searched timestamp and increment search count."""
    profile = db.query(CompanyProfile).filter(CompanyProfile.ticker == ticker.upper()).first()
    if profile:
        profile.last_searched = datetime.utcnow()
        profile.total_searches += 1
        db.commit()


if __name__ == "__main__":
    # Quick test
    db = SessionLocal()
    ticker = "AAPL"
    get_or_create_profile(ticker, db)
    fetch_and_store_prices(ticker, db)
    prices = get_recent_prices(ticker, 7, db)
    print(f"\n📊 Last 7 days of {ticker}:")
    for p in prices:
        print(f"  {p.date} | Close: ${p.close} | Return: {p.daily_return}%")
    db.close()
