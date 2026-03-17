"""
database/db.py
Sets up SQLite database with all tables needed for the platform.
"""

from sqlalchemy import create_engine, Column, String, Float, Integer, DateTime, Text, Boolean
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime

# SQLite - completely free, no setup needed, file stored locally
DATABASE_URL = "sqlite:///./stock_platform.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


# ─────────────────────────────────────────────
# TABLE 1: Company Profiles
# One row per company. Created first time user searches a stock.
# ─────────────────────────────────────────────
class CompanyProfile(Base):
    __tablename__ = "company_profiles"

    ticker          = Column(String, primary_key=True)   # e.g. AAPL
    company_name    = Column(String)                      # e.g. Apple Inc.
    sector          = Column(String)                      # e.g. Technology
    industry        = Column(String)                      # e.g. Consumer Electronics
    exchange        = Column(String)                      # e.g. NASDAQ
    country         = Column(String)                      # e.g. US
    created_at      = Column(DateTime, default=datetime.utcnow)
    last_updated    = Column(DateTime, default=datetime.utcnow)
    last_searched   = Column(DateTime, default=datetime.utcnow)  # KEY: used to detect gaps
    total_searches  = Column(Integer, default=0)


# ─────────────────────────────────────────────
# TABLE 2: Daily Stock Prices
# One row per company per day.
# ─────────────────────────────────────────────
class DailyPrice(Base):
    __tablename__ = "daily_prices"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    ticker      = Column(String, index=True)
    date        = Column(String, index=True)   # stored as YYYY-MM-DD string
    open        = Column(Float)
    high        = Column(Float)
    low         = Column(Float)
    close       = Column(Float)
    volume      = Column(Float)
    # Calculated fields
    daily_return    = Column(Float)   # % change from previous day
    is_historical   = Column(Boolean, default=False)  # True = loaded once at start, False = daily update


# ─────────────────────────────────────────────
# TABLE 3: News Articles
# One row per news article per company.
# ─────────────────────────────────────────────
class NewsArticle(Base):
    __tablename__ = "news_articles"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    ticker          = Column(String, index=True)
    title           = Column(Text)
    description     = Column(Text)
    source          = Column(String)
    published_at    = Column(String)   # ISO date string
    url             = Column(Text)
    fetched_at      = Column(DateTime, default=datetime.utcnow)
    # Sentiment fields (filled later by FinBERT)
    sentiment_label = Column(String, nullable=True)   # POSITIVE / NEGATIVE / NEUTRAL
    sentiment_score = Column(Float, nullable=True)    # 0.0 to 1.0


# ─────────────────────────────────────────────
# TABLE 4: Predictions
# One row per prediction made.
# ─────────────────────────────────────────────
class Prediction(Base):
    __tablename__ = "predictions"

    id                  = Column(Integer, primary_key=True, autoincrement=True)
    ticker              = Column(String, index=True)
    predicted_at        = Column(DateTime, default=datetime.utcnow)
    time_horizon_days   = Column(Integer)           # e.g. 7 for 1 week
    direction           = Column(String)            # UP / DOWN / NEUTRAL
    estimated_move_low  = Column(Float)             # e.g. 1.5 (%)
    estimated_move_high = Column(Float)             # e.g. 2.8 (%)
    confidence_score    = Column(Float)             # 0 to 100
    sentiment_score     = Column(Float)             # 0.0 to 1.0
    key_news_driver     = Column(Text)
    historical_match    = Column(Text)
    explanation         = Column(Text)
    # Outcome tracking (filled after time_horizon_days pass)
    actual_move         = Column(Float, nullable=True)    # actual % change
    was_correct         = Column(Boolean, nullable=True)  # did direction match?
    outcome_recorded    = Column(Boolean, default=False)


def init_db():
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine)
    print("✅ Database initialized successfully.")


def get_db():
    """Dependency for FastAPI routes."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
# ── ADD THESE TWO FUNCTIONS to the bottom of database/db.py ──

def get_recent_prices(ticker: str, days: int = 7):
    """Returns the last N price records for a ticker"""
    session = SessionLocal()
    try:
        profile = session.query(CompanyProfile).filter_by(ticker=ticker).first()
        if not profile:
            return []
        prices = (
            session.query(DailyPrice)
            .filter_by(company_id=profile.id)
            .order_by(DailyPrice.date.desc())
            .limit(days)
            .all()
        )
        return list(reversed(prices))  # oldest first
    finally:
        session.close()


def get_stored_news(ticker: str, limit: int = 10):
    """Returns the most recent stored news articles for a ticker"""
    session = SessionLocal()
    try:
        profile = session.query(CompanyProfile).filter_by(ticker=ticker).first()
        if not profile:
            return []
        articles = (
            session.query(NewsArticle)
            .filter_by(company_id=profile.id)
            .order_by(NewsArticle.published_date.desc())
            .limit(limit)
            .all()
        )
        return articles
    finally:
        session.close()

if __name__ == "__main__":
    init_db()
