"""
data/news_fetcher.py
Fetches news using Yahoo Finance RSS + Google News RSS.
- Completely free
- No API key needed
- Much faster and more reliable than GDELT
"""

import requests
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from database.db import NewsArticle, CompanyProfile, SessionLocal


def fetch_yahoo_finance_rss(ticker: str) -> list:
    """
    Fetch news from Yahoo Finance RSS feed for a ticker.
    Example: https://feeds.finance.yahoo.com/rss/2.0/headline?s=AAPL
    """
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
    articles = []

    try:
        response = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        root = ET.fromstring(response.content)

        for item in root.findall(".//item"):
            title       = item.findtext("title", "").strip()
            description = item.findtext("description", "").strip()
            pub_date    = item.findtext("pubDate", "").strip()
            link        = item.findtext("link", "").strip()
            source      = "Yahoo Finance"

            if title:
                articles.append({
                    "title":        title,
                    "description":  description,
                    "published_at": pub_date,
                    "url":          link,
                    "source":       source
                })

        print(f"  📡 Yahoo Finance RSS: {len(articles)} articles")
    except Exception as e:
        print(f"  ⚠️ Yahoo Finance RSS failed: {e}")

    return articles


def fetch_google_news_rss(ticker: str, company_name: str) -> list:
    """
    Fetch news from Google News RSS for a company name + ticker.
    Example: https://news.google.com/rss/search?q=Apple+AAPL+stock
    """
    # Build search query
    clean_name = (company_name
                  .replace(" Inc.", "").replace(" Inc", "")
                  .replace(" Corp.", "").replace(" Corp", "")
                  .replace(" Ltd.", "").replace(" Ltd", "")
                  .replace(" Corporation", "").strip())

    query = f"{clean_name} {ticker} stock"
    url   = f"https://news.google.com/rss/search?q={requests.utils.quote(query)}&hl=en-US&gl=US&ceid=US:en"
    articles = []

    try:
        response = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        root = ET.fromstring(response.content)

        for item in root.findall(".//item"):
            title       = item.findtext("title", "").strip()
            pub_date    = item.findtext("pubDate", "").strip()
            link        = item.findtext("link", "").strip()
            # Google News title format: "Headline - Source Name"
            source = "Google News"
            if " - " in title:
                parts  = title.rsplit(" - ", 1)
                title  = parts[0].strip()
                source = parts[1].strip()

            if title:
                articles.append({
                    "title":        title,
                    "description":  "",
                    "published_at": pub_date,
                    "url":          link,
                    "source":       source
                })

        print(f"  📡 Google News RSS: {len(articles)} articles")
    except Exception as e:
        print(f"  ⚠️ Google News RSS failed: {e}")

    return articles


def fetch_all_news(ticker: str, company_name: str) -> list:
    """
    Fetch from both Yahoo Finance and Google News.
    Deduplicate by title.
    """
    print(f"📰 Fetching news for {ticker}...")

    yahoo_articles  = fetch_yahoo_finance_rss(ticker)
    google_articles = fetch_google_news_rss(ticker, company_name)

    # Merge and deduplicate by title
    all_articles = yahoo_articles + google_articles
    seen_titles  = set()
    unique       = []

    for article in all_articles:
        title_key = article["title"].lower()[:80]
        if title_key not in seen_titles:
            seen_titles.add(title_key)
            unique.append(article)

    print(f"✅ Total unique articles fetched: {len(unique)}")
    return unique


def store_news_articles(ticker: str, articles: list, db: Session):
    """Store fetched articles. Skip duplicates by URL or title."""
    stored = 0
    for article in articles:
        url   = article.get("url", "")
        title = article.get("title", "")

        # Skip duplicates
        exists = (
            db.query(NewsArticle)
            .filter(
                (NewsArticle.url == url) |
                (NewsArticle.title == title)
            )
            .first()
        )
        if exists:
            continue

        news = NewsArticle(
            ticker          = ticker.upper(),
            title           = title,
            description     = article.get("description", ""),
            source          = article.get("source", ""),
            published_at    = article.get("published_at", ""),
            url             = url,
            fetched_at      = datetime.utcnow(),
            sentiment_label = None,
            sentiment_score = None
        )
        db.add(news)
        stored += 1

    db.commit()
    print(f"✅ Stored {stored} new articles for {ticker}.")


def fetch_and_store_news(ticker: str, db: Session, days_back: int = 7):
    """
    Main function — fetch news and store it.
    Non-blocking: pipeline continues even if news fetch fails.
    """
    ticker = ticker.upper()

    profile = db.query(CompanyProfile).filter(CompanyProfile.ticker == ticker).first()
    if not profile:
        print(f"⚠️ No profile found for {ticker}.")
        return

    # Detect gap
    if profile.last_searched:
        gap_days = (datetime.utcnow() - profile.last_searched).days
        if gap_days > 0:
            print(f"📅 Gap detected: {gap_days} days since last search.")
        else:
            print(f"📅 Fetching latest news for {ticker}.")

    try:
        articles = fetch_all_news(ticker, profile.company_name)
        if articles:
            store_news_articles(ticker, articles, db)
        else:
            print("⚠️ No news articles found. Continuing without news.")
    except Exception as e:
        print(f"⚠️ News fetch skipped: {e}. Continuing pipeline...")


def get_recent_news(ticker: str, days: int, db: Session) -> list:
    """Returns recent news articles for a stock."""
    cutoff   = datetime.utcnow() - timedelta(days=days)
    articles = (
        db.query(NewsArticle)
        .filter(NewsArticle.ticker == ticker.upper())
        .filter(NewsArticle.fetched_at >= cutoff)
        .order_by(NewsArticle.fetched_at.desc())
        .all()
    )
    return articles


if __name__ == "__main__":
    db     = SessionLocal()
    ticker = "AAPL"
    fetch_and_store_news(ticker, db)
    news = get_recent_news(ticker, 7, db)
    print(f"\n📰 Stored articles for {ticker}:")
    for n in news[:5]:
        print(f"  [{n.source}] {n.title[:70]}")
    db.close()
