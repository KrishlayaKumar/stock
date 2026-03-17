# Stock Intelligence Platform 🚀
### Phase 1 — Data Pipeline (100% Free)

---

## What This Does
- Takes a stock ticker from you (e.g. AAPL, TSLA, XOM)
- **First time:** Downloads 5 years of price history + last 7 days of news
- **Every next time:** Only fetches new data since your last search (gap fill)
- Stores everything in a local SQLite database (a single file on your computer)

---

## Setup (Do this once)

### 1. Make sure Python is installed
```bash
python --version   # should be 3.9 or higher
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the platform
```bash
python main.py
```

### 4. Enter a stock ticker when prompted
```
Enter stock ticker (e.g. AAPL, TSLA, XOM, RELIANCE.NS): AAPL
```

---

## What Happens Internally

```
You enter: AAPL
    ↓
Is there an existing profile? 
    NO  → Create profile, fetch 5 years of prices, fetch 7 days of news
    YES → How many days since last search?
              → Fetch only those missing days of prices + news
    ↓
Store everything in stock_platform.db
    ↓
Print summary: recent prices + news articles
```

---

## Files Created
| File | Purpose |
|------|---------|
| `stock_platform.db` | SQLite database — all your data lives here |
| `database/db.py` | Database tables definition |
| `data/stock_fetcher.py` | Fetches stock prices using yfinance |
| `data/news_fetcher.py` | Fetches news using GDELT (free, no API key) |
| `main.py` | Main runner — orchestrates everything |

---

## Supported Stock Exchanges
Since we use yfinance, you can use tickers from any exchange:
- **US Stocks:** AAPL, TSLA, XOM, MSFT, GOOGL
- **Indian Stocks:** RELIANCE.NS, TCS.NS, INFY.NS (add .NS for NSE)
- **UK Stocks:** SHEL.L, BP.L
- **Crypto:** BTC-USD, ETH-USD

---

## Cost: ₹0 / $0
- yfinance → Free
- GDELT → Free  
- SQLite → Free
- Python → Free

---

## Coming Next
- **Phase 2:** FinBERT sentiment analysis on news articles
- **Phase 3:** Historical pattern matching with FAISS
- **Phase 4:** Prediction engine
- **Phase 5:** Web dashboard
