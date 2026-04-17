# finsentinel

Financial news sentiment pipeline with confidence-gated model escalation.

**FinBERT → Ollama (local LLM) → Keywords** — each tier only fires when the previous one isn't confident enough. When both models run, their agreement or disagreement is surfaced as a signal in the result.

Zero external API costs. All inference runs locally.

---

## Install

```bash
pip install finsentinel

# With FinBERT support (recommended — downloads ~420MB on first run)
pip install "finsentinel[finbert]"
```

Ollama is optional but recommended for ambiguous headlines. Pull any model:
```bash
ollama pull llama3.1
```

---

## Quick start

```python
from finsentinel import NewsAggregator

with NewsAggregator() as agg:
    # Market news with sentiment
    news = agg.get_market_news()

    # Single stock
    stock_news = agg.get_stock_news("RELIANCE")

    # Sector-level sentiment
    sector = agg.get_sector_sentiment("Information Technology")
    print(sector["sentiment"])  # POSITIVE / NEGATIVE / NEUTRAL

    # Classify arbitrary text directly
    result = agg.analyze_text(
        "Reliance beats Q3 profit estimates by 12%, raises dividend"
    )
    print(result)
    # SentimentResult(POSITIVE 0.94 [finbert] ✓ event=NONE)
```

---

## The pipeline

```
Article arrives
    │
    ▼
FinBERT  (50–100ms, CPU, financial-domain fine-tuned)
    │
    ├── confidence ≥ 0.75  ──────────────────────────►  DONE
    │                                                    method = "finbert"
    │
    └── confidence < 0.75  →  escalate to Ollama
                                    │
                                    │  FinBERT hint injected into prompt:
                                    │  "A model classified this as NEGATIVE
                                    │   with 61% confidence. Agree?"
                                    │
                                    ├── Both agree  ──►  DONE
                                    │                    method = "consensus"
                                    │                    confidence boosted +0.10
                                    │                    agreement = True
                                    │
                                    ├── Disagree  ─────►  DONE
                                    │                    method = "ollama"
                                    │                    agreement = False  ← HIGH_UNCERTAINTY
                                    │
                                    └── Ollama unavailable
                                            │
                                            ├── FinBERT low-conf result used
                                            └── Keyword fallback (last resort)
```

The `agreement` field is a first-class output. When two independent models disagree on a headline, that disagreement is informative — the article is genuinely ambiguous, and downstream systems should weight it accordingly.

---

## SentimentResult

```python
@dataclass
class SentimentResult:
    sentiment: "POSITIVE" | "NEGATIVE" | "NEUTRAL"
    confidence: float           # 0.0–1.0
    method: str                 # "finbert" | "ollama" | "consensus" | "keyword"
    agreement: bool             # True = both models agree (or only one ran)
    event_type: str             # EARNINGS_BEAT | REGULATORY_ACTION | M_AND_A | …
    finbert_probs: dict         # {"positive": 0.82, "negative": 0.09, "neutral": 0.09}
    llm_summary: str            # one-sentence factual summary (Ollama only)
    llm_reasoning: str          # one-sentence explanation of the sentiment call
    headline_only: bool         # True when no article body was available
    catalyst: bool              # True = high-impact market-moving event
```

**Event types:**
`EARNINGS_BEAT` · `EARNINGS_MISS` · `REGULATORY_ACTION` · `M_AND_A` ·
`ANALYST_UPGRADE` · `ANALYST_DOWNGRADE` · `FUNDRAISE` · `LEGAL` ·
`PRODUCT_LAUNCH` · `MANAGEMENT_CHANGE` · `MACRO_SPILLOVER` · `NONE`

---

## Batch processing

```python
articles = [
    ("Reliance beats Q3 estimates by 12%", "Net profit rose to ₹21,537 crore..."),
    ("SEBI bans promoter for insider trading", "Regulator imposes 5-year ban..."),
    ("Markets flat ahead of RBI decision", "Nifty 50 opened marginally higher..."),
]

results = agg.analyze_batch(articles)
# FinBERT runs a single batched forward pass over all articles.
# Items below the confidence threshold are individually escalated to Ollama.
```

---

## Sector sentiment pack

```python
pack = agg.get_sector_news_pack(
    sectors=["Information Technology", "Financial Services", "Healthcare"],
    max_per_sector=5,
    include_macro=True,
)

for sector, items in pack.items():
    sentiments = [i.sentiment.sentiment for i in items if i.sentiment]
    pos = sentiments.count("POSITIVE")
    neg = sentiments.count("NEGATIVE")
    print(f"{sector}: {'BULLISH' if pos > neg else 'BEARISH' if neg > pos else 'NEUTRAL'}")
```

---

## Market-agnostic configuration

India (NSE/BSE) is the bundled default. To use finsentinel for another market,
supply your own `MarketConfig`:

```python
from finsentinel.configs import MarketConfig

my_config = MarketConfig(
    name="US",
    rss_feeds={
        "wsj_markets": {
            "url": "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
            "source": "WSJ",
            "category": "market",
        },
    },
    sector_peers={
        "Technology": ["AAPL", "MSFT", "NVDA", "GOOGL", "META"],
        "Financials": ["JPM", "BAC", "GS", "MS", "WFC"],
    },
    sector_keywords={
        "Technology": ["tech sector", "semiconductor", "software"],
        "Financials": ["banking", "fed rate", "interest rate"],
    },
    source_weights={"WSJ": 0.95},
    market_context_markers=["nasdaq", "nyse", "s&p", "dow", "sec", "fed"],
)

with NewsAggregator(config=my_config) as agg:
    news = agg.get_market_news()
```

---

## Examples

| File | What it shows |
|------|---------------|
| `examples/single_stock.py` | Full output for one stock with all sentiment fields |
| `examples/sector_scan.py` | Daily sector briefing with directional bias |
| `examples/batch_screening.py` | Value-investing watchlist screener — detect sentiment shift on beaten-down stocks |

---

## Requirements

| Package | Required for |
|---------|-------------|
| `requests` | RSS + exchange API fetching |
| `beautifulsoup4` | HTML stripping from RSS descriptions |
| `torch` + `transformers` | FinBERT inference (`pip install "finsentinel[finbert]"`) |
| Ollama (running locally) | LLM fallback for ambiguous headlines |

FinBERT and Ollama are both optional — the library degrades gracefully to keyword scoring if neither is available.

---

## License

MIT
