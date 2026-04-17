"""
NewsAggregator — public interface.

Combines NewsFetcher (sources) + SentimentPipeline (sentiment) with
in-memory caching and sector-level analysis.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from .configs.base import MarketConfig
from .configs.india import IndiaConfig
from .models import NewsItem, SentimentResult
from .sentiment import SentimentPipeline
from .sources import NewsFetcher

logger = logging.getLogger(__name__)


class NewsAggregator:
    """
    Multi-source financial news aggregator with confidence-gated sentiment.

    Parameters
    ----------
    config : MarketConfig
        Market configuration (feeds, sector peers, keywords, etc.).
        Defaults to IndiaConfig (NSE/BSE).

    Examples
    --------
    >>> with NewsAggregator() as agg:
    ...     news = agg.get_market_news()
    ...     stock = agg.get_stock_news("RELIANCE")
    ...     sector = agg.get_sector_sentiment("Information Technology")

    >>> # US market (bring your own config)
    >>> agg = NewsAggregator(config=my_us_config)
    """

    def __init__(self, config: MarketConfig = None):
        self.config = config or IndiaConfig
        self._fetcher = NewsFetcher(self.config)
        self._pipeline = SentimentPipeline(
            ollama_url=self.config.ollama_url,
            ollama_model=self.config.ollama_model,
            ollama_timeout=self.config.ollama_timeout,
            finbert_threshold=self.config.finbert_threshold,
        )
        self._cache: Dict[str, Tuple[datetime, List[NewsItem]]] = {}

    def close(self):
        self._fetcher.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_market_news(self, max_results: int = 10) -> List[NewsItem]:
        """
        Fetch broad market news from all configured RSS sources and exchange
        announcements. Results are deduplicated, freshness-ranked, and
        sentiment-classified.
        """
        cached = self._get_cache("market_news")
        if cached:
            return cached[:max_results]

        items: List[NewsItem] = []
        items.extend(self._fetcher.fetch_rss_feeds())
        if self.config.has_exchange_api:
            items.extend(self._fetcher.fetch_exchange_announcements())
        items = self._fetcher.deduplicate(items)
        items = self._fetcher.filter_valid(items)
        items = self._apply_sentiment_batch(items)
        items = self._fetcher.rank(items)

        self._set_cache("market_news", items)
        logger.info(f"Market news: {len(items)} items")
        return items[:max_results]

    def get_stock_news(self, symbol: str, max_results: int = 5) -> List[NewsItem]:
        """
        Fetch news for a specific stock symbol.
        Uses exchange announcements + RSS matching + Google News.
        """
        symbol = symbol.upper()
        cached = self._get_cache(f"stock_{symbol}")
        if cached:
            return cached[:max_results]

        items: List[NewsItem] = []
        items.extend(self._fetcher.fetch_exchange_announcements_for_symbol(symbol))

        company = self.config.get_company_name(symbol)
        rss = self._fetcher.fetch_rss_feeds()
        for item in rss:
            text = f"{item.title} {item.snippet}".upper()
            if symbol in text or (company and company.upper() in text):
                items.append(item)

        search_name = company or symbol
        for query in [f"{search_name} stock news", f"{search_name} earnings results"]:
            items.extend(self._fetcher.fetch_google_news(query, max_items=3))
            time.sleep(self.config.request_delay_seconds)

        items = self._fetcher.deduplicate(items)
        items = self._fetcher.filter_valid(items, symbol=symbol)
        items = self._apply_sentiment_batch(items)
        for item in items:
            if item.sentiment:
                item.sentiment.catalyst = self._fetcher.is_catalyst(item)
        items = self._fetcher.rank(items)

        self._set_cache(f"stock_{symbol}", items)
        return items[:max_results]

    def get_sector_sentiment(
        self,
        sector: str,
        max_per_sector: int = 5,
        peer_symbols: Optional[List[str]] = None,
    ) -> Dict:
        """
        Returns sector-level sentiment via two strategies:

        1. Explicit sector news (keyword match against market news) — HIGH confidence
        2. Peer-stock inference (majority vote across top constituents) — LOW confidence

        Returns
        -------
        {
            "sector": str,
            "sentiment": "POSITIVE" | "NEGATIVE" | "NEUTRAL",
            "confidence": "HIGH" | "LOW",
            "source": "explicit_sector_news" | "peer_inference" | "no_data",
            "supporting_news": [NewsItem, ...],
            "peer_sentiments": {symbol: sentiment, ...},
        }
        """
        base_news = self.get_market_news(max_results=40)

        explicit = [
            item for item in base_news
            if self._fetcher.is_relevant_to_sector(item, sector)
        ]
        if explicit:
            sentiment = self._majority_sentiment(explicit)
            return {
                "sector": sector,
                "sentiment": sentiment,
                "confidence": "HIGH",
                "source": "explicit_sector_news",
                "supporting_news": explicit[:max_per_sector],
                "peer_sentiments": {},
            }

        peers = peer_symbols or self.config.sector_peers.get(sector, [])[:5]
        if not peers:
            return {
                "sector": sector,
                "sentiment": "NEUTRAL",
                "confidence": "LOW",
                "source": "no_data",
                "supporting_news": [],
                "peer_sentiments": {},
            }

        peer_sentiments: Dict[str, str] = {}
        supporting: List[NewsItem] = []
        for i, sym in enumerate(peers):
            if i > 0:
                time.sleep(self.config.request_delay_seconds)
            try:
                news = self.get_stock_news(sym, max_results=2)
                peer_sentiments[sym] = self._majority_sentiment(news) if news else "NEUTRAL"
                supporting.extend(news[:2])
            except Exception as e:
                logger.warning(f"Peer news failed ({sym}): {e}")
                peer_sentiments[sym] = "NEUTRAL"

        values = list(peer_sentiments.values())
        pos = values.count("POSITIVE")
        neg = values.count("NEGATIVE")
        overall = "POSITIVE" if pos > neg else ("NEGATIVE" if neg > pos else "NEUTRAL")

        return {
            "sector": sector,
            "sentiment": overall,
            "confidence": "LOW",
            "source": "peer_inference",
            "supporting_news": supporting[:8],
            "peer_sentiments": peer_sentiments,
        }

    def get_sector_news_pack(
        self,
        sectors: List[str],
        max_per_sector: int = 5,
        include_macro: bool = True,
    ) -> Dict[str, List[NewsItem]]:
        """
        Build a sector-keyed news pack. Useful for daily briefings.
        Cross-sector duplicates are suppressed.
        """
        base_news = self.get_market_news(max_results=50)
        seen_urls: set = set()
        pack: Dict[str, List[NewsItem]] = {}

        for sector in sectors:
            items = [
                i for i in base_news
                if self._fetcher.is_relevant_to_sector(i, sector)
                and (not i.url or i.url not in seen_urls)
            ]
            items = self._fetcher.rank(items)[:max_per_sector]
            pack[sector] = items
            for item in items:
                if item.url:
                    seen_urls.add(item.url)

        if include_macro:
            macro = [
                i for i in base_news
                if self._fetcher.is_macro_relevant(i)
                and (not i.url or i.url not in seen_urls)
            ]
            pack["Macro"] = self._fetcher.rank(macro)[:max_per_sector]

        return pack

    def analyze_text(self, title: str, snippet: str = "") -> SentimentResult:
        """
        Directly classify arbitrary text without fetching news.
        Useful for classifying your own content.
        """
        return self._pipeline.analyze(title, snippet)

    def analyze_batch(
        self, articles: List[Tuple[str, str]]
    ) -> List[SentimentResult]:
        """
        Batch classify (title, snippet) pairs.
        FinBERT runs a single forward pass over all items.
        """
        return self._pipeline.analyze_batch(articles)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_sentiment_batch(self, items: List[NewsItem]) -> List[NewsItem]:
        pairs = [(i.title, i.snippet) for i in items]
        results = self._pipeline.analyze_batch(pairs)
        for item, result in zip(items, results):
            item.sentiment = result
        return items

    def _majority_sentiment(self, items: List[NewsItem]) -> str:
        sentiments = [
            i.sentiment.sentiment for i in items if i.sentiment
        ]
        if not sentiments:
            return "NEUTRAL"
        pos = sentiments.count("POSITIVE")
        neg = sentiments.count("NEGATIVE")
        return "POSITIVE" if pos > neg else ("NEGATIVE" if neg > pos else "NEUTRAL")

    def _get_cache(self, key: str) -> Optional[List[NewsItem]]:
        if key in self._cache:
            ts, data = self._cache[key]
            if datetime.now() - ts < timedelta(minutes=self.config.cache_ttl_minutes):
                return data
        return None

    def _set_cache(self, key: str, data: List[NewsItem]):
        self._cache[key] = (datetime.now(), data)
