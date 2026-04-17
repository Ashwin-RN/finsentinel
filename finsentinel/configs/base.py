from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class MarketConfig:
    """
    All market-specific configuration in one place.

    Extend this to support any market. See configs/india.py for a
    fully worked example.
    """

    name: str

    # RSS feeds: feed_id -> {url, source, category}
    rss_feeds: Dict[str, Dict] = field(default_factory=dict)

    # Sector peer groups: sector_name -> [symbol, …]
    sector_peers: Dict[str, List[str]] = field(default_factory=dict)

    # Sector keyword lists for relevance matching: sector_name -> [keyword, …]
    sector_keywords: Dict[str, List[str]] = field(default_factory=dict)

    # Symbol -> human-readable company name (used in search queries)
    company_names: Dict[str, str] = field(default_factory=dict)

    # Source reliability weights (0.0–1.0)
    source_weights: Dict[str, float] = field(default_factory=lambda: {
        "Web Search": 0.5,
        "Google News": 0.75,
    })

    # Keywords that flag a high-impact market event
    catalyst_keywords: List[str] = field(default_factory=lambda: [
        "earnings", "results", "merger", "acquisition", "contract",
        "order", "partnership", "approval", "dividend", "upgrade",
        "downgrade", "rights issue", "ipo", "stake sale", "delisting",
        "board meeting", "buyback",
    ])

    # Strings that confirm the article is relevant to THIS market
    # (guards against foreign stories contaminating local signals)
    market_context_markers: List[str] = field(default_factory=list)

    # Whether to attempt exchange announcement API calls
    has_exchange_api: bool = False

    # Ollama config (model-level, not market-specific — kept here for convenience)
    ollama_url: str = "http://localhost:11434/api/generate"
    ollama_model: str = "llama3.1:latest"
    ollama_timeout: int = 15

    # FinBERT confidence threshold — below this, escalate to Ollama
    finbert_threshold: float = 0.75

    # TTL for the in-memory cache (minutes)
    cache_ttl_minutes: int = 15

    # Request rate limiting
    request_delay_seconds: float = 0.5
    max_retries: int = 2

    def get_company_name(self, symbol: str) -> Optional[str]:
        return self.company_names.get(symbol.upper())

    def get_sector_for_symbol(self, symbol: str) -> Optional[str]:
        symbol = symbol.upper()
        for sector, peers in self.sector_peers.items():
            if symbol in [p.upper() for p in peers]:
                return sector
        return None
