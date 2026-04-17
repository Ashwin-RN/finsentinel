"""
finsentinel — confidence-gated financial news sentiment pipeline.

    from finsentinel import NewsAggregator, SentimentResult
    from finsentinel.configs import IndiaConfig

    with NewsAggregator() as agg:
        news = agg.get_market_news()
        result = agg.analyze_text("Reliance beats Q3 profit estimates by 12%")
        print(result)  # SentimentResult(POSITIVE 0.94 [finbert] ✓ event=NONE)
"""

from .aggregator import NewsAggregator
from .configs import IndiaConfig, MarketConfig
from .models import NewsItem, SentimentResult
from .sentiment import SentimentPipeline

__all__ = [
    "NewsAggregator",
    "SentimentPipeline",
    "SentimentResult",
    "NewsItem",
    "MarketConfig",
    "IndiaConfig",
]

__version__ = "0.1.0"
