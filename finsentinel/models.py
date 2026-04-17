from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Literal, Dict

Sentiment = Literal["POSITIVE", "NEGATIVE", "NEUTRAL"]

EventType = Literal[
    "EARNINGS_BEAT",
    "EARNINGS_MISS",
    "REGULATORY_ACTION",
    "M_AND_A",
    "ANALYST_UPGRADE",
    "ANALYST_DOWNGRADE",
    "FUNDRAISE",
    "LEGAL",
    "PRODUCT_LAUNCH",
    "MANAGEMENT_CHANGE",
    "MACRO_SPILLOVER",
    "NONE",
]

Method = Literal["finbert", "ollama", "consensus", "keyword"]


@dataclass
class SentimentResult:
    """
    Rich sentiment output from the confidence-gated pipeline.

    Fields
    ------
    sentiment       : POSITIVE / NEGATIVE / NEUTRAL
    confidence      : 0.0–1.0. Boosted when FinBERT and LLM agree.
    method          : which classifier(s) produced this result
    agreement       : True when both models available and agree; signals conviction
    event_type      : what drove the sentiment (EARNINGS_BEAT, REGULATORY_ACTION, …)
    finbert_probs   : raw softmax scores from FinBERT {"positive", "negative", "neutral"}
    llm_summary     : one-sentence LLM summary of the article
    llm_reasoning   : one-sentence LLM explanation of the sentiment call
    headline_only   : True when no snippet was available (lower reliability)
    catalyst        : True when article is a high-impact market-moving event
    """

    sentiment: Sentiment
    confidence: float
    method: Method
    agreement: bool
    event_type: str
    finbert_probs: Dict[str, float] = field(default_factory=dict)
    llm_summary: str = ""
    llm_reasoning: str = ""
    headline_only: bool = False
    catalyst: bool = False

    def __repr__(self) -> str:
        agr = "✓" if self.agreement else "~"
        return (
            f"SentimentResult({self.sentiment} {self.confidence:.2f} "
            f"[{self.method}] {agr} event={self.event_type})"
        )


@dataclass
class NewsItem:
    """A single news article with optional sentiment attached."""

    title: str
    snippet: str
    source: str
    url: str
    published: str
    symbol: Optional[str] = None
    sector: Optional[str] = None
    freshness: Optional[str] = None
    hours_old: Optional[float] = None
    source_weight: float = 0.75
    sentiment: Optional[SentimentResult] = None

    def to_dict(self) -> dict:
        d = {
            "title": self.title,
            "snippet": self.snippet,
            "source": self.source,
            "url": self.url,
            "published": self.published,
            "symbol": self.symbol,
            "sector": self.sector,
            "freshness": self.freshness,
            "hours_old": self.hours_old,
            "source_weight": self.source_weight,
        }
        if self.sentiment:
            d.update(
                {
                    "sentiment": self.sentiment.sentiment,
                    "confidence": self.sentiment.confidence,
                    "method": self.sentiment.method,
                    "agreement": self.sentiment.agreement,
                    "event_type": self.sentiment.event_type,
                    "finbert_probs": self.sentiment.finbert_probs,
                    "llm_summary": self.sentiment.llm_summary,
                    "llm_reasoning": self.sentiment.llm_reasoning,
                    "headline_only": self.sentiment.headline_only,
                    "catalyst": self.sentiment.catalyst,
                }
            )
        return d
