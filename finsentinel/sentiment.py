"""
Confidence-gated sentiment pipeline: FinBERT → Ollama → Keywords.

Flow
----
1. FinBERT (50–100ms, CPU):  confidence ≥ threshold  →  return immediately
2. Ollama LLM:               called only for ambiguous items; receives FinBERT
                             hint so the two models can agree/disagree explicitly
3. Keyword fallback:         emergency path when all AI is unavailable

When both models run, agreement boosts confidence by 0.10 and sets
result.agreement = True. Disagreement is surfaced as HIGH_UNCERTAINTY via
result.agreement = False — this signal itself carries information.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Tuple

import requests

from .models import EventType, Method, Sentiment, SentimentResult

logger = logging.getLogger(__name__)

_BULLISH_KEYWORDS = [
    "earnings beat", "profit surge", "buyback", "contract win", "expansion",
    "acquisition", "upgrade", "dividend", "record high", "outperform",
    "bullish", "rally", "surge", "breakout", "all-time high", "strong results",
    "beat estimates", "positive guidance", "raised target", "buy rating",
    "accumulate", "overweight", "growth", "wins contract", "bags order",
    "secures deal", "awarded", "jumps", "soars", "rockets", "gains",
    "climbs", "rises", "breakthrough", "approved", "cleared", "launches",
    "partnership", "investment", "stake buy",
]

_BEARISH_KEYWORDS = [
    "downgrade", "loss", "investigation", "fraud", "lawsuit", "recall",
    "regulatory action", "debt", "default", "sell rating", "underperform",
    "bearish", "crash", "plunge", "warning", "miss", "weak results",
    "cut target", "negative", "underweight", "reduce", "decline", "slump",
    "dropped", "removed", "loses", "lost contract", "struggles", "falls",
    "tumbles", "sinks", "tanks", "dips", "slides", "disappoints", "fails",
    "rejected", "cancelled", "delayed", "exits", "pulls out", "scrapped",
]

_VALID_EVENT_TYPES = {
    "EARNINGS_BEAT", "EARNINGS_MISS", "REGULATORY_ACTION", "M_AND_A",
    "ANALYST_UPGRADE", "ANALYST_DOWNGRADE", "FUNDRAISE", "LEGAL",
    "PRODUCT_LAUNCH", "MANAGEMENT_CHANGE", "MACRO_SPILLOVER", "NONE",
}

_OLLAMA_PROMPT_TEMPLATE = """You are a financial news sentiment classifier for equity markets.

EXAMPLES:
Title: "Reliance beats Q3 profit estimates by 12%, raises dividend"
SENTIMENT: POSITIVE | CONFIDENCE: 0.92 | EVENT_TYPE: EARNINGS_BEAT
SUMMARY: Reliance reported strong quarterly results above estimates.
REASONING: Profit beat and dividend increase are clear positive catalysts.

Title: "SEBI bans promoter of XYZ Corp for insider trading"
SENTIMENT: NEGATIVE | CONFIDENCE: 0.95 | EVENT_TYPE: REGULATORY_ACTION
SUMMARY: Regulator has taken enforcement action against the company promoter.
REASONING: Insider trading ban is a severe negative event affecting credibility.

Title: "Markets open flat ahead of RBI policy decision"
SENTIMENT: NEUTRAL | CONFIDENCE: 0.80 | EVENT_TYPE: NONE
SUMMARY: Markets are in a wait-and-see mode before a central bank announcement.
REASONING: No directional catalyst present — outcome-dependent.

NOW ANALYZE THIS:
Title: {title}
Content: {snippet}
{finbert_hint}

RULES:
- If NOT a financial news article (homepage, FAQ, unrelated), respond: SENTIMENT: NOT_NEWS
- EVENT_TYPE must be one of: EARNINGS_BEAT, EARNINGS_MISS, REGULATORY_ACTION, M_AND_A,
  ANALYST_UPGRADE, ANALYST_DOWNGRADE, FUNDRAISE, LEGAL, PRODUCT_LAUNCH,
  MANAGEMENT_CHANGE, MACRO_SPILLOVER, NONE
- CONFIDENCE between 0.50 and 0.99
- SUMMARY: one sentence, factual
- REASONING: one sentence, explains the sentiment call

RESPOND IN EXACTLY THIS FORMAT:
SENTIMENT: [POSITIVE/NEGATIVE/NEUTRAL]
CONFIDENCE: [0.00-1.00]
EVENT_TYPE: [type]
SUMMARY: [one sentence]
REASONING: [one sentence]"""


class SentimentPipeline:
    """
    Three-tier sentiment pipeline: FinBERT → Ollama → Keywords.

    Parameters
    ----------
    ollama_url      : Ollama API base URL
    ollama_model    : Model name (must be pulled in Ollama)
    ollama_timeout  : Seconds to wait for Ollama response
    finbert_threshold : Confidence cutoff for FinBERT fast-path (default 0.75)
    """

    def __init__(
        self,
        ollama_url: str = "http://localhost:11434/api/generate",
        ollama_model: str = "llama3.1:latest",
        ollama_timeout: int = 15,
        finbert_threshold: float = 0.75,
    ):
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        self.ollama_timeout = ollama_timeout
        self.finbert_threshold = finbert_threshold

        self._finbert_tokenizer = None
        self._finbert_model = None
        self._finbert_loaded = False
        self._finbert_failed = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, title: str, snippet: str = "") -> SentimentResult:
        """Classify a single article. Returns a fully populated SentimentResult."""
        return self._run(title, snippet)

    def analyze_batch(
        self, articles: List[Tuple[str, str]]
    ) -> List[SentimentResult]:
        """
        Classify a list of (title, snippet) pairs efficiently.

        FinBERT runs a single batched forward pass over all articles.
        Items that don't clear the confidence threshold are individually
        escalated to Ollama.
        """
        if not articles:
            return []

        if not self._load_finbert():
            return [self._run(t, s) for t, s in articles]

        try:
            import torch

            texts = [f"{t}. {s}".strip()[:512] for t, s in articles]
            inputs = self._finbert_tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            with torch.no_grad():
                outputs = self._finbert_model(**inputs)
                all_probs = torch.nn.functional.softmax(
                    outputs.logits, dim=-1
                ).tolist()

            results = []
            for (title, snippet), probs in zip(articles, all_probs):
                finbert_result = self._probs_to_dict(probs)
                if finbert_result["confidence"] >= self.finbert_threshold:
                    results.append(
                        SentimentResult(
                            sentiment=finbert_result["sentiment"],
                            confidence=finbert_result["confidence"],
                            method="finbert",
                            agreement=True,
                            event_type="NONE",
                            finbert_probs=finbert_result["probabilities"],
                            headline_only=not bool(snippet and snippet.strip()),
                        )
                    )
                else:
                    results.append(
                        self._escalate_to_ollama(title, snippet, finbert_result)
                    )
            return results

        except Exception as e:
            logger.warning(f"Batch FinBERT failed ({e}), falling back to serial")
            return [self._run(t, s) for t, s in articles]

    def ollama_available(self) -> bool:
        """Quick health check — does Ollama have the configured model?"""
        try:
            resp = requests.get(
                self.ollama_url.replace("/api/generate", "/api/tags"), timeout=5
            )
            if resp.status_code == 200:
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                base = self.ollama_model.split(":")[0]
                return any(base in m for m in models)
        except Exception:
            pass
        return False

    def finbert_available(self) -> bool:
        return self._load_finbert()

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    def _run(self, title: str, snippet: str) -> SentimentResult:
        headline_only = not bool(snippet and snippet.strip())

        # Tier 1: FinBERT
        finbert_result = self._finbert_score(title, snippet)
        if finbert_result and finbert_result["confidence"] >= self.finbert_threshold:
            return SentimentResult(
                sentiment=finbert_result["sentiment"],
                confidence=finbert_result["confidence"],
                method="finbert",
                agreement=True,
                event_type="NONE",
                finbert_probs=finbert_result["probabilities"],
                headline_only=headline_only,
            )

        # Tier 2: Ollama (with FinBERT hint injected)
        return self._escalate_to_ollama(title, snippet, finbert_result, headline_only)

    def _escalate_to_ollama(
        self,
        title: str,
        snippet: str,
        finbert_result: Optional[dict],
        headline_only: bool = False,
    ) -> SentimentResult:
        finbert_hint = ""
        if finbert_result:
            finbert_hint = (
                f"\nA preliminary model classified this as "
                f"{finbert_result['sentiment']} with "
                f"{finbert_result['confidence']:.0%} confidence. "
                f"Do you agree or disagree? Explain why."
            )

        llm = self._ollama_score(title, snippet, finbert_hint)

        if llm:
            sentiment = llm.get("sentiment", "NEUTRAL")
            if sentiment == "NOT_NEWS":
                return SentimentResult(
                    sentiment="NEUTRAL",
                    confidence=0.0,
                    method="ollama",
                    agreement=True,
                    event_type="NONE",
                    headline_only=headline_only,
                )

            confidence = llm.get("confidence", 0.7)
            agreement = True
            method: Method = "ollama"

            if finbert_result:
                if sentiment == finbert_result["sentiment"]:
                    confidence = min(confidence + 0.10, 1.0)
                    method = "consensus"
                    agreement = True
                else:
                    agreement = False

            return SentimentResult(
                sentiment=sentiment,
                confidence=confidence,
                method=method,
                agreement=agreement,
                event_type=llm.get("event_type", "NONE"),
                finbert_probs=finbert_result["probabilities"] if finbert_result else {},
                llm_summary=llm.get("summary", ""),
                llm_reasoning=llm.get("reasoning", ""),
                headline_only=headline_only,
            )

        # Tier 3: Low-confidence FinBERT result (still beats keywords)
        if finbert_result:
            return SentimentResult(
                sentiment=finbert_result["sentiment"],
                confidence=finbert_result["confidence"],
                method="finbert",
                agreement=True,
                event_type="NONE",
                finbert_probs=finbert_result["probabilities"],
                headline_only=headline_only,
            )

        # Tier 4: Keyword fallback
        return self._keyword_score(title, snippet, headline_only)

    # ------------------------------------------------------------------
    # FinBERT
    # ------------------------------------------------------------------

    def _load_finbert(self) -> bool:
        if self._finbert_loaded or self._finbert_failed:
            return self._finbert_loaded
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            logger.info("Loading FinBERT (first run downloads ~420MB)…")
            self._finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            self._finbert_model = AutoModelForSequenceClassification.from_pretrained(
                "ProsusAI/finbert"
            )
            self._finbert_model.eval()
            self._finbert_loaded = True
            logger.info("FinBERT loaded")
        except Exception as e:
            logger.warning(f"FinBERT unavailable ({e}) — will use Ollama/keywords")
            self._finbert_failed = True
        return self._finbert_loaded

    def _finbert_score(self, title: str, snippet: str) -> Optional[dict]:
        if not self._load_finbert():
            return None
        try:
            import torch

            text = f"{title}. {snippet}".strip()[:512]
            inputs = self._finbert_tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            with torch.no_grad():
                outputs = self._finbert_model(**inputs)
                probs = torch.nn.functional.softmax(
                    outputs.logits, dim=-1
                )[0].tolist()

            return self._probs_to_dict(probs)
        except Exception as e:
            logger.debug(f"FinBERT inference failed: {e}")
            return None

    def _probs_to_dict(self, probs: list) -> dict:
        # FinBERT label order: positive=0, negative=1, neutral=2
        label_map = {0: "POSITIVE", 1: "NEGATIVE", 2: "NEUTRAL"}
        idx = probs.index(max(probs))
        return {
            "sentiment": label_map[idx],
            "confidence": round(probs[idx], 3),
            "probabilities": {
                "positive": round(probs[0], 3),
                "negative": round(probs[1], 3),
                "neutral": round(probs[2], 3),
            },
        }

    # ------------------------------------------------------------------
    # Ollama
    # ------------------------------------------------------------------

    def _ollama_score(
        self, title: str, snippet: str, finbert_hint: str = ""
    ) -> Optional[dict]:
        prompt = _OLLAMA_PROMPT_TEMPLATE.format(
            title=title, snippet=snippet or "(no content)", finbert_hint=finbert_hint
        )
        try:
            resp = requests.post(
                self.ollama_url,
                json={"model": self.ollama_model, "prompt": prompt, "stream": False},
                timeout=self.ollama_timeout,
            )
            if resp.status_code == 200:
                raw = resp.json().get("response", "")
                return self._parse_ollama_response(raw)
        except requests.exceptions.Timeout:
            logger.debug("Ollama timeout — using FinBERT result")
        except requests.exceptions.ConnectionError:
            logger.debug("Ollama not running — using FinBERT result")
        except Exception as e:
            logger.debug(f"Ollama error: {e}")
        return None

    def _parse_ollama_response(self, response: str) -> Optional[dict]:
        try:
            sentiment_m = re.search(
                r"SENTIMENT:\s*\[?(POSITIVE|NEGATIVE|NEUTRAL|NOT_NEWS)\]?",
                response, re.IGNORECASE,
            )
            confidence_m = re.search(
                r"CONFIDENCE:\s*\[?(0\.\d+|1\.0)\]?", response, re.IGNORECASE
            )
            event_m = re.search(
                r"EVENT_TYPE:\s*\[?([A-Z_]+)\]?", response, re.IGNORECASE
            )
            summary_m = re.search(
                r"SUMMARY:\s*\n?(.+?)(?=\n\s*(?:REASONING|SENTIMENT|CONFIDENCE|EVENT_TYPE):|$)",
                response, re.DOTALL | re.IGNORECASE,
            )
            reasoning_m = re.search(
                r"REASONING:\s*\n?(.+?)(?=\n\s*(?:SUMMARY|SENTIMENT|CONFIDENCE|EVENT_TYPE):|$)",
                response, re.DOTALL | re.IGNORECASE,
            )

            if not sentiment_m:
                upper = response.upper()
                if "NOT_NEWS" in upper:
                    sentiment = "NOT_NEWS"
                elif "NEGATIVE" in upper:
                    sentiment = "NEGATIVE"
                elif "POSITIVE" in upper:
                    sentiment = "POSITIVE"
                elif "NEUTRAL" in upper:
                    sentiment = "NEUTRAL"
                else:
                    return None
            else:
                sentiment = sentiment_m.group(1).upper()

            raw_event = (event_m.group(1).upper().strip() if event_m else "NONE")
            event_type = raw_event if raw_event in _VALID_EVENT_TYPES else "NONE"

            return {
                "sentiment": sentiment,
                "confidence": float(confidence_m.group(1)) if confidence_m else 0.7,
                "event_type": event_type,
                "summary": " ".join((summary_m.group(1).strip() if summary_m else "").split()),
                "reasoning": " ".join((reasoning_m.group(1).strip() if reasoning_m else "").split()),
            }
        except Exception as e:
            logger.debug(f"Failed to parse Ollama response: {e}")
            return None

    # ------------------------------------------------------------------
    # Keyword fallback
    # ------------------------------------------------------------------

    def _keyword_score(
        self, title: str, snippet: str, headline_only: bool
    ) -> SentimentResult:
        text = f"{title} {snippet}".lower()
        bullish = sum(1 for k in _BULLISH_KEYWORDS if k in text)
        bearish = sum(1 for k in _BEARISH_KEYWORDS if k in text)

        if bullish > bearish:
            sentiment, confidence = "POSITIVE", 0.55
        elif bearish > bullish:
            sentiment, confidence = "NEGATIVE", 0.55
        else:
            sentiment, confidence = "NEUTRAL", 0.50

        return SentimentResult(
            sentiment=sentiment,
            confidence=confidence,
            method="keyword",
            agreement=True,
            event_type="NONE",
            headline_only=headline_only,
        )
