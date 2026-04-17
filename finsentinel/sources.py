"""
News fetching: RSS feeds, exchange announcements (NSE/BSE), deduplication,
freshness scoring, and ranking. No sentiment logic here.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import requests
from bs4 import BeautifulSoup

from .configs.base import MarketConfig
from .models import NewsItem

logger = logging.getLogger(__name__)

_JUNK_DOMAINS = {
    "answers.com", "quora.com", "reddit.com", "wikipedia.org",
    "facebook.com", "twitter.com", "youtube.com", "instagram.com",
    "linkedin.com", "stackoverflow.com", "roblox.com",
}

_GENERIC_TOKENS = {"NIFTY", "BSE", "NSE", "INDEX", "INDIA"}

_MACRO_KEYWORDS = [
    "us futures", "fed", "rates", "inflation", "treasury", "bond yield",
    "dollar index", "usd", "crude", "oil", "vix", "geopolitical",
    "global markets", "asia markets",
]


class NewsFetcher:
    """
    Fetches and pre-processes news for a given market configuration.
    Returns raw NewsItem objects — sentiment is applied by the aggregator.
    """

    def __init__(self, config: MarketConfig):
        self.config = config
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        })

    def close(self):
        self._session.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ------------------------------------------------------------------
    # RSS
    # ------------------------------------------------------------------

    def fetch_rss_feeds(
        self, category_filter: Optional[List[str]] = None
    ) -> List[NewsItem]:
        items: List[NewsItem] = []
        for feed_id, cfg in self.config.rss_feeds.items():
            if category_filter and cfg.get("category") not in category_filter:
                continue
            items.extend(self._fetch_single_feed(cfg["url"], cfg["source"]))
            time.sleep(self.config.request_delay_seconds)
        return items

    def _fetch_single_feed(self, url: str, source: str) -> List[NewsItem]:
        try:
            resp = self._session.get(url, timeout=10)
            if resp.status_code != 200:
                logger.warning(f"RSS {source} → {resp.status_code}")
                return []
            return self._parse_rss(resp.content, source)
        except ET.ParseError as e:
            logger.warning(f"RSS parse error ({source}): {e}")
        except Exception as e:
            logger.warning(f"RSS fetch failed ({source}): {e}")
        return []

    def _parse_rss(self, content: bytes, source: str) -> List[NewsItem]:
        items: List[NewsItem] = []
        try:
            root = ET.fromstring(content)
            for el in root.findall(".//item")[:10]:
                title = (el.findtext("title") or "").strip()
                if not title:
                    continue
                desc_el = el.find("description")
                snippet = ""
                if desc_el is not None and desc_el.text:
                    snippet = BeautifulSoup(desc_el.text, "html.parser").get_text()[:500]
                items.append(NewsItem(
                    title=title,
                    snippet=snippet.strip(),
                    source=source,
                    url=(el.findtext("link") or "").strip(),
                    published=self._parse_date(el.findtext("pubDate") or ""),
                    source_weight=self.config.source_weights.get(source, 0.75),
                ))
        except Exception as e:
            logger.debug(f"RSS parse error: {e}")
        return items

    # ------------------------------------------------------------------
    # Google News RSS (targeted queries)
    # ------------------------------------------------------------------

    def fetch_google_news(
        self, query: str, max_items: int = 5
    ) -> List[NewsItem]:
        encoded = query.replace(" ", "+")
        url = f"https://news.google.com/rss/search?q={encoded}"
        items = self._fetch_single_feed(url, "Google News")
        return items[:max_items]

    # ------------------------------------------------------------------
    # NSE exchange announcements (India-only)
    # ------------------------------------------------------------------

    def fetch_exchange_announcements(self) -> List[NewsItem]:
        if not self.config.has_exchange_api:
            return []
        items: List[NewsItem] = []
        items.extend(self._fetch_nse_announcements())
        items.extend(self._fetch_bse_announcements())
        return items

    def fetch_exchange_announcements_for_symbol(
        self, symbol: str
    ) -> List[NewsItem]:
        if not self.config.has_exchange_api:
            return []
        return self._fetch_nse_company_announcements(symbol)

    def _fetch_nse_announcements(self) -> List[NewsItem]:
        url = "https://www.nseindia.com/api/corporate-announcements?index=equities"
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json",
            "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-announcements",
        }
        try:
            resp = self._session.get(url, headers=headers, timeout=10)
            if resp.status_code == 200:
                return [
                    NewsItem(
                        title=item.get("desc", item.get("subject", "")),
                        snippet=item.get("attchmntText", "")[:500],
                        source="NSE",
                        symbol=item.get("symbol", ""),
                        url="https://www.nseindia.com/companies-listing/corporate-filings-announcements",
                        published=item.get("an_dt", datetime.now().strftime("%Y-%m-%d")),
                        source_weight=1.0,
                    )
                    for item in resp.json()[:20]
                ]
        except Exception as e:
            logger.warning(f"NSE announcements failed: {e}")
        return []

    def _fetch_nse_company_announcements(self, symbol: str) -> List[NewsItem]:
        url = f"https://www.nseindia.com/api/corporate-announcements?index=equities&symbol={symbol}"
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json",
            "Referer": "https://www.nseindia.com/",
        }
        try:
            resp = self._session.get(url, headers=headers, timeout=10)
            if resp.status_code == 200:
                return [
                    NewsItem(
                        title=item.get("desc", ""),
                        snippet=item.get("attchmntText", "")[:500],
                        source="NSE",
                        symbol=symbol,
                        url="",
                        published=item.get("an_dt", ""),
                        source_weight=1.0,
                    )
                    for item in resp.json()[:10]
                ]
        except Exception as e:
            logger.warning(f"NSE company announcements failed ({symbol}): {e}")
        return []

    def _fetch_bse_announcements(self) -> List[NewsItem]:
        try:
            url = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w?pageno=1&strCat=-1&strPrevDate=&strScrip=&strSearch=&strToDate=&strType=C&subcategory=-1"
            resp = self._session.get(url, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                return [
                    NewsItem(
                        title=item.get("HEADLINE", ""),
                        snippet=item.get("ATTACHMENTNAME", ""),
                        source="BSE",
                        symbol=item.get("SCRIP_CD", ""),
                        url=f"https://www.bseindia.com/xml-data/corpfiling/AttachLive/{item.get('ATTACHMENTNAME', '')}",
                        published=item.get("NEWS_DT", ""),
                        source_weight=1.0,
                    )
                    for item in data.get("Table", [])[:20]
                    if item.get("HEADLINE")
                ]
        except Exception as e:
            logger.warning(f"BSE announcements failed: {e}")
        return []

    # ------------------------------------------------------------------
    # Deduplication, validation, ranking
    # ------------------------------------------------------------------

    def deduplicate(self, items: List[NewsItem]) -> List[NewsItem]:
        seen: set = set()
        out: List[NewsItem] = []
        for item in items:
            key = re.sub(r"[^\w\s]", "", item.title.lower())[:50]
            if key not in seen and len(key) > 10:
                seen.add(key)
                out.append(item)
        return out

    def filter_valid(
        self, items: List[NewsItem], symbol: Optional[str] = None
    ) -> List[NewsItem]:
        return [i for i in items if self._is_valid(i, symbol)]

    def rank(self, items: List[NewsItem]) -> List[NewsItem]:
        for item in items:
            freshness, hours_old = self._freshness(item.published)
            item.freshness = freshness
            item.hours_old = round(hours_old, 1)

        def _score(item: NewsItem) -> float:
            freshness_score = {"OVERNIGHT": 100, "RECENT": 60, "OLDER": 10, "UNKNOWN": 5}.get(
                item.freshness or "UNKNOWN", 5
            )
            source_score = item.source_weight * 30
            hours_penalty = min(item.hours_old or 0, 72) * 0.3
            return freshness_score + source_score - hours_penalty

        return sorted(items, key=_score, reverse=True)

    def is_catalyst(self, item: NewsItem) -> bool:
        text = f"{item.title} {item.snippet}".lower()
        if not any(kw in text for kw in self.config.catalyst_keywords):
            return False
        if item.source in ("NSE", "BSE"):
            return True
        return any(m in text for m in self.config.market_context_markers)

    def is_macro_relevant(self, item: NewsItem) -> bool:
        text = f"{item.title} {item.snippet}".lower()
        return any(k in text for k in _MACRO_KEYWORDS)

    def is_relevant_to_sector(self, item: NewsItem, sector: str) -> bool:
        text = f"{item.title} {item.snippet}".upper()
        text_lower = text.lower()

        # Peer symbol match
        for sym in self.config.sector_peers.get(sector, []):
            if sym.upper() in text:
                return True

        # Sector keyword match
        kws = self.config.sector_keywords.get(sector, [])
        if any(kw.lower() in text_lower for kw in kws):
            return True

        # Token match (skip generic index names)
        tokens = [
            t for t in re.split(r"\W+", sector.upper())
            if t and t not in _GENERIC_TOKENS
        ]
        return bool(tokens) and any(tok in text for tok in tokens)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _is_valid(self, item: NewsItem, symbol: Optional[str]) -> bool:
        title = item.title.strip()
        url = item.url.lower()
        snippet = item.snippet.strip()

        if len(title) < 15 or len(snippet) < 30:
            return False

        junk_patterns = [
            r"Login|Sign In|Register|My Account",
            r"Online Banking|Mobile Banking",
            r"^Home - .+ Internet Banking",
        ]
        if any(re.search(p, title, re.IGNORECASE) for p in junk_patterns):
            return False

        if any(d in url for d in _JUNK_DOMAINS):
            return False

        if url and re.match(r"https?://[^/]+/?$", url):
            return False

        if symbol:
            company = self.config.get_company_name(symbol) or ""
            text = f"{title} {snippet}".upper()
            trusted = {"NSE", "BSE", "MoneyControl", "Economic Times", "LiveMint",
                       "Business Standard", "NDTV Profit"}
            if item.source not in trusted:
                if symbol.upper() not in text and company.upper() not in text:
                    return False

        return True

    def _parse_date(self, date_str: str) -> str:
        if not date_str:
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        IST = timezone(timedelta(hours=5, minutes=30))
        formats = [
            ("%a, %d %b %Y %H:%M:%S %z", True),
            ("%a, %d %b %Y %H:%M:%S GMT", False),
            ("%Y-%m-%dT%H:%M:%S%z", True),
            ("%Y-%m-%dT%H:%M:%SZ", False),
            ("%Y-%m-%d %H:%M:%S", None),
        ]
        for fmt, has_tz in formats:
            try:
                dt = datetime.strptime(date_str.strip(), fmt)
                if has_tz is True:
                    dt = dt.astimezone(IST)
                elif has_tz is False:
                    dt = dt.replace(tzinfo=timezone.utc).astimezone(IST)
                return dt.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _freshness(self, published: str) -> tuple[str, float]:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d-%b-%Y %H:%M:%S", "%Y-%m-%d"):
            try:
                pub = datetime.strptime(published[:len(fmt)], fmt)
                break
            except Exception:
                continue
        else:
            return "UNKNOWN", 999.0

        now = datetime.now()
        hours_old = (now - pub).total_seconds() / 3600
        today_close = now.replace(hour=15, minute=30, second=0, microsecond=0)
        last_close = today_close if now >= today_close else today_close - timedelta(days=1)

        if pub >= last_close:
            return "OVERNIGHT", hours_old
        elif hours_old <= 72:
            return "RECENT", hours_old
        return "OLDER", hours_old
