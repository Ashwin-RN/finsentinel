"""
Example: sector-level sentiment pack for a daily market briefing.
"""

from finsentinel import NewsAggregator

FOCUS_SECTORS = [
    "Information Technology",
    "Financial Services",
    "Automobile and Auto Components",
    "Healthcare",
]

with NewsAggregator() as agg:
    pack = agg.get_sector_news_pack(FOCUS_SECTORS, max_per_sector=3)

    for sector, items in pack.items():
        sentiments = [i.sentiment.sentiment for i in items if i.sentiment]
        pos = sentiments.count("POSITIVE")
        neg = sentiments.count("NEGATIVE")
        bias = "BULLISH" if pos > neg else ("BEARISH" if neg > pos else "NEUTRAL")
        print(f"\n{'='*50}")
        print(f"{sector} → {bias} ({pos}↑ {neg}↓ from {len(sentiments)} articles)")
        for item in items[:2]:
            s = item.sentiment
            tag = f"[{s.sentiment} {s.confidence:.0%}]" if s else ""
            print(f"  {tag} {item.title[:80]}")
