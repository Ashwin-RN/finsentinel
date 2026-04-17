"""
Example: fetch and classify news for a single stock.
Works with any market — swap IndiaConfig for your own MarketConfig.
"""

from finsentinel import NewsAggregator

with NewsAggregator() as agg:
    news = agg.get_stock_news("RELIANCE", max_results=5)

    for item in news:
        s = item.sentiment
        if s is None:
            continue
        print(f"\n{item.title}")
        print(f"  Source    : {item.source} ({item.freshness})")
        print(f"  Sentiment : {s.sentiment} ({s.confidence:.0%}) [{s.method}]")
        print(f"  Agreement : {'✓' if s.agreement else '⚠ UNCERTAIN'}")
        print(f"  Event     : {s.event_type}")
        if s.llm_summary:
            print(f"  Summary   : {s.llm_summary}")
        if s.catalyst:
            print(f"  *** CATALYST FLAGGED ***")
