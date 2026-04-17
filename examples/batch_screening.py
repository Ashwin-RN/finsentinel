"""
Example: batch sentiment screening for a value-investing watchlist.

This mirrors the Fallen Angel use case — screen a list of beaten-down stocks
for sentiment shift signals that might indicate a cyclical recovery is beginning.

The key signal to watch: stocks moving from NEGATIVE/NEUTRAL to POSITIVE
with high confidence AND agreement=True are worth investigating further.
"""

from finsentinel import NewsAggregator

WATCHLIST = [
    "BRIGADE", "ANANTRAJ", "IRCON", "KEC", "NBCC",   # Construction / EPC
    "COFORGE", "KFINTECH",                             # IT services
    "ATGL",                                            # Gas distribution
]

with NewsAggregator() as agg:
    print("Batch screening watchlist for sentiment signals...\n")
    results = []

    for symbol in WATCHLIST:
        news = agg.get_stock_news(symbol, max_results=3)
        if not news:
            results.append((symbol, "NO_DATA", 0.0, False, "NONE"))
            continue

        # Use highest-confidence result
        scored = [
            (i.sentiment.confidence, i)
            for i in news if i.sentiment
        ]
        if not scored:
            continue

        _, top = max(scored, key=lambda x: x[0])
        s = top.sentiment
        results.append((
            symbol,
            s.sentiment,
            s.confidence,
            s.agreement,
            s.event_type,
        ))

    # Sort: positive + high confidence first
    results.sort(key=lambda x: (x[1] == "POSITIVE", x[2]), reverse=True)

    print(f"{'Symbol':<14} {'Sentiment':<12} {'Conf':>6} {'Agree':>7} {'Event'}")
    print("-" * 60)
    for symbol, sentiment, conf, agree, event in results:
        agr = "✓" if agree else "~"
        print(f"{symbol:<14} {sentiment:<12} {conf:>5.0%} {agr:>7}   {event}")

    print("\n--- HIGH CONVICTION SIGNALS ---")
    signals = [r for r in results if r[1] == "POSITIVE" and r[2] >= 0.75 and r[3]]
    if signals:
        for r in signals:
            print(f"  {r[0]}: {r[4]}")
    else:
        print("  None at this threshold.")
