"""
Deterministic scoring. No LLM, no network: given a structured prediction and a
price series, decide whether it came true. Keeping this pure makes it testable
and means the verdict never depends on what a model "thinks" happened.
"""

from datetime import date
from typing import Dict, Optional

import pandas as pd

# Assets we can verify, mapped to Yahoo Finance tickers.
ASSET_TICKERS = {
    "NIFTY50": "^NSEI",
    "SENSEX": "^BSESN",
    "NIFTY_BANK": "^NSEBANK",
    "GOLD": "GC=F",        # USD/oz futures
    "SILVER": "SI=F",
    "USDINR": "USDINR=X",
    "BITCOIN": "BTC-USD",
    "SP500": "^GSPC",
    "NASDAQ": "^IXIC",
    "CRUDE_OIL": "CL=F",
}

# Companies that changed their listed ticker after a creator talked about them.
TICKER_ALIASES = {
    "ZOMATO.NS": "ETERNAL.NS",  # Zomato Ltd renamed Eternal Ltd in 2025
}

# A fall of at least this much from the start of the window counts as a "crash".
CRASH_DRAWDOWN = 0.20

# Misses within this % of the target still earn partial credit (linearly).
PARTIAL_CREDIT_BAND = 0.15


def resolve_ticker(pred: Dict) -> Optional[str]:
    asset = (pred.get("asset") or "").upper()
    if asset == "STOCK":
        t = (pred.get("stock_ticker") or "").strip().upper() or None
        return TICKER_ALIASES.get(t, t)
    return ASSET_TICKERS.get(asset)


def score_prediction(pred: Dict, prices: Optional[pd.Series], made_on: date, today: date) -> Dict:
    """
    pred keys: direction ('up'|'down'|'target_above'|'target_below'|'stays_above'|'stays_below'|'crash'|'no_crash'),
               target_value (float|None), deadline ('YYYY-MM-DD')
    prices:    daily close series indexed by date (tz-naive)
    Returns a dict with status: 'scored' | 'pending' | 'unverifiable'.
    """
    try:
        deadline = date.fromisoformat(str(pred.get("deadline")))
    except ValueError:
        return _unverifiable("No clear deadline in the prediction")

    if deadline <= made_on:
        return _unverifiable("Deadline is before the video was published")
    if deadline > today:
        return {"status": "pending", "score": None, "verdict": "Pending",
                "explanation": f"Deadline {deadline} has not arrived yet"}
    if prices is None or prices.empty:
        return _unverifiable("No market data available for this asset")

    window = prices[(prices.index >= pd.Timestamp(made_on)) & (prices.index <= pd.Timestamp(deadline))]
    if len(window) < 2:
        return _unverifiable("Not enough market data in the prediction window")

    start, end = float(window.iloc[0]), float(window.iloc[-1])
    hi, lo = float(window.max()), float(window.min())
    move = (end - start) / start * 100
    direction = pred.get("direction")
    target = pred.get("target_value")
    facts = {"start_value": round(start, 2), "end_value": round(end, 2),
             "high": round(hi, 2), "low": round(lo, 2), "change_pct": round(move, 2),
             # What "it will go up" would have scored on the same asset and dates.
             "baseline_up_correct": end > start}

    def binary(correct: bool, explanation: str) -> Dict:
        return {"status": "scored", "score": 100 if correct else 0,
                "verdict": "Correct" if correct else "Wrong", "explanation": explanation, **facts}

    if direction in ("up", "down"):
        correct = (end > start) if direction == "up" else (end < start)
        return {"status": "scored", "score": 100 if correct else 0,
                "verdict": "Correct" if correct else "Wrong",
                "explanation": f"Called {direction}; moved {move:+.1f}% "
                               f"({start:,.2f} → {end:,.2f}) by {deadline}", **facts}

    if direction in ("stays_above", "stays_below") and target:
        target = float(target)
        if direction == "stays_above":
            return binary(lo >= target, f"Said it would stay above {target:,.2f}; lowest point was {lo:,.2f} "
                                        f"(started at {start:,.2f}) before {deadline}")
        return binary(hi <= target, f"Said it would stay below {target:,.2f}; highest point was {hi:,.2f} "
                                    f"(started at {start:,.2f}) before {deadline}")

    if direction in ("crash", "no_crash"):
        drawdown = (start - lo) / start
        crashed = drawdown >= CRASH_DRAWDOWN
        correct = crashed if direction == "crash" else not crashed
        what = "a crash" if direction == "crash" else "no crash"
        return binary(correct, f"Called {what} (a fall of {CRASH_DRAWDOWN:.0%}+); worst fall was "
                               f"{drawdown:.1%} ({start:,.2f} → low of {lo:,.2f}) by {deadline}")

    if direction in ("target_above", "target_below") and target:
        target = float(target)
        if direction == "target_above":
            best, hit = hi, hi >= target
        else:
            best, hit = lo, lo <= target
        if hit:
            score, verdict = 100, "Hit target"
        else:
            miss = abs(target - best) / target
            score = max(0, round(100 * (1 - miss / PARTIAL_CREDIT_BAND)))
            verdict = "Near miss" if score > 0 else "Missed target"
        return {"status": "scored", "score": score, "verdict": verdict,
                "explanation": f"Target {target:,.2f}; best reached {best:,.2f} "
                               f"before {deadline} (closed at {end:,.2f})", **facts}

    return _unverifiable("Prediction is not specific enough to score")


def _unverifiable(reason: str) -> Dict:
    return {"status": "unverifiable", "score": None, "verdict": "Unverifiable", "explanation": reason}


def aggregate(scored_items, min_resolved: int = 3) -> Dict:
    """Average only resolved predictions; refuse to rank on tiny samples."""
    scored = [p["score"] for p in scored_items if p["score"]["status"] == "scored"]
    scores = [s["score"] for s in scored]
    baseline = [100 if s.get("baseline_up_correct") else 0 for s in scored]
    statuses = [p["score"]["status"] for p in scored_items]
    avg = round(sum(scores) / len(scores), 1) if scores else None
    base = round(sum(baseline) / len(baseline), 1) if baseline else None
    return {
        "average_score": avg,
        "baseline_score": base,
        "edge": round(avg - base, 1) if scores else None,
        "resolved": len(scores),
        "pending": statuses.count("pending"),
        "unverifiable": statuses.count("unverifiable"),
        "ranked": len(scores) >= min_resolved,
    }
