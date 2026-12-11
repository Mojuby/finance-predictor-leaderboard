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

# Misses within this % of the target still earn partial credit (linearly).
PARTIAL_CREDIT_BAND = 0.15


def resolve_ticker(pred: Dict) -> Optional[str]:
    asset = (pred.get("asset") or "").upper()
    if asset == "STOCK":
        return (pred.get("stock_ticker") or "").strip() or None
    return ASSET_TICKERS.get(asset)


def score_prediction(pred: Dict, prices: Optional[pd.Series], made_on: date, today: date) -> Dict:
    """
    pred keys: direction ('up'|'down'|'target_above'|'target_below'),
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
             "high": round(hi, 2), "low": round(lo, 2), "change_pct": round(move, 2)}

    if direction in ("up", "down"):
        correct = (end > start) if direction == "up" else (end < start)
        return {"status": "scored", "score": 100 if correct else 0,
                "verdict": "Correct" if correct else "Wrong",
                "explanation": f"Called {direction}; moved {move:+.1f}% "
                               f"({start:,.2f} → {end:,.2f}) by {deadline}", **facts}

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
    scores = [p["score"]["score"] for p in scored_items if p["score"]["status"] == "scored"]
    statuses = [p["score"]["status"] for p in scored_items]
    return {
        "average_score": round(sum(scores) / len(scores), 1) if scores else None,
        "resolved": len(scores),
        "pending": statuses.count("pending"),
        "unverifiable": statuses.count("unverifiable"),
        "ranked": len(scores) >= min_resolved,
    }
