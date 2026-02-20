"""
Scenario Configuration — Sales Rep Demo

This module defines the demo data, local tool functions, and tool definitions
used by the agent. To adapt the lab to your own domain:

1. Replace sales_data.csv with your dataset
2. Replace the tool functions with your own logic
3. Update TOOL_DEFINITIONS to describe your new tools
4. Update DEEP_ANALYSIS_CONTEXT_BUILDER to format context for the reasoning model

The agent code (sales_rep_agent.py) imports everything from here and requires no changes.

Tool design follows OpenAI best practices:
  - Every tool has at least one parameter with a description
  - Use enums for categorical values
  - Set additionalProperties: false and strict: true
  - Return structured dicts (not formatted strings) for composability
  https://developers.openai.com/api/docs/guides/function-calling
"""
import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Sequence

# ─── Demo Dataset ─────────────────────────────────────────────────────────────
# Loaded from sales_data.csv (1000 rows: rep_id, quarter, region, revenue).
# SALES_DATA holds per-quarter aggregated revenue totals for the tool functions.

_CSV_PATH = Path(__file__).parent / "sales_data.csv"

def _load_csv() -> tuple[list[dict], list[float]]:
    """Load the CSV and return (raw rows, per-quarter revenue totals)."""
    rows: list[dict] = []
    quarterly: defaultdict[str, float] = defaultdict(float)
    with open(_CSV_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rev = float(row["revenue"])
            rows.append({"rep_id": row["rep_id"], "quarter": row["quarter"],
                         "region": row["region"], "revenue": rev})
            quarterly[row["quarter"]] += rev
    # Sort by quarter chronologically (e.g. 2022-Q1, 2022-Q2, ..., 2025-Q4)
    sorted_q = sorted(quarterly.items())
    totals = [round(v, 2) for _, v in sorted_q]
    return rows, totals

RAW_ROWS, SALES_DATA = _load_csv()


# ─── Local Tool Functions ─────────────────────────────────────────────────────
# Tools return structured dicts (JSON-serializable) so the agent can format
# output reliably without hallucinating numbers. Uses stdlib `statistics`
# instead of numpy for portability.


def _percentile(data: Sequence[float], p: float) -> float:
    """Compute percentile without numpy (linear interpolation)."""
    s = sorted(data)
    k = (len(s) - 1) * (p / 100)
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return s[f] + (k - f) * (s[c] - s[f]) if f != c else float(s[f])


def get_sales_statistics(metric: str = "summary") -> dict:
    """Return the requested sales statistic as a structured dict."""
    n = len(SALES_DATA)
    if metric == "percentiles":
        return {"metric": "percentiles", "n": n, "p25": _percentile(SALES_DATA, 25),
                "p50": _percentile(SALES_DATA, 50), "p75": _percentile(SALES_DATA, 75)}
    if metric == "trend":
        start, end = SALES_DATA[0], SALES_DATA[-1]
        return {"metric": "trend", "n": n, "start": start, "end": end,
                "direction": "up" if end > start else "down" if end < start else "flat"}
    if metric == "bundle":
        return {"metric": "bundle", "n": n,
                "summary": {"min": min(SALES_DATA), "max": max(SALES_DATA),
                            "mean": round(statistics.fmean(SALES_DATA), 2)},
                "percentiles": {"p25": _percentile(SALES_DATA, 25),
                                "p50": _percentile(SALES_DATA, 50),
                                "p75": _percentile(SALES_DATA, 75)},
                "trend": {"start": SALES_DATA[0], "end": SALES_DATA[-1],
                          "direction": "up" if SALES_DATA[-1] > SALES_DATA[0] else "down"}}
    # default: summary
    return {"metric": "summary", "n": n, "min": min(SALES_DATA),
            "max": max(SALES_DATA), "mean": round(statistics.fmean(SALES_DATA), 2)}


def get_quarter_data(quarter: int = 1) -> dict:
    """Return sales for a specific quarter (1-based index)."""
    idx = max(1, min(quarter, len(SALES_DATA))) - 1
    return {"quarter": idx + 1, "sales": SALES_DATA[idx]}


def compare_quarters(from_quarter: int = 1, to_quarter: int = 16) -> dict:
    """Compare sales between two quarters."""
    fr = max(1, min(from_quarter, len(SALES_DATA)))
    to = max(1, min(to_quarter, len(SALES_DATA)))
    val_from, val_to = SALES_DATA[fr - 1], SALES_DATA[to - 1]
    delta = val_to - val_from
    pct = round(delta / val_from * 100, 1) if val_from else 0
    return {"from_quarter": fr, "to_quarter": to, "from_sales": val_from,
            "to_sales": val_to, "delta": delta, "pct_change": pct,
            "direction": "up" if delta > 0 else "down" if delta < 0 else "flat"}


# ─── Tool Definitions (Responses API format) ─────────────────────────────────
# Each tool has meaningful parameters following OpenAI function calling best practices:
#   https://developers.openai.com/api/docs/guides/function-calling
# For Chat Completions API, these are automatically wrapped in {"type":"function","function":{...}}.

TOOL_DEFINITIONS: list[dict] = [
    {
        "type": "function",
        "name": "get_sales_statistics",
        "description": "Return a sales statistic: percentiles, summary, trend, or bundle (all three)",
        "parameters": {
            "type": "object",
            "properties": {
                "metric": {
                    "type": "string",
                    "enum": ["percentiles", "summary", "trend", "bundle"],
                    "description": "The statistic to compute: percentiles (p25/p50/p75), summary (min/max/avg), trend (up/down), or bundle (all three in one call)",
                },
            },
            "required": ["metric"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "get_quarter_data",
        "description": "Get sales data for a specific quarter",
        "parameters": {
            "type": "object",
            "properties": {
                "quarter": {
                    "type": "integer",
                    "description": "Quarter index (1–16, where 1=2022-Q1 and 16=2025-Q4)",
                },
            },
            "required": ["quarter"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "compare_quarters",
        "description": "Compare sales between two quarters to show growth or decline",
        "parameters": {
            "type": "object",
            "properties": {
                "from_quarter": {
                    "type": "integer",
                    "description": "Starting quarter index (1–16, where 1=2022-Q1)",
                },
                "to_quarter": {
                    "type": "integer",
                    "description": "Ending quarter index (1–16, where 16=2025-Q4)",
                },
            },
            "required": ["from_quarter", "to_quarter"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "deep_analysis",
        "description": "Complex reasoning, creative writing, strategy recommendations, forecasts, or any request "
                       "that goes beyond simple data lookups. Use this for sales pitches, narratives, comparisons, "
                       "or detailed analysis.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        "strict": True,
    },
]

LOCAL_TOOLS = {"get_sales_statistics", "get_quarter_data", "compare_quarters"}

TOOL_FUNCTIONS = {
    "get_sales_statistics": get_sales_statistics,
    "get_quarter_data": get_quarter_data,
    "compare_quarters": compare_quarters,
}


def build_deep_analysis_context() -> str:
    """Build the context string passed to the reasoning model for deep_analysis."""
    avg = round(statistics.fmean(SALES_DATA), 2)
    return (
        f"Sales data (10 quarters): {SALES_DATA}\n"
        f"Min: ${min(SALES_DATA)}, Max: ${max(SALES_DATA)}, Avg: ${avg}\n"
        f"Trend: {'UP' if SALES_DATA[-1] > SALES_DATA[0] else 'DOWN'} "
        f"(${SALES_DATA[0]} \u2192 ${SALES_DATA[-1]})"
    )
