"""
Benchmark: Agent (GPT-4o + tools) vs. manual pandas queries.

Runs 5 representative fraud-analysis tasks through both paths and
prints a side-by-side latency comparison table.

Usage:
    # API server must be running first:
    #   uvicorn api.main:app --port 8000
    python3 benchmark.py
"""

import ast
import json
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

API_URL = "http://localhost:8000/chat/sync"
DATA_PATH = Path(__file__).parent / "data" / "transactions.csv"
RESULTS_PATH = Path(__file__).parent / "benchmark_results.json"

# ── Load data once for manual baselines ───────────────────────────────────────
_df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
_df["flags"] = _df["flags"].apply(
    lambda v: ast.literal_eval(v) if isinstance(v, str) and v.strip() else []
)


# ── Manual baseline functions (no LLM) ────────────────────────────────────────

def manual_top_flagged() -> dict:
    return (
        _df[_df["is_flagged"] == True]  # noqa: E712
        .nlargest(5, "risk_score")[["transaction_id", "risk_score", "amount", "country"]]
        .to_dict(orient="records")
    )


def manual_transaction_detail() -> dict:
    row = _df[_df["transaction_id"] == "TX-0007"]
    return row.iloc[0].to_dict() if not row.empty else {}


def manual_summary_stats() -> dict:
    flagged = _df[_df["is_flagged"] == True]  # noqa: E712
    all_flags = [f for flags in flagged["flags"] for f in flags]
    return {
        "total": len(_df),
        "flagged": len(flagged),
        "flag_rate_pct": round(len(flagged) / len(_df) * 100, 2),
        "avg_risk": round(_df["risk_score"].mean(), 4),
        "top_flag": pd.Series(all_flags).value_counts().idxmax(),
    }


def manual_explain_anomaly() -> str:
    row = _df[_df["transaction_id"] == "TX-0225"].iloc[0]
    signals = row["flags"] + (["card_not_present"] if not row["card_present"] else [])
    return f"Signals: {signals}, risk={row['risk_score']:.4f}"


def manual_country_breakdown() -> dict:
    flagged = _df[_df["is_flagged"] == True]  # noqa: E712
    return flagged["country"].value_counts().head(5).to_dict()


# ── Benchmark cases ────────────────────────────────────────────────────────────

CASES = [
    {
        "id": 1,
        "label": "Top 5 highest-risk flagged transactions",
        "agent_query": "Show me the top 5 highest-risk flagged transactions with their amounts and countries.",
        "manual_fn": manual_top_flagged,
    },
    {
        "id": 2,
        "label": "Single transaction detail (TX-0007)",
        "agent_query": "Give me the full details for transaction TX-0007.",
        "manual_fn": manual_transaction_detail,
    },
    {
        "id": 3,
        "label": "Dataset summary statistics",
        "agent_query": "Give me a summary of the fraud dataset: total transactions, flag rate, and top flag type.",
        "manual_fn": manual_summary_stats,
    },
    {
        "id": 4,
        "label": "Explain anomaly for TX-0225",
        "agent_query": "Why is transaction TX-0225 considered suspicious?",
        "manual_fn": manual_explain_anomaly,
    },
    {
        "id": 5,
        "label": "Top countries by flagged transaction count",
        "agent_query": "Which countries have the most flagged transactions? Show me the top 5.",
        "manual_fn": manual_country_breakdown,
    },
]


def run_agent(query: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    resp = httpx.post(API_URL, json={"query": query}, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return data["answer"][:120] + "…", round(elapsed_ms, 1)


def run_manual(fn) -> tuple[str, float]:
    t0 = time.perf_counter()
    result = fn()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    summary = str(result)[:120] + "…"
    return summary, round(elapsed_ms, 1)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 72)
    print("  FRAUD ANALYST AGENT  —  Benchmark: Agent vs. Manual pandas")
    print("=" * 72)

    # Verify API is reachable
    try:
        httpx.get("http://localhost:8000/health", timeout=3).raise_for_status()
    except Exception:
        print("\n⚠  API server is not running. Start it with:\n")
        print("   uvicorn api.main:app --port 8000\n")
        sys.exit(1)

    results = []

    for case in CASES:
        print(f"\n[{case['id']}/5] {case['label']}")
        print(f"  Query: \"{case['agent_query'][:70]}…\"")

        print("  Running manual baseline…", end="", flush=True)
        manual_answer, manual_ms = run_manual(case["manual_fn"])
        print(f" {manual_ms:.1f} ms")

        print("  Running agent…", end="", flush=True)
        agent_answer, agent_ms = run_agent(case["agent_query"])
        print(f" {agent_ms:.0f} ms")

        overhead = agent_ms - manual_ms
        results.append({
            "id": case["id"],
            "label": case["label"],
            "manual_ms": manual_ms,
            "agent_ms": agent_ms,
            "overhead_ms": round(overhead, 1),
            "agent_answer_preview": agent_answer,
            "manual_answer_preview": manual_answer,
        })

    # ── Summary table ──────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"  {'Task':<42} {'Manual':>9} {'Agent':>9} {'Overhead':>10}")
    print("-" * 72)
    for r in results:
        print(
            f"  {r['label']:<42} "
            f"{r['manual_ms']:>7.1f}ms "
            f"{r['agent_ms']:>7.0f}ms "
            f"{r['overhead_ms']:>+8.0f}ms"
        )

    avg_manual = sum(r["manual_ms"] for r in results) / len(results)
    avg_agent = sum(r["agent_ms"] for r in results) / len(results)
    print("-" * 72)
    print(
        f"  {'AVERAGE':<42} "
        f"{avg_manual:>7.1f}ms "
        f"{avg_agent:>7.0f}ms "
        f"{avg_agent - avg_manual:>+8.0f}ms"
    )
    print("=" * 72)
    print(
        f"\n  Agent adds ~{(avg_agent - avg_manual) / 1000:.1f}s of LLM overhead per query.\n"
        f"  That overhead buys: natural-language input, tool routing, and plain-English output.\n"
    )

    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"  Results saved → {RESULTS_PATH}\n")


if __name__ == "__main__":
    main()
