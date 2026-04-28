import ast
import json
from pathlib import Path
from typing import Optional

import pandas as pd
from langchain_core.tools import tool

DATA_PATH = Path(__file__).parent.parent / "data" / "transactions.csv"

_FLAG_LABELS = {
    "mismatched_billing": "billing address does not match card records",
    "card_not_present": "card was not physically present (CNP transaction)",
    "unusual_location": "transaction originated from an unusual or high-risk country",
    "velocity_spike": "abnormally high number of transactions in a short window",
    "high_amount": "transaction amount is significantly above the user's normal pattern",
    "unknown_merchant": "merchant is unrecognized or unlisted",
    "new_device": "transaction made from a device not previously seen for this user",
    "off_hours": "transaction occurred outside normal hours for this user",
}


def _load() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    # flags column is stored as a JSON-like string; parse it to a real list
    df["flags"] = df["flags"].apply(
        lambda v: ast.literal_eval(v) if isinstance(v, str) and v.strip() else []
    )
    return df


@tool
def get_flagged_transactions(
    date: Optional[str] = None,
    limit: int = 10,
    min_risk_score: float = 0.7,
) -> str:
    """
    Return the top flagged transactions ordered by risk score (descending).

    Args:
        date: ISO date string (YYYY-MM-DD) to filter by transaction date.
              If omitted, all dates are included.
        limit: Maximum number of transactions to return (default 10).
        min_risk_score: Minimum risk score threshold between 0 and 1 (default 0.7).

    Returns:
        JSON string containing a list of matching flagged transactions.
    """
    df = _load()
    mask = (df["is_flagged"] == True) & (df["risk_score"] >= min_risk_score)  # noqa: E712

    if date:
        mask &= df["timestamp"].dt.date.astype(str) == date

    result = (
        df[mask]
        .sort_values("risk_score", ascending=False)
        .head(limit)[[
            "transaction_id", "user_id", "timestamp", "amount",
            "merchant", "category", "country", "risk_score", "flags",
        ]]
    )

    if result.empty:
        return json.dumps({"transactions": [], "count": 0})

    records = result.copy()
    records["timestamp"] = records["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return json.dumps({"transactions": records.to_dict(orient="records"), "count": len(records)})


@tool
def get_transaction_detail(transaction_id: str) -> str:
    """
    Return all fields for a single transaction by its ID.

    Args:
        transaction_id: The transaction ID string, e.g. 'TX-0007'.

    Returns:
        JSON string with the full transaction record, or an error message if not found.
    """
    df = _load()
    row = df[df["transaction_id"] == transaction_id]

    if row.empty:
        return json.dumps({"error": f"Transaction '{transaction_id}' not found."})

    record = row.iloc[0].to_dict()
    record["timestamp"] = record["timestamp"].isoformat()
    return json.dumps(record)


@tool
def get_summary_stats() -> str:
    """
    Return aggregate statistics across all transactions in the dataset.

    Returns a JSON string with:
    - total_transactions: total row count
    - flagged_count: number of is_flagged=True rows
    - flag_rate_pct: percentage of transactions that are flagged
    - avg_risk_score: mean risk score across all transactions
    - avg_flagged_amount: mean transaction amount for flagged transactions
    - top_flag_types: top 5 most common flag reasons
    - flagged_by_category: count of flagged transactions per merchant category
    - flagged_by_country: count of flagged transactions per country
    """
    df = _load()
    flagged = df[df["is_flagged"] == True]  # noqa: E712

    # Flatten all flag strings across flagged transactions
    all_flags: list[str] = [f for flags in flagged["flags"] for f in flags]
    flag_counts = pd.Series(all_flags).value_counts().head(5).to_dict()

    stats = {
        "total_transactions": len(df),
        "flagged_count": len(flagged),
        "flag_rate_pct": round(len(flagged) / len(df) * 100, 2),
        "avg_risk_score": round(df["risk_score"].mean(), 4),
        "avg_flagged_amount": round(flagged["amount"].mean(), 2) if not flagged.empty else 0,
        "top_flag_types": flag_counts,
        "flagged_by_category": flagged["category"].value_counts().to_dict(),
        "flagged_by_country": flagged["country"].value_counts().to_dict(),
    }
    return json.dumps(stats)


@tool
def explain_anomaly(transaction_id: str) -> str:
    """
    Produce a structured anomaly explanation for a single transaction based on
    its risk signals: flag reasons, risk score tier, velocity, card presence,
    and billing match status.

    Args:
        transaction_id: The transaction ID string, e.g. 'TX-0007'.

    Returns:
        A plain-English explanation string listing every suspicious signal
        found, or a clean bill if no anomalies are detected.
    """
    df = _load()
    row = df[df["transaction_id"] == transaction_id]

    if row.empty:
        return f"Transaction '{transaction_id}' not found."

    tx = row.iloc[0]
    signals: list[str] = []

    # Risk score tier
    score = tx["risk_score"]
    if score >= 0.85:
        signals.append(f"Extreme risk score of {score:.2f} (top-tier alert)")
    elif score >= 0.7:
        signals.append(f"High risk score of {score:.2f}")
    elif score >= 0.5:
        signals.append(f"Elevated risk score of {score:.2f}")

    # Structured flags from ML model output
    for flag in tx["flags"]:
        label = _FLAG_LABELS.get(flag, flag.replace("_", " "))
        signals.append(f"ML flag '{flag}': {label}")

    # Velocity
    velocity = tx["velocity_last_hour"]
    if velocity >= 10:
        signals.append(f"Velocity spike: {velocity} transactions in the last hour (critical threshold)")
    elif velocity >= 5:
        signals.append(f"Elevated velocity: {velocity} transactions in the last hour")

    # Card-not-present
    if not tx["card_present"]:
        signals.append("Card not physically present — higher CNP fraud risk")

    # Billing mismatch
    if not tx["billing_match"]:
        signals.append("Billing address does not match card-on-file records")

    if not signals:
        return (
            f"Transaction {transaction_id} shows no anomaly signals. "
            f"Risk score: {score:.2f}, no ML flags, normal velocity."
        )

    explanation = (
        f"Anomaly report for {transaction_id} "
        f"(${tx['amount']:.2f} at {tx['merchant']}, {tx['country']}):\n"
        + "\n".join(f"  • {s}" for s in signals)
    )
    return explanation
