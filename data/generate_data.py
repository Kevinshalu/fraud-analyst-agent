import pandas as pd
import numpy as np
import json
import random
from datetime import datetime, timedelta

np.random.seed(42)
random.seed(42)

N = 1000
merchants = ["Amazon", "Walmart", "Shell Gas", "CVS Pharmacy", "Best Buy",
             "Unknown Vendor", "CryptoExchange", "OverseaShop", "LocalMart", "Apple Store"]
categories = ["e-commerce", "grocery", "fuel", "pharmacy", "electronics",
              "unknown", "crypto", "international", "retail", "digital"]
countries = ["US", "US", "US", "US", "US", "NG", "RU", "CN", "US", "US"]
users = [f"USR-{str(i).zfill(4)}" for i in range(1, 201)]

def make_transaction(i, is_fraud):
    base_date = datetime(2025, 4, 28)
    tx_date = base_date - timedelta(hours=random.randint(0, 47))
    m_idx = random.randint(0, 9)

    if is_fraud:
        amount = round(random.uniform(800, 9500), 2)
        risk_score = round(random.uniform(0.72, 0.99), 4)
        country = random.choice(["NG", "RU", "CN", "BR", "UA"])
        merchant = random.choice(["Unknown Vendor", "CryptoExchange", "OverseaShop"])
        category = random.choice(["unknown", "crypto", "international"])
        velocity = random.randint(5, 30)
        flags = random.sample([
            "high_amount", "unusual_location", "velocity_spike",
            "new_device", "off_hours", "card_not_present", "mismatched_billing"
        ], k=random.randint(2, 4))
    else:
        amount = round(random.uniform(5, 450), 2)
        risk_score = round(random.uniform(0.01, 0.35), 4)
        country = "US"
        merchant = merchants[m_idx]
        category = categories[m_idx]
        velocity = random.randint(1, 4)
        flags = []

    return {
        "transaction_id": f"TX-{str(i).zfill(4)}",
        "user_id": random.choice(users),
        "timestamp": tx_date.strftime("%Y-%m-%dT%H:%M:%S"),
        "amount": amount,
        "merchant": merchant,
        "category": category,
        "country": country,
        "risk_score": risk_score,
        "is_flagged": is_fraud,
        "velocity_last_hour": velocity,
        "flags": flags,
        "device_fingerprint": f"DEV-{random.randint(1000,9999)}",
        "ip_address": f"{random.randint(1,255)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(0,255)}",
        "card_present": not is_fraud or random.random() > 0.7,
        "billing_match": not is_fraud or random.random() > 0.6,
    }

fraud_indices = random.sample(range(N), 150)
transactions = []
for i in range(N):
    is_fraud = i in fraud_indices
    transactions.append(make_transaction(i + 1, is_fraud))

df = pd.DataFrame(transactions)
df["flags"] = df["flags"].apply(json.dumps)
df.to_csv("/home/claude/fraud-analyst-agent/data/transactions.csv", index=False)

with open("/home/claude/fraud-analyst-agent/data/transactions.json", "w") as f:
    raw = df.copy()
    raw["flags"] = raw["flags"].apply(json.loads)
    json.dump(raw.to_dict(orient="records"), f, indent=2)

print(f"Generated {N} transactions ({len(fraud_indices)} flagged as fraud)")
print(df[df["is_flagged"]].describe()[["amount", "risk_score", "velocity_last_hour"]])
