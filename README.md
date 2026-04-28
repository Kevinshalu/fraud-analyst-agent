# Fraud Analyst Agent

A conversational AI assistant for fraud investigation. Analysts ask questions in plain English — the agent routes the query to the right tool, retrieves data from the fraud detection pipeline, and returns a clear explanation. No SQL. No dashboards. Just answers.

![Demo](assets/demo.gif)

---

## Overview

| | |
|---|---|
| **Stack** | Python · GPT-4o · LangChain / LangGraph · FastAPI · Streamlit |
| **Dataset** | 1,000 synthetic transactions · 15 fields · 15% fraud rate |
| **Interface** | Streaming chat UI + REST API |
| **Tools** | 4 registered LangChain tools |

---

## How It Works

```
Analyst types:  "Show me the top 5 highest-risk transactions flagged today"
                          │
                    ┌─────▼──────┐
                    │   GPT-4o   │  ← routes query to the right tool
                    └─────┬──────┘
                          │  calls get_flagged_transactions(limit=5, min_risk_score=0.7)
                    ┌─────▼──────┐
                    │  Tool layer│  ← reads transactions.csv (ML model output)
                    └─────┬──────┘
                          │  returns structured JSON
                    ┌─────▼──────┐
                    │   GPT-4o   │  ← formats response in plain English
                    └─────┬──────┘
                          │
                Analyst reads:  "Here are the top 5 flagged transactions…"
```

### Follow-up example

```
Analyst:  "Why is TX-0007 flagged?"
Agent:    → calls get_transaction_detail("TX-0007")
          → calls explain_anomaly("TX-0007")
          → "TX-0007 was flagged for 4 reasons: mismatched billing,
             card not present, unusual location (UA), and a velocity
             spike of 11 transactions in the last hour..."
```

---

## Registered Tools

| Tool | Purpose | Key Parameters |
|---|---|---|
| `get_flagged_transactions` | Returns top flagged transactions sorted by risk score | `date`, `limit`, `min_risk_score` |
| `get_transaction_detail` | Full record for a single transaction | `transaction_id` |
| `get_summary_stats` | Aggregate stats: flag rate, top flags, by country/category | — |
| `explain_anomaly` | Plain-English breakdown of every risk signal on a transaction | `transaction_id` |

All tools are decorated with LangChain's `@tool` and registered on a `create_react_agent` (LangGraph). The agent decides which tools to call — and in what order — based on the analyst's query.

---

## Benchmark: Agent vs. Manual Pandas

The same 5 tasks run through both paths. Manual = direct pandas query on the CSV. Agent = full LLM pipeline (routing → tool call → GPT-4o formatting).

| Task | Manual | Agent | LLM Overhead |
|---|---:|---:|---:|
| Top 5 highest-risk transactions | 3.5 ms | 3,203 ms | +3,199 ms |
| Single transaction detail | 2.5 ms | 3,128 ms | +3,125 ms |
| Dataset summary statistics | 3.0 ms | 1,409 ms | +1,406 ms |
| Explain anomaly (TX-0225) | 1.5 ms | 3,171 ms | +3,169 ms |
| Top countries by fraud count | 1.1 ms | 1,875 ms | +1,874 ms |
| **Average** | **2.3 ms** | **2,557 ms** | **+2,555 ms** |

**The agent adds ~2.6 seconds of LLM overhead per query.**

That overhead buys: natural-language input, automatic tool selection, and plain-English output — with zero SQL or pandas knowledge required from the analyst.

Reproduce it yourself:
```bash
# Terminal 1 — start API
uvicorn api.main:app --port 8000

# Terminal 2 — run benchmark
python3 benchmark.py
```

---

## Project Structure

```
fraud-analyst-agent/
├── data/
│   ├── transactions.csv        # 1,000 synthetic fraud records
│   └── generate_data.py        # data generation script
├── tools/
│   ├── __init__.py
│   └── fraud_tools.py          # 4 @tool functions
├── agent/
│   ├── __init__.py
│   └── agent.py                # LangGraph ReAct agent + streaming
├── api/
│   ├── __init__.py
│   └── main.py                 # FastAPI: POST /chat (SSE) + /chat/sync
├── app.py                      # Streamlit chat UI
├── benchmark.py                # Latency benchmark script
├── benchmark_results.json      # Saved benchmark output
└── requirements.txt
```

---

## Setup

**1. Clone and create a virtual environment**
```bash
git clone https://github.com/YOUR_USERNAME/fraud-analyst-agent.git
cd fraud-analyst-agent
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Add your OpenAI API key**
```bash
cp .env.example .env
# Edit .env and set: OPENAI_API_KEY=sk-...
```

**3. Start the API server**
```bash
uvicorn api.main:app --port 8000 --reload
```

**4. Launch the Streamlit UI**
```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## API Reference

### `POST /chat` — Streaming (SSE)

Returns a token-by-token stream of the agent's response.

```bash
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Show me the top 5 highest-risk transactions"}'
```

```
data: Here
data:  are
data:  the
...
data: [DONE]
```

### `POST /chat/sync` — Blocking (JSON)

Returns the full response plus wall-clock latency. Used by the benchmark.

```bash
curl -X POST http://localhost:8000/chat/sync \
  -H "Content-Type: application/json" \
  -d '{"query": "Why is TX-0007 flagged?"}'
```

```json
{
  "answer": "Transaction TX-0007 was flagged for 4 reasons...",
  "elapsed_ms": 4820.3
}
```

### `GET /health`

```json
{ "status": "ok" }
```

Interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Dataset Schema

| Field | Type | Description |
|---|---|---|
| `transaction_id` | string | Unique ID (TX-XXXX) |
| `user_id` | string | User identifier |
| `timestamp` | datetime | Transaction time |
| `amount` | float | Transaction amount (USD) |
| `merchant` | string | Merchant name |
| `category` | string | Merchant category |
| `country` | string | ISO country code |
| `risk_score` | float | ML model output (0–1) |
| `is_flagged` | bool | Whether transaction was flagged |
| `velocity_last_hour` | int | Transactions by this user in last hour |
| `flags` | list[str] | Specific flag reasons from ML model |
| `device_fingerprint` | string | Device ID |
| `ip_address` | string | Source IP |
| `card_present` | bool | Physical card present |
| `billing_match` | bool | Billing address matches card on file |

---

## Example Queries

Try these in the chat UI:

- `Show me the top 5 highest-risk transactions`
- `Why is TX-0007 flagged?`
- `What percentage of transactions are flagged?`
- `Which countries have the most fraud?`
- `What are the most common fraud patterns in this dataset?`
- `Show me flagged transactions from Brazil`
- `Explain the anomaly on TX-0225`

---

## License

MIT
