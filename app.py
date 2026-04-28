import ast
import time
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

API_BASE = "http://localhost:8000"
DATA_PATH = Path(__file__).parent / "data" / "transactions.csv"

st.set_page_config(
    page_title="Fraud Analyst Agent",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Import font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

/* Hide default Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* Page background */
.stApp { background-color: #0E1117; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #161B22;
    border-right: 1px solid #21262D;
}
section[data-testid="stSidebar"] > div { padding-top: 1.5rem; }

/* KPI cards */
.kpi-card {
    background: #21262D;
    border: 1px solid #30363D;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
.kpi-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #8B949E;
    margin-bottom: 4px;
}
.kpi-value {
    font-size: 22px;
    font-weight: 700;
    color: #E6EDF3;
    line-height: 1.2;
}
.kpi-value.danger { color: #FF4B4B; }
.kpi-value.warning { color: #F0883E; }
.kpi-value.success { color: #3FB950; }

/* Chat container */
.chat-container {
    max-width: 820px;
    margin: 0 auto;
}

/* Header */
.page-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 0 20px 0;
    border-bottom: 1px solid #21262D;
    margin-bottom: 24px;
}
.page-header h1 {
    font-size: 22px;
    font-weight: 700;
    color: #E6EDF3;
    margin: 0;
}
.page-header .subtitle {
    font-size: 13px;
    color: #8B949E;
    margin: 0;
}
.status-dot {
    width: 8px; height: 8px;
    background: #3FB950;
    border-radius: 50%;
    display: inline-block;
    box-shadow: 0 0 6px #3FB950;
    margin-right: 6px;
}

/* Chat messages */
div[data-testid="stChatMessage"] {
    background: transparent !important;
    padding: 4px 0 !important;
}
div[data-testid="stChatMessage"][data-testid*="user"] {
    flex-direction: row-reverse;
}

/* User message bubble */
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) .stMarkdown {
    background: #1F4068;
    border: 1px solid #1A3A5C;
    border-radius: 14px 14px 4px 14px;
    padding: 10px 14px;
    color: #E6EDF3;
}

/* Assistant message bubble */
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) .stMarkdown {
    background: #161B22;
    border: 1px solid #21262D;
    border-radius: 14px 14px 14px 4px;
    padding: 10px 14px;
    color: #E6EDF3;
}

/* Risk badge */
.risk-high {
    display: inline-block;
    background: rgba(255,75,75,0.15);
    color: #FF4B4B;
    border: 1px solid rgba(255,75,75,0.3);
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}

/* Example query buttons */
div[data-testid="stSidebar"] .stButton button {
    background: #21262D;
    border: 1px solid #30363D;
    color: #C9D1D9;
    border-radius: 8px;
    font-size: 12px;
    padding: 6px 10px;
    text-align: left;
    width: 100%;
    transition: all 0.15s ease;
}
div[data-testid="stSidebar"] .stButton button:hover {
    background: #2D333B;
    border-color: #FF4B4B;
    color: #E6EDF3;
}

/* Chat input */
div[data-testid="stChatInput"] {
    border-top: 1px solid #21262D;
    padding-top: 12px;
    background: #0E1117;
}
div[data-testid="stChatInput"] textarea {
    background: #161B22 !important;
    border: 1px solid #30363D !important;
    border-radius: 12px !important;
    color: #E6EDF3 !important;
    font-size: 14px !important;
}
div[data-testid="stChatInput"] textarea:focus {
    border-color: #FF4B4B !important;
    box-shadow: 0 0 0 2px rgba(255,75,75,0.15) !important;
}

/* Elapsed time caption */
.elapsed { font-size: 11px; color: #484F58; margin-top: 4px; }

/* Section dividers */
.sidebar-section-label {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #484F58;
    padding: 12px 0 6px 0;
}
</style>
""", unsafe_allow_html=True)


# ── Load stats for sidebar KPIs ────────────────────────────────────────────────
@st.cache_data
def _load_kpis():
    df = pd.read_csv(DATA_PATH)
    df["flags"] = df["flags"].apply(
        lambda v: ast.literal_eval(v) if isinstance(v, str) and v.strip() else []
    )
    flagged = df[df["is_flagged"] == True]  # noqa: E712
    return {
        "total": len(df),
        "flagged": len(flagged),
        "flag_rate": round(len(flagged) / len(df) * 100, 1),
        "avg_risk": round(df["risk_score"].mean(), 3),
        "avg_amount": f"${flagged['amount'].mean():,.0f}",
    }

kpis = _load_kpis()


# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;padding-bottom:16px;
                border-bottom:1px solid #21262D;margin-bottom:16px;">
        <div style="font-size:28px">🛡️</div>
        <div>
            <div style="font-size:15px;font-weight:700;color:#E6EDF3;">Fraud Analyst</div>
            <div style="font-size:11px;color:#8B949E;">GPT-4o · LangChain · FastAPI</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # KPI cards
    st.markdown('<div class="sidebar-section-label">Dataset Overview</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Total Transactions</div>
        <div class="kpi-value">{kpis['total']:,}</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Flagged</div>
        <div class="kpi-value danger">{kpis['flagged']} <span style="font-size:13px;color:#8B949E;">({kpis['flag_rate']}%)</span></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Avg Risk Score</div>
        <div class="kpi-value warning">{kpis['avg_risk']}</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Avg Flagged Amount</div>
        <div class="kpi-value">{kpis['avg_amount']}</div>
    </div>
    """, unsafe_allow_html=True)

    # Example queries
    st.markdown('<div class="sidebar-section-label">Example Queries</div>', unsafe_allow_html=True)
    examples = [
        "Show me the top 5 highest-risk transactions",
        "Why is TX-0007 flagged?",
        "Which countries have the most fraud?",
        "What are the most common fraud patterns?",
        "Explain the anomaly on TX-0225",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex[:24]}", use_container_width=True):
            st.session_state._pending_query = ex
            st.rerun()

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("📊 Full Report", use_container_width=True):
            st.session_state._pending_query = (
                "Give me a complete fraud analysis report: total transactions, flag rate, "
                "average risk score, top flag types, flagged categories, and top countries."
            )
            st.rerun()
    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.markdown("""
    <div style="margin-top:20px;padding-top:16px;border-top:1px solid #21262D;
                font-size:11px;color:#484F58;line-height:1.6;">
        <span style="color:#3FB950;">●</span> API running on :8000<br>
        Data: 1,000 synthetic transactions<br>
        Model: GPT-4o
    </div>
    """, unsafe_allow_html=True)


# ── Main chat area ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div>
        <h1>🔍 Fraud Investigation Chat</h1>
        <p class="subtitle">
            <span class="status-dot"></span>
            Ask anything — transactions, risk patterns, anomaly explanations
        </p>
    </div>
</div>
""", unsafe_allow_html=True)

# Empty state
if not st.session_state.messages:
    st.markdown("""
    <div style="text-align:center;padding:60px 20px;color:#484F58;">
        <div style="font-size:48px;margin-bottom:16px;">🛡️</div>
        <div style="font-size:16px;font-weight:600;color:#8B949E;margin-bottom:8px;">
            Ready to investigate
        </div>
        <div style="font-size:13px;line-height:1.6;">
            Try: <span style="color:#FF4B4B;">"Show me the top 5 highest-risk transactions"</span><br>
            or: <span style="color:#FF4B4B;">"Why is TX-0007 flagged?"</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Render history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🔍" if msg["role"] == "assistant" else "👤"):
        st.markdown(msg["content"])
        if msg.get("elapsed_ms"):
            st.markdown(
                f'<div class="elapsed">⏱ {msg["elapsed_ms"] / 1000:.2f}s</div>',
                unsafe_allow_html=True,
            )


# ── Streaming helper ───────────────────────────────────────────────────────────
def _render_streaming_response(query: str) -> tuple[str, float]:
    placeholder = st.empty()
    accumulated = ""
    t0 = time.perf_counter()

    with httpx.stream("POST", f"{API_BASE}/chat", json={"query": query}, timeout=120) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            chunk = line[len("data:"):].removeprefix(" ").replace("\\n", "\n")
            if chunk == "[DONE]":
                break
            if chunk:
                accumulated += chunk
                placeholder.markdown(accumulated + "▌")

    placeholder.markdown(accumulated)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return accumulated, elapsed_ms


# ── Handle input ───────────────────────────────────────────────────────────────
pending = st.session_state.pop("_pending_query", None)
user_input = st.chat_input("Ask the fraud analyst…") or pending

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input, "elapsed_ms": None})

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🔍"):
        try:
            full_response, elapsed_ms = _render_streaming_response(user_input)
            st.markdown(
                f'<div class="elapsed">⏱ {elapsed_ms / 1000:.2f}s</div>',
                unsafe_allow_html=True,
            )
        except httpx.ConnectError:
            full_response = "⚠️ API server not reachable. Run `uvicorn api.main:app --port 8000` first."
            elapsed_ms = None
            st.error(full_response)
        except Exception as e:
            full_response = f"⚠️ Error: {e}"
            elapsed_ms = None
            st.error(full_response)

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "elapsed_ms": elapsed_ms,
    })
