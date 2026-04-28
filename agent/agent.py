import os
from collections.abc import AsyncIterator
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from tools import (
    explain_anomaly,
    get_flagged_transactions,
    get_summary_stats,
    get_transaction_detail,
)

load_dotenv(Path(__file__).parent.parent / ".env")

SYSTEM_PROMPT = """You are a senior fraud analyst assistant. You have access to a real-time \
fraud detection dataset and four tools to investigate suspicious activity.

Guidelines:
- Always call the appropriate tool to retrieve data before answering — never fabricate numbers.
- When presenting flagged transactions, lead with the highest-risk items.
- For anomaly explanations, translate technical flags into plain English a business stakeholder can understand.
- Be concise: bullet points for lists, one short paragraph for summaries.
- If a transaction ID is mentioned, always fetch its detail before explaining it.
- Today's data covers the past 48 hours. The dataset has 1,000 transactions across multiple countries."""

_TOOLS = [
    get_flagged_transactions,
    get_transaction_detail,
    get_summary_stats,
    explain_anomaly,
]


def _build_agent():
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        streaming=True,
        api_key=os.environ["OPENAI_API_KEY"],
    )
    return create_react_agent(llm, _TOOLS, prompt=SYSTEM_PROMPT)


_agent = None


def _get_agent():
    global _agent
    if _agent is None:
        _agent = _build_agent()
    return _agent


def run_agent(query: str) -> str:
    """Run the agent synchronously and return the final text response."""
    agent = _get_agent()
    result = agent.invoke({"messages": [HumanMessage(content=query)]})
    return result["messages"][-1].content


async def stream_agent(query: str) -> AsyncIterator[str]:
    """
    Stream the agent's response token by token.
    Yields text chunks as they arrive from the LLM.
    Tool call intermediate steps are skipped — only final answer tokens are yielded.
    """
    agent = _get_agent()
    async for event in agent.astream_events(
        {"messages": [HumanMessage(content=query)]},
        version="v2",
    ):
        kind = event["event"]
        # Only stream tokens from the final LLM generation, not tool-call intermediates
        if kind == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            # Skip tool-call chunks (they have tool_call_chunks, not content)
            if chunk.content:
                yield chunk.content
