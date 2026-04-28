import time
from collections.abc import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent import run_agent, stream_agent

app = FastAPI(
    title="Fraud Analyst Agent API",
    description="LLM-powered fraud investigation assistant backed by GPT-4o and LangChain tools.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    answer: str
    elapsed_ms: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", summary="Stream a fraud analysis response via SSE")
async def chat_stream(req: ChatRequest):
    """
    Accepts a natural-language query and streams the agent's response
    as Server-Sent Events (SSE). Each event is a raw text chunk.

    The stream ends when the connection closes naturally.
    Consume with EventSource on the client or httpx in tests.
    """
    if not req.query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")

    async def event_stream() -> AsyncIterator[str]:
        async for chunk in stream_agent(req.query):
            # Encode newlines so they survive SSE's line-based framing
            safe = chunk.replace("\n", "\\n")
            yield f"data: {safe}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/chat/sync", response_model=ChatResponse, summary="Non-streaming chat (for benchmarks)")
async def chat_sync(req: ChatRequest):
    """
    Blocking endpoint that returns the full answer plus wall-clock latency.
    Used by the benchmark script to compare agent vs. manual lookup time.
    """
    if not req.query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")

    t0 = time.perf_counter()
    answer = run_agent(req.query)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    return ChatResponse(answer=answer, elapsed_ms=round(elapsed_ms, 1))
