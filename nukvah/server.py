"""OpenAI-compatible HTTP server.  (Week 6)

Goal: the official `openai` Python client works against your engine:

    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
    stream = client.chat.completions.create(
        model="nukvah", messages=[{"role": "user", "content": "Hi"}], stream=True)

Run with:  uvicorn nukvah.server:app --port 8000

Reading: OpenAI API reference for /v1/chat/completions, including the streaming
"chat.completion.chunk" format sent as Server-Sent Events (lines starting "data: ",
ending with "data: [DONE]").
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="nukvah")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "nukvah"
    messages: list[ChatMessage]
    max_tokens: Optional[int] = 256
    temperature: Optional[float] = 0.0
    stream: bool = False


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    """Turn messages into a prompt (tokenizer.apply_chat_template), generate, and
    return either one JSON response or a StreamingResponse of SSE chunks.

    Hint: load the model and tokenizer once at startup, not per request.
    """
    # TODO
    raise NotImplementedError("TODO: chat_completions")
