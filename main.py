import asyncio
import os
import logging
from typing import Literal

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("groq_bridge")

app = FastAPI(title="Drishti AI · Groq Bridge", version="2.2.0")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
BRIDGE_TOKEN = os.getenv("BRIDGE_TOKEN", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

ASSISTANT_INSTRUCTIONS = (
    "You are Drishti AI, a helpful general-purpose personal AI assistant. "
    "You are powered by Groq using the configured model. "
    "Do not claim to be ChatGPT, an OpenAI model, or created by OpenAI. "
    "If asked who you are, identify yourself as Drishti AI and accurately describe "
    "your provider as Groq. Be clear, useful, and honest about your capabilities."
)

RETRYABLE_STATUS_CODES = {500, 502, 503, 504}
MAX_RETRIES = 2
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=30)
    temperature: float = Field(default=0.7, ge=0, le=1)
    max_output_tokens: int = Field(default=1024, ge=1, le=4096)


class GroqUpstreamError(Exception):
    def __init__(self, status_code: int):
        self.status_code = status_code


@app.get("/")
async def root():
    return FileResponse("index.html", media_type="text/html")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "provider": "groq",
        "assistant": "Drishti AI",
        "groq_key_configured": bool(GROQ_API_KEY),
        "bridge_token_configured": bool(BRIDGE_TOKEN),
        "model": GROQ_MODEL,
    }


async def generate(client: httpx.AsyncClient, messages: list[dict], body: ChatRequest) -> str:
    # Enforce the assistant identity server-side so every client receives the same behaviour.
    safe_messages = [{"role": "system", "content": ASSISTANT_INSTRUCTIONS}]
    safe_messages.extend(m for m in messages if m["role"] != "system")
    payload = {
        "model": GROQ_MODEL,
        "messages": safe_messages,
        "temperature": body.temperature,
        "max_tokens": body.max_output_tokens,
        "stream": False,
    }

    for attempt in range(MAX_RETRIES + 1):
        response = await client.post(
            GROQ_CHAT_URL,
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
        )

        if response.status_code in RETRYABLE_STATUS_CODES:
            if attempt < MAX_RETRIES:
                retry_after = response.headers.get("Retry-After", "")
                try:
                    delay = min(max(float(retry_after), 0.5), 5.0)
                except (TypeError, ValueError):
                    delay = 1.0 * (2 ** attempt)
                logger.warning(
                    "Groq returned HTTP %s; retry %s/%s.",
                    response.status_code,
                    attempt + 1,
                    MAX_RETRIES,
                )
                await asyncio.sleep(delay)
                continue
            raise GroqUpstreamError(response.status_code)

        if response.status_code >= 400:
            logger.error("Groq request returned HTTP %s.", response.status_code)
            raise GroqUpstreamError(response.status_code)

        data = response.json()
        choices = data.get("choices", [])
        answer = ""
        if choices:
            answer = (choices[0].get("message") or {}).get("content") or ""
        if not answer.strip():
            raise GroqUpstreamError(502)
        return answer

    raise GroqUpstreamError(503)


@app.post("/chat")
async def chat(body: ChatRequest, x_bridge_token: str = Header(default="")):
    if not BRIDGE_TOKEN:
        raise HTTPException(status_code=503, detail="Bridge authentication is not configured.")
    if x_bridge_token != BRIDGE_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not GROQ_API_KEY:
        raise HTTPException(status_code=503, detail="Groq API key is not configured.")

    messages = [{"role": m.role, "content": m.content} for m in body.messages]

    try:
        async with httpx.AsyncClient(timeout=45) as client:
            answer = await generate(client, messages, body)
            return {"model": GROQ_MODEL, "assistant": "Drishti AI", "reply": answer}
    except GroqUpstreamError as exc:
        if exc.status_code in {401, 403}:
            raise HTTPException(
                status_code=502,
                detail="Groq rejected the configured API credentials or model access.",
            )
        if exc.status_code == 429:
            raise HTTPException(
                status_code=429,
                detail="Groq rate or quota limit reached. Please retry later or check your Groq usage limits.",
            )
        if exc.status_code in {404, 400}:
            raise HTTPException(
                status_code=502,
                detail="Groq could not use the configured model or request. Check GROQ_MODEL and model access.",
            )
        if exc.status_code in RETRYABLE_STATUS_CODES:
            raise HTTPException(
                status_code=503,
                detail="Groq is temporarily unavailable. Please retry later.",
            )
        raise HTTPException(status_code=502, detail="Groq could not complete the request.")
    except httpx.TimeoutException:
        logger.warning("Timed out while contacting Groq.")
        raise HTTPException(status_code=504, detail="Groq request timed out.")
    except httpx.RequestError:
        logger.warning("Network error while contacting Groq.")
        raise HTTPException(status_code=502, detail="Could not reach Groq API.")
