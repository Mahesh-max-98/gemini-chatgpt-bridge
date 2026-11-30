import asyncio
import os
import logging
from typing import Literal

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gemini_bridge")

app = FastAPI(title="Gemini Bridge", version="1.1.0")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
BRIDGE_TOKEN = os.getenv("BRIDGE_TOKEN", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
# Optional comma-separated list of other model IDs enabled for this API key.
GEMINI_FALLBACK_MODELS = [
    item.strip()
    for item in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",")
    if item.strip() and item.strip() != GEMINI_MODEL
]

RETRYABLE_STATUS_CODES = {500, 502, 503}
MAX_RETRIES_PER_MODEL = 2


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=30)
    temperature: float = Field(default=0.7, ge=0, le=1)
    max_output_tokens: int = Field(default=1024, ge=1, le=4096)


class GeminiUpstreamError(Exception):
    def __init__(self, status_code: int):
        self.status_code = status_code


@app.get("/")
async def root():
    return {"service": "Gemini Bridge", "status": "ok"}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "gemini_key_configured": bool(GEMINI_API_KEY),
        "bridge_token_configured": bool(BRIDGE_TOKEN),
        "model": GEMINI_MODEL,
        "fallback_models": GEMINI_FALLBACK_MODELS,
    }


async def generate_for_model(
    client: httpx.AsyncClient,
    model: str,
    payload: dict,
) -> str:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )

    for attempt in range(MAX_RETRIES_PER_MODEL + 1):
        response = await client.post(
            url,
            headers={"x-goog-api-key": GEMINI_API_KEY},
            json=payload,
        )

        if response.status_code in RETRYABLE_STATUS_CODES:
            if attempt < MAX_RETRIES_PER_MODEL:
                retry_after = response.headers.get("Retry-After", "")
                try:
                    delay = min(max(float(retry_after), 0.5), 5.0)
                except (TypeError, ValueError):
                    delay = 1.0 * (2 ** attempt)
                logger.warning(
                    "Gemini model returned HTTP %s; retry %s/%s.",
                    response.status_code,
                    attempt + 1,
                    MAX_RETRIES_PER_MODEL,
                )
                await asyncio.sleep(delay)
                continue
            raise GeminiUpstreamError(response.status_code)

        if response.status_code >= 400:
            # Do not log upstream response bodies or request URLs.
            logger.error("Gemini model request returned HTTP %s.", response.status_code)
            raise GeminiUpstreamError(response.status_code)

        data = response.json()
        candidates = data.get("candidates", [])
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        answer = "\n".join(
            part.get("text", "") for part in parts if part.get("text")
        )
        if not answer:
            raise GeminiUpstreamError(502)
        return answer

    raise GeminiUpstreamError(503)


@app.post("/chat")
async def chat(body: ChatRequest, x_bridge_token: str = Header(default="")):
    if not BRIDGE_TOKEN or not GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="Server secrets are not configured.")
    if x_bridge_token != BRIDGE_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")

    system_parts = [m.content for m in body.messages if m.role == "system"]
    history = [m for m in body.messages if m.role != "system"]
    if not history:
        raise HTTPException(
            status_code=400,
            detail="At least one user or assistant message is required.",
        )

    contents = []
    for message in history:
        contents.append({
            "role": "user" if message.role == "user" else "model",
            "parts": [{"text": message.content}],
        })

    payload = {
        "systemInstruction": {"parts": [{"text": "\n\n".join(system_parts)}]}
        if system_parts else None,
        "contents": contents,
        "generationConfig": {
            "temperature": body.temperature,
            "maxOutputTokens": body.max_output_tokens,
        },
    }
    payload = {key: value for key, value in payload.items() if value is not None}

    models = [GEMINI_MODEL, *GEMINI_FALLBACK_MODELS]
    last_error = 503

    try:
        async with httpx.AsyncClient(timeout=45) as client:
            for index, model in enumerate(models):
                try:
                    answer = await generate_for_model(client, model, payload)
                    if index:
                        logger.info("Gemini fallback model succeeded.")
                    return {"model": model, "reply": answer}
                except GeminiUpstreamError as exc:
                    last_error = exc.status_code
                    # Try the next configured model only for availability/model errors.
                    if exc.status_code not in {404, 500, 502, 503}:
                        break
                    if index < len(models) - 1:
                        logger.warning(
                            "Configured Gemini model unavailable; trying next model."
                        )

    except httpx.TimeoutException:
        logger.warning("Timed out while contacting Gemini API.")
        raise HTTPException(status_code=504, detail="Gemini request timed out.")
    except httpx.RequestError:
        logger.warning("Network error while contacting Gemini API.")
        raise HTTPException(status_code=502, detail="Could not reach Gemini API.")

    if last_error == 429:
        raise HTTPException(
            status_code=429,
            detail="Gemini rate or quota limit reached. Check API quota and billing limits.",
        )
    if last_error == 503:
        raise HTTPException(
            status_code=503,
            detail="Gemini is temporarily unavailable on the configured models. Please retry later.",
        )
    raise HTTPException(
        status_code=502,
        detail="Gemini could not complete the request. Check configured model IDs and API access.",
    )
