import os
import logging
from typing import Literal

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gemini_bridge")

app = FastAPI(title="Gemini Bridge", version="1.0.1")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
BRIDGE_TOKEN = os.getenv("BRIDGE_TOKEN", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=30)
    temperature: float = Field(default=0.7, ge=0, le=1)
    max_output_tokens: int = Field(default=1024, ge=1, le=4096)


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
    }


@app.post("/chat")
async def chat(body: ChatRequest, x_bridge_token: str = Header(default="")):
    if not BRIDGE_TOKEN or not GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="Server secrets are not configured.")
    if x_bridge_token != BRIDGE_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")

    system_parts = [m.content for m in body.messages if m.role == "system"]
    history = [m for m in body.messages if m.role != "system"]
    if not history:
        raise HTTPException(status_code=400, detail="At least one user or assistant message is required.")

    contents = []
    for message in history:
        contents.append({
            "role": "user" if message.role == "user" else "model",
            "parts": [{"text": message.content}],
        })

    payload = {
        "systemInstruction": {"parts": [{"text": "\n\n".join(system_parts)}]} if system_parts else None,
        "contents": contents,
        "generationConfig": {
            "temperature": body.temperature,
            "maxOutputTokens": body.max_output_tokens,
        },
    }
    payload = {key: value for key, value in payload.items() if value is not None}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.post(
                url,
                headers={"x-goog-api-key": GEMINI_API_KEY},
                json=payload,
            )

        if response.status_code == 429:
            logger.warning("Gemini API rate or quota limit reached (HTTP 429).")
            raise HTTPException(status_code=429, detail="Gemini rate or quota limit reached.")

        if response.status_code == 503:
            logger.warning("Gemini model is temporarily unavailable (HTTP 503).")
            raise HTTPException(
                status_code=503,
                detail="Gemini is temporarily busy. Please retry in a little while.",
            )

        if response.status_code >= 400:
            # Never log upstream response bodies or request URLs; they may contain sensitive data.
            logger.error("Gemini API returned HTTP %s.", response.status_code)
            raise HTTPException(
                status_code=502,
                detail="Gemini API rejected the request. Check the model name and API access in Google AI Studio.",
            )

        data = response.json()
        candidates = data.get("candidates", [])
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        answer = "\n".join(part.get("text", "") for part in parts if part.get("text"))
        if not answer:
            logger.error("Gemini returned no text. Response: %s", response.text[:1000])
            raise HTTPException(status_code=502, detail="Gemini returned no text.")

        return {"model": GEMINI_MODEL, "reply": answer}

    except httpx.TimeoutException:
        logger.exception("Timed out while contacting Gemini API")
        raise HTTPException(status_code=504, detail="Gemini request timed out.")
    except httpx.RequestError:
        logger.exception("Network error while contacting Gemini API")
        raise HTTPException(status_code=502, detail="Could not reach Gemini API.")
