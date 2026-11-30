import os
from typing import Literal
import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Gemini Bridge", version="1.0.0")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
BRIDGE_TOKEN = os.getenv("BRIDGE_TOKEN", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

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
        "model": GEMINI_MODEL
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
    for m in history:
        contents.append({
            "role": "user" if m.role == "user" else "model",
            "parts": [{"text": m.content}]
        })

    payload = {
        "systemInstruction": {"parts": [{"text": "\n\n".join(system_parts)}]} if system_parts else None,
        "contents": contents,
        "generationConfig": {
            "temperature": body.temperature,
            "maxOutputTokens": body.max_output_tokens
        }
    }
    payload = {k: v for k, v in payload.items() if v is not None}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.post(
                url,
                params={"key": GEMINI_API_KEY},
                json=payload
            )
        if response.status_code == 429:
            raise HTTPException(status_code=429, detail="Gemini rate or quota limit reached.")
        if response.status_code >= 400:
            raise HTTPException(status_code=502, detail="Gemini API request failed. Check model access and server configuration.")
        data = response.json()
        candidates = data.get("candidates", [])
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        answer = "\n".join(p.get("text", "") for p in parts if p.get("text"))
        if not answer:
            raise HTTPException(status_code=502, detail="Gemini returned no text.")
        return {"model": GEMINI_MODEL, "reply": answer}
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Gemini request timed out.")
    except httpx.RequestError:
        raise HTTPException(status_code=502, detail="Could not reach Gemini API.")
