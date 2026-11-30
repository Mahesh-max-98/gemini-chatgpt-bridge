# Gemini–ChatGPT Bridge

A small FastAPI service that securely forwards chat messages to the Google Gemini API.

## Security

- Never commit API keys or bridge tokens.
- This repository is public; keep all credentials in Render's private Environment settings.
- Use a long, unique random value for `BRIDGE_TOKEN`.
- Do not share the bridge token in chat, screenshots, or source control.
- Free hosting and Gemini API quotas are limited and may change.

## Deploy on Render

1. Create a Render Web Service from this repository.
2. Use the included `render.yaml` or the settings below.
3. Add environment variables in Render:
   - `GEMINI_API_KEY`: your Gemini API key
   - `BRIDGE_TOKEN`: a newly generated, long random secret
   - `GEMINI_MODEL`: `gemini-2.5-flash` (only if available to your API project)
4. Deploy and open `/health`. It should show both secrets configured, without revealing them.
5. Keep the service private to callers by protecting `/chat` with the bridge token.

## API

- `GET /` service status
- `GET /health` configuration status (never returns secret values)
- `POST /chat` protected Gemini chat endpoint

Example request:

```http
POST /chat
Content-Type: application/json
X-Bridge-Token: YOUR_PRIVATE_BRIDGE_TOKEN
```

```json
{
  "messages": [
    {"role": "user", "content": "Write a short welcome message."}
  ]
}
```

This backend alone does **not** automatically connect Gemini to the ChatGPT Android app. A compatible ChatGPT custom GPT Action or app integration must be configured separately, and availability depends on the ChatGPT product and account. Do not assume a normal ChatGPT conversation can call this endpoint automatically.
