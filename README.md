# Bare LangGraph Agent

A text-only agent with session memory. The player defines everything about the
character and world during the conversation.

## Run

```bash
cd chat-mvp
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python chat.py
```

Set `OPENAI_API_KEY` in the root `.env` file:

```dotenv
OPENAI_API_KEY=your-api-key
OPENAI_MODEL=gpt-5.4-nano
```

Do not commit `.env` or the API key.

## Bare agent branch

This repository includes `chat-mvp/`, a LangGraph text agent that starts without
predefined character facts and builds memory from the conversation.