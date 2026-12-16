# World Sandbox

No NPC or narrator: player input acts on the world, and the world responds with
a fact.

## Run

```bash
cd chat-mvp
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python chat.py
```

Set `OPENAI_API_KEY` in the repository `.env` file.

For each action, the model checks `runtime-tools.jsonl`. It reuses an existing
fact when one applies; otherwise it creates and calls a fixed-result tool. New
facts are saved and loaded on the next run. Tool results are the only world
responses—there is no character dialogue. Tools have explicit scopes, so a
location fact cannot answer a question about an item in your hand.
