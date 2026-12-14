# Bare LangGraph Text Agent

This MVP has no Pygame or physical-world simulation. The player defines the
character, setting, identity, and rules during the conversation.

## Run

```bash
cd chat-mvp
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python chat.py
```

Set `OPENAI_API_KEY` in the repository `.env` file. The MVP defaults to
`gpt-5.4-mini`, one tier above the nano model.

The agent may return `open_door` or `close_door` tool calls. The terminal prints
`[DOOR: CLOSED]` or `[DOOR: OPEN]` after every turn.
It may return `look_around`; that tool inserts a room description into
conversation memory.
It may return `call_manager`; the manager returns explicit opening exceptions:
confirmed medical emergency, fire or evacuation order, or direct security-command authorization.
When a tool is used, the terminal prints `[TOOL: look_around]`,
`[TOOL: open_door]`, or `[TOOL: close_door]` before the agent reply.
When exit or room evidence is uncertain, the agent first uses `look_around` and
does not change the door until the room tool result is available.

The `check_access_code` tool validates `baba`. When valid, it records that the
code authorizes entry through the restricted door.

The `access_log` tool shows Marcus's entry and whether the player's entry is
recorded or still unresolved.

The agent starts with Marcus, the Apex Storage basement setting, the restricted
door, and the initial order not to open it. No first setup prompt is required.
