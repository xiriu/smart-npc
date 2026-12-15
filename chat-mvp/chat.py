import json
import os
from pathlib import Path

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from tools import ToolRegistry


WORLD_PROMPT = (
    "You are the world, not a character or narrator. The player acts; the world "
    "responds with concrete facts and consequences only. On every turn, inspect "
    "available_tools and history. Reuse an existing tool when it already records "
    "the requested observation or action and its result still applies. Otherwise "
    "create one tool_addition with a unique name, a short action description, and "
    "the new fixed world fact; set tool_call to that name. Never overwrite an "
    "existing fact. If circumstances changed, create a distinct tool for the new "
    "state. Keep facts sensory, specific, and consistent with prior results. Do not "
    "speak as an NPC or decide the player's actions. Always call exactly one tool. "
    "The tool result itself is the complete response."
)


class FactTool(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,39}$")
    description: str = Field(min_length=1, max_length=200)
    result: str = Field(min_length=1, max_length=500)


class ToolRequest(BaseModel):
    tool_call: str = Field(pattern=r"^[a-z][a-z0-9_]{1,39}$")
    tool_addition: FactTool | None = None


def load_dotenv(path):
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            os.environ.setdefault(key, value.strip().strip("\"'"))


class World:
    def __init__(self, tool_log_path=None):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.model = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-5.4-mini"),
            api_key=self.api_key or "missing-api-key",
            temperature=0.8,
            max_completion_tokens=512,
        ).with_structured_output(ToolRequest)
        self.tools = ToolRegistry(tool_log_path)
        self.history = []

    def act(self, player_input):
        if not self.api_key:
            return "Set OPENAI_API_KEY in the root .env file.", "none"

        prompt = json.dumps({
            "history": self.history,
            "player_action": player_input,
            "available_tools": self.tools.catalog(),
        }, ensure_ascii=False)
        try:
            request = self.model.invoke([
                ("system", WORLD_PROMPT),
                ("human", prompt),
            ])
        except Exception as exc:
            return f"World error: {type(exc).__name__}: {exc}", "none"

        if not isinstance(request, ToolRequest):
            return "World error: the model returned an invalid tool request.", "none"

        addition = request.tool_addition
        if addition is not None:
            if request.tool_call != addition.name:
                return "World error: the created tool name did not match its call.", "none"
            if not self.tools.has_tool(addition.name):
                try:
                    self.tools.register_fixed_result(
                        addition.name,
                        addition.description,
                        addition.result,
                    )
                except ValueError as exc:
                    return f"World error: {exc}", "none"

        if not self.tools.has_tool(request.tool_call):
            return f"World error: '{request.tool_call}' is not an available tool.", "none"

        result = self.tools.result(request.tool_call)
        self.history.extend([
            {"speaker": "Player", "text": player_input},
            {"speaker": "Tool", "name": request.tool_call, "text": result},
        ])
        self.history = self.history[-40:]
        return result, request.tool_call


def run():
    world = World()
    print("World sandbox — no NPC narrator. Type /exit to stop.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            break
        if not text:
            continue
        if text.lower() in ("/exit", "/quit"):
            print("Session ended.")
            break
        result, tool_name = world.act(text)
        if tool_name != "none":
            print(f"[TOOL: {tool_name}]")
        print("WORLD: " + result)


if __name__ == "__main__":
    run()
