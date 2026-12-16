import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class FactTool:
    name: str
    description: str
    scope: str
    result: str


class ToolRegistry:
    def __init__(self, log_path=None):
        self.log_path = (
            Path(log_path)
            if log_path is not None
            else Path(__file__).resolve().parent / "runtime-tools.jsonl"
        )
        self._tools = {}
        self._load()

    def _load(self):
        if not self.log_path.exists():
            return
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry["kind"] != "fixed_result" or entry["name"] in self._tools:
                continue
            scope = entry.get("scope")
            if not scope:
                scope = entry["name"].removeprefix("world_")
            self._tools[entry["name"]] = FactTool(
                entry["name"],
                entry["description"],
                scope,
                entry["result"],
            )

    def register_fixed_result(self, name, description, scope, result):
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{1,39}", name):
            raise ValueError("Tool names must be 2-40 lowercase letters, digits, or underscores.")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("Tool descriptions cannot be empty.")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("Tool scopes cannot be empty.")
        if not isinstance(result, str) or not result.strip():
            raise ValueError("Tool results cannot be empty.")
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")

        entry = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "name": name,
            "description": description,
            "scope": scope,
            "kind": "fixed_result",
            "result": result,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._tools[name] = FactTool(name, description, scope, result)

    def has_tool(self, name):
        return name in self._tools

    def result(self, name):
        try:
            return self._tools[name].result
        except KeyError as exc:
            raise ValueError(f"Tool '{name}' is not registered.") from exc

    def scope(self, name):
        try:
            return self._tools[name].scope
        except KeyError as exc:
            raise ValueError(f"Tool '{name}' is not registered.") from exc

    def catalog(self):
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "scope": tool.scope,
                "result": tool.result,
            }
            for tool in self._tools.values()
        ]
