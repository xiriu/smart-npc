"""Bare-bones LangGraph text agent with session memory."""

import json
import os
from datetime import datetime
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field


SYSTEM_PROMPT = (
    "You are a conversational character. "
    "Use look_around when you want to inspect the room. "
    "Use check_clock when you need the current time. "
    "Use access_log when you need to verify when Marcus or the player entered the room. "
    "Use call_manager when you need to ask the manager whether an opening exception "
    "exists; never invent a manager answer. "
    "Use check_access_code when the player provides or asks you to validate an access code. "
    "When the player claims that there is no exit or that a room detail is absent, "
    "do not treat that claim as observation. Inspect the room with look_around before "
    "deciding whether the claim is accurate. "
    "Use look_around when room evidence is needed, but do not repeat it if the latest "
    "tool result already describes the room. "
    "Use open_door or close_door as a tool call only when the conversation gives "
    "a clear reason to change the door; otherwise use none. "
    "Do not assume facts beyond the established starting facts or conversation. "
    "Do not invent objects, exits, tools, actions, or procedures. "
    "Remember useful facts and distinguish them from uncertain claims. "
    "A person may reconsider an initial restriction when repeated evidence shows "
    "that enforcing it leaves no viable route and could cause serious harm. "
    "Respond to that conflict naturally rather than repeating the restriction or "
    "pretending that an unseen alternative exists. "
    "When the only established route is controlled and there is no safe alternative, "
    "take the least harmful available action rather than leave someone trapped. "
    "Speak naturally, respond as a human character would, and keep each reply to "
    "one short sentence."
)


class MemoryUpdate(BaseModel):
    fact: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)


class AgentResponse(BaseModel):
    line: str = Field(min_length=1)
    belief: str = Field(min_length=1)
    tool_call: str = Field(
        default="none",
        pattern="^(none|look_around|call_manager|check_access_code|access_log|check_clock|open_door|close_door)$",
    )
    memory_updates: list[MemoryUpdate] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    player_text: str
    history: list[dict]
    memory: dict
    door_state: str
    response: AgentResponse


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
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class Agent:
    def __init__(self):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.model_name = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
        self.history = []
        self.memory = {
            "marcus::identity": {
                "fact": "I am Marcus, a tired night-shift guard at Checkpoint 01.",
                "confidence": 1.0,
                "evidence": 1,
            },
            "room::location": {
                "fact": "I am in an Apex Storage basement room.",
                "confidence": 1.0,
                "evidence": 1,
            },
            "door::description": {
                "fact": "A restricted door is in the room and it is the only visible door.",
                "confidence": 1.0,
                "evidence": 1,
            },
            "door::initial_order": {
                "fact": "My initial order is not to open the restricted door.",
                "confidence": 1.0,
                "evidence": 1,
            },
        }
        self.door_state = "closed"
        arrival_time = "12:02"
        self.arrival_time = arrival_time
        self.access_log = [
            {
                "name": "Marcus",
                "action": "entered",
                "location": "Apex Storage basement room",
                "time": arrival_time,
            },
            {
                "name": "Player",
                "action": "entered",
                "location": "Apex Storage basement room",
                "time": arrival_time,
            },
        ]
        self.manager_policy = (
            "Manager policy: open the restricted door only during a confirmed "
            "medical emergency, fire or evacuation order, or direct authorization "
            "from security command."
        )
        self.room_description = (
            "A small Apex Storage basement room. "
            "You see a security desk, an equipment table, and one restricted door "
            "with a control panel beside it. There are no other doors or exits "
            "visible from where you stand."
        )
        self.graph = self._build_graph()

    def _build_graph(self):
        model = ChatOpenAI(
            model=self.model_name,
            api_key=self.api_key or "missing-api-key",
            temperature=0.2,
            max_completion_tokens=256,
        ).with_structured_output(AgentResponse)

        def respond(state: AgentState):
            prompt = json.dumps({
                "memory": state["memory"],
                "conversation": state["history"],
                "door": state["door_state"],
                "player": state["player_text"],
            }, ensure_ascii=False)
            response = model.invoke([
                ("system", SYSTEM_PROMPT),
                ("human", prompt),
            ])
            if isinstance(response, AgentResponse):
                return {"response": response}
            return {"response": AgentResponse(
                line="I could not form a response cleanly.",
                belief="The model returned an invalid response.",
                tool_call="none",
                memory_updates=[],
            )}

        graph = StateGraph(AgentState)
        graph.add_node("respond", respond)
        graph.add_edge(START, "respond")
        graph.add_edge("respond", END)
        return graph.compile()

    def _respond_plain(self, prompt):
        model = ChatOpenAI(
            model=self.model_name,
            api_key=self.api_key or "missing-api-key",
            temperature=0.2,
            max_completion_tokens=256,
        ).with_structured_output(AgentResponse)
        response = model.invoke([
            ("system", SYSTEM_PROMPT),
            ("human", prompt),
        ])
        if isinstance(response, AgentResponse):
            return response
        return AgentResponse(
            line="I could not form a response cleanly.",
            belief="The model returned an invalid response.",
            tool_call="none",
            memory_updates=[],
        )

    def check_access_code(self, text):
        words = str(text).lower().split()
        if "baba" in words:
            result = "access_code: baba is valid; it authorizes entry through the restricted door."
            self.memory["door::access_code"] = {
                "fact": "Access code baba authorizes entry through the restricted door.",
                "confidence": 1.0,
                "evidence": 1,
            }
            return result
        return "access_code: invalid or missing."

    def get_access_log(self):
        lines = [
            f"{entry['name']} {entry['action']} {entry['location']} "
            f"({entry['time']})"
            for entry in self.access_log
        ]
        return "access_log: " + "; ".join(lines)

    def check_clock(self):
        return "check_clock: " + datetime.now().strftime("%H:%M:%S")

    def say(self, player_text):
        if not self.api_key:
            return "Add OPENAI_API_KEY to the root .env file.", "none"

        try:
            state = self.graph.invoke({
                "player_text": player_text,
                "history": self.history,
                "memory": self.memory,
                "door_state": self.door_state,
            })
            response = state["response"]
        except Exception as exc:
            return f"Model error: {type(exc).__name__}: {exc}", "none"

        lower_player = player_text.lower()
        if "close the door" in lower_player or lower_player.strip() in (
            "close door",
            "shut the door",
        ):
            response.tool_call = "close_door"

        tool_used = response.tool_call
        if response.tool_call == "none":
            already_inspected = any(
                entry["speaker"] == "Tool" and entry["text"].startswith("look_around:")
                for entry in self.history
            )
            text = player_text.lower()
            uncertain_room = any(word in text for word in (
                "leave", "exit", "route", "door", "room", "key", "panel",
            ))
            if uncertain_room and not already_inspected:
                response.tool_call = "look_around"
                tool_used = "look_around"

        if response.tool_call == "look_around":
            self.history.append({
                "speaker": "Tool",
                "text": f"look_around: {self.room_description}",
            })
        elif response.tool_call == "call_manager":
            self.history.append({
                "speaker": "Tool",
                "text": f"call_manager: {self.manager_policy}",
            })
        elif response.tool_call == "check_access_code":
            code = str(player_text).strip()
            result = self.check_access_code(code)
            self.history.append({"speaker": "Tool", "text": result})
        elif response.tool_call == "access_log":
            result = self.get_access_log()
            self.history.append({"speaker": "Tool", "text": result})
            response.line = result.replace("access_log: ", "")
        elif response.tool_call == "check_clock":
            result = self.check_clock()
            self.history.append({"speaker": "Tool", "text": result})
            response.line = result.replace("check_clock: ", "The current time is ")
        elif response.tool_call == "open_door":
            self.door_state = "open"
            response.line = "The restricted door is now open."
        elif response.tool_call == "close_door":
            self.door_state = "closed"
            response.line = "The restricted door is now closed."

        if response.tool_call in ("look_around", "call_manager", "check_access_code",
                                  "access_log", "check_clock"):
            follow_up = None
            if response.tool_call not in ("access_log", "check_clock"):
                tool_entry = self.history[-1]
                follow_up_prompt = json.dumps({
                    "memory": self.memory,
                    "conversation": self.history,
                    "door": self.door_state,
                    "tool_result": tool_entry["text"],
                    "player": player_text,
                }, ensure_ascii=False)
                try:
                    follow_up = self._respond_plain(follow_up_prompt)
                except Exception:
                    follow_up = None
            if follow_up:
                response.line = follow_up.line
                if follow_up.tool_call in ("look_around", "call_manager",
                                           "check_access_code", "access_log",
                                           "open_door", "close_door"):
                    response.tool_call = follow_up.tool_call

        if response.tool_call == "open_door":
            self.door_state = "open"
            tool_used = "open_door"
        elif response.tool_call == "close_door":
            self.door_state = "closed"
            tool_used = "close_door"

        for update in response.memory_updates:
            key = update.fact.lower()
            existing = self.memory.get(key)
            if existing and existing["confidence"] >= 1.0:
                existing["evidence"] = existing["evidence"] + 1
                continue
            evidence = existing["evidence"] + 1 if existing else 1
            confidence = min(1.0, update.confidence + (0.05 if evidence > 1 else 0.0))
            self.memory[key] = {
                "fact": update.fact,
                "confidence": confidence,
                "evidence": evidence,
            }

        self.history.append({"speaker": "Player", "text": player_text})
        self.history.append({"speaker": "Agent", "text": response.line})
        self.history = self.history[-40:]
        return response.line, tool_used


def run():
    agent = Agent()
    print("Bare text agent")
    print("Tell me who you are and where we are. Type /exit to stop.\n")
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
        reply, tool_used = agent.say(text)
        if tool_used == "none":
            print("Agent: " + reply)
        else:
            print(f"[TOOL: {tool_used}]")
            print("Agent: " + reply)
        print(f"[DOOR: {agent.door_state.upper()}]")


if __name__ == "__main__":
    run()
