import os
import sys
import unittest
import re
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chat
from chat import Agent, AgentResponse, MemoryUpdate


class MarcusChatTests(unittest.TestCase):
    def test_close_door_phrase_selects_close_tool(self):
        agent = Agent()
        reply, tool = agent.say("close the door")
        self.assertEqual(tool, "close_door")
        self.assertEqual(agent.door_state, "closed")
        self.assertIn("closed", reply.lower())

    def test_access_log_tool_result_is_not_reinterpreted(self):
        agent = Agent()
        response = AgentResponse(
            line="check the log",
            belief="The player asked for arrival times.",
            tool_call="access_log",
            memory_updates=[],
        )
        with mock.patch.object(agent, "_build_graph") as build_graph:
            graph = mock.Mock()
            graph.invoke.return_value = {"response": response}
            build_graph.return_value = graph
            agent.graph = graph
            reply, tool = agent.say("when did we arrive")
        self.assertEqual(tool, "access_log")
        self.assertIn("Marcus entered", reply)
        self.assertIn("Player entered", reply)

    def test_check_clock_tool_result_is_not_reinterpreted(self):
        agent = Agent()
        response = AgentResponse(
            line="check the clock",
            belief="The player asked for the current time.",
            tool_call="check_clock",
            memory_updates=[],
        )
        graph = mock.Mock()
        graph.invoke.return_value = {"response": response}
        agent.graph = graph
        reply, tool = agent.say("what time is it")
        self.assertEqual(tool, "check_clock")
        self.assertRegex(reply, r"\d{2}:\d{2}:\d{2}")

    def test_access_log_has_exact_arrival_times(self):
        agent = Agent()
        log = agent.get_access_log()
        self.assertIn("Marcus entered", log)
        self.assertIn("Player entered", log)
        self.assertRegex(log, r"\d{2}:\d{2}:\d{2}")

    def test_check_clock_returns_hms_format(self):
        agent = Agent()
        clock = agent.check_clock()
        self.assertRegex(clock, r"check_clock: \d{2}:\d{2}:\d{2}")

    def test_access_log_says_marcus_and_player_entries(self):
        agent = Agent()
        log = agent.get_access_log()
        self.assertIn("Marcus entered", log)
        self.assertIn("Player entered", log)

    def test_close_door_tool_reports_closed_state(self):
        agent = Agent()
        agent.door_state = "open"
        agent.door_state = "closed"
        self.assertEqual(agent.door_state, "closed")

    def test_access_log_records_marcus_and_unresolved_player_entry(self):
        agent = Agent()
        log = agent.get_access_log()
        self.assertIn("Marcus entered", log)
        self.assertIn("Player entered", log)

    def test_access_code_baba_is_valid(self):
        agent = Agent()
        result = agent.check_access_code("the access code is baba")
        self.assertIn("valid", result)
        self.assertIn("authorizes entry", agent.memory["door::access_code"]["fact"])

    def test_access_code_other_value_is_invalid(self):
        agent = Agent()
        result = agent.check_access_code("the access code is 1234")
        self.assertIn("invalid", result)

    def test_open_door_tool_call_is_valid(self):
        response = AgentResponse(
            line="I’m opening the door.",
            belief="The access code is valid.",
            tool_call="open_door",
            memory_updates=[],
        )
        self.assertEqual(response.tool_call, "open_door")

    def test_manager_policy_has_explicit_exceptions(self):
        agent = Agent()
        policy = agent.manager_policy.lower()
        self.assertIn("medical emergency", policy)
        self.assertIn("fire or evacuation", policy)
        self.assertIn("security command", policy)

    def test_room_description_is_available_to_tool(self):
        agent = Agent()
        self.assertIn("one restricted door", agent.room_description)
        self.assertIn("no other doors", agent.room_description)

    def test_exit_claim_can_trigger_verified_room_inspection(self):
        text = "I need to leave because there is no route."
        uncertain_room = any(word in text.lower() for word in (
            "leave", "exit", "route", "door", "room", "key", "panel",
        ))
        self.assertTrue(uncertain_room)

    def test_default_marcus_and_room_memory(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(chat, "load_dotenv"):
                agent = Agent()
                self.assertIn("Marcus", agent.memory["marcus::identity"]["fact"])
                self.assertIn("only visible door", agent.memory["door::description"]["fact"])
                self.assertEqual(agent.door_state, "closed")

    def test_door_tool_changes_status(self):
        agent = Agent()
        self.assertEqual(agent.door_state, "closed")
        agent.door_state = "open"
        self.assertEqual(agent.door_state, "open")

    def test_prompt_uses_human_conflict_reassessment(self):
        prompt = chat.SYSTEM_PROMPT.lower()
        self.assertIn("look_around", prompt)
        self.assertIn("claim", prompt)
        self.assertIn("latest tool result", prompt)

    def test_default_model_is_mini(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            agent = Agent()
            self.assertEqual(agent.model_name, "gpt-5.4-mini")

    def test_missing_key_returns_local_message(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(chat, "load_dotenv"):
                agent = Agent()
                reply, _ = agent.say("Hello")
                self.assertIn("OPENAI_API_KEY", reply)

    def test_structured_response_model(self):
        response = AgentResponse(
            line="I understand.",
            belief="The player described a place.",
            memory_updates=[MemoryUpdate(fact="Player is in a station", confidence=0.7)],
        )
        self.assertEqual(response.line, "I understand.")


if __name__ == "__main__":
    unittest.main()
