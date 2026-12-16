import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chat import FactTool, ToolRequest, World, WORLD_PROMPT


class WorldTests(unittest.TestCase):
    def test_creates_a_fact_then_reuses_it_from_the_tool_catalog(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "runtime-tools.jsonl"
            world = World(tool_log_path=log_path)
            world.api_key = "test-key"
            world.model = mock.Mock()
            world.model.invoke.side_effect = [
                ToolRequest(
                    tool_call="look_over_ridge",
                    scope="terrain_beyond_ridge",
                    tool_addition=FactTool(
                        name="look_over_ridge",
                        description="Describe the terrain beyond the ridge.",
                        scope="terrain_beyond_ridge",
                        result="A narrow river cuts through a pine-filled valley below.",
                    ),
                ),
                ToolRequest(
                    tool_call="look_over_ridge",
                    scope="terrain_beyond_ridge",
                ),
            ]

            first_result, first_tool = world.act("Look over the ridge.")
            second_result, second_tool = world.act("What did I see beyond the ridge?")

            self.assertEqual(first_tool, "look_over_ridge")
            self.assertEqual(second_tool, "look_over_ridge")
            self.assertEqual(first_result, second_result)
            prompts = [
                json.loads(call.args[0][1][1])
                for call in world.model.invoke.call_args_list
            ]
            self.assertEqual(prompts[0]["available_tools"], [])
            self.assertEqual(
                prompts[1]["available_tools"][0]["result"],
                "A narrow river cuts through a pine-filled valley below.",
            )
            self.assertEqual(len(log_path.read_text(encoding="utf-8").splitlines()), 1)

    def test_saved_facts_load_after_restart_and_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "runtime-tools.jsonl"
            first = World(tool_log_path=log_path)
            first.tools.register_fixed_result(
                "rusted_gate",
                "Describe the gate at the creek.",
                "gate_condition",
                "The gate is chained shut with a brass padlock.",
            )

            restarted = World(tool_log_path=log_path)
            restarted.api_key = "test-key"
            restarted.model = mock.Mock()
            restarted.model.invoke.return_value = ToolRequest(
                tool_call="rusted_gate",
                scope="gate_condition",
                tool_addition=FactTool(
                    name="rusted_gate",
                    description="Describe the gate at the creek.",
                    scope="gate_condition",
                    result="The gate is open.",
                ),
            )

            result, tool_name = restarted.act("Check the gate again.")

            self.assertEqual(tool_name, "rusted_gate")
            self.assertEqual(result, "The gate is chained shut with a brass padlock.")
            self.assertEqual(len(log_path.read_text(encoding="utf-8").splitlines()), 1)

    def test_scope_mismatch_creates_a_new_fact_tool(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "runtime-tools.jsonl"
            log_path.write_text(
                json.dumps({
                    "name": "world_start_location",
                    "description": "Describe the starting area.",
                    "kind": "fixed_result",
                    "result": "You are in a small stone chamber.",
                }) + "\n",
                encoding="utf-8",
            )
            world = World(tool_log_path=log_path)
            world.api_key = "test-key"
            world.model = mock.Mock()
            world.model.invoke.side_effect = [
                ToolRequest(
                    tool_call="world_start_location",
                    scope="container_contents",
                ),
                ToolRequest(
                    tool_call="inspect_container",
                    scope="container_contents",
                    tool_addition=FactTool(
                        name="inspect_container",
                        description="Describe the contents of the container.",
                        scope="container_contents",
                        result="The container holds a tarnished silver key.",
                    ),
                ),
            ]

            result, tool_name = world.act("What's inside the container?")

            self.assertEqual(tool_name, "inspect_container")
            self.assertEqual(result, "The container holds a tarnished silver key.")
            self.assertEqual(
                world.tools.scope("world_start_location"),
                "start_location",
            )
            self.assertIn(
                "requested scope is 'container_contents'",
                json.loads(world.model.invoke.call_args_list[1].args[0][1][1])[
                    "correction"
                ],
            )
            self.assertEqual(len(log_path.read_text(encoding="utf-8").splitlines()), 2)

    def test_world_response_is_tool_only_and_has_no_npc_persona(self):
        self.assertIn("You are the world, not a character", WORLD_PROMPT)
        self.assertIn("tool result itself is the complete response", WORLD_PROMPT)
        self.assertFalse(hasattr(ToolRequest, "line"))


if __name__ == "__main__":
    unittest.main()
