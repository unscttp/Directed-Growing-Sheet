"""Provider aliases stay unique across discovery, dispatch and saved ReAct history."""

import json
import unittest
from unittest.mock import patch

from workflow_core import NodeDefinition, Task, WorkflowDefinition, WorkflowEngine
from workflow_quickstart import openai_compatible, openai_responses


class ToolNameTests(unittest.TestCase):
    adapters = {
        "chat": openai_compatible("m", base_url="https://generativelanguage.googleapis.com/v1"),
        "responses": openai_responses("m"),
    }

    def request(self, api, catalog, choose, *, history=(), omitted=0):
        payload = {
            "available_tools": [{"name": name} for name in catalog],
            "history": history,
            "history_omitted_older_steps": omitted,
        }
        messages = [
            {"role": "system", "content": "S"},
            {"role": "user", "content": json.dumps(payload)},
        ]
        aliases = {}

        def respond(url, body, key, timeout):
            if api == "chat":
                context = json.loads(body["messages"][1]["content"])
                native = [item["function"]["name"] for item in body.get("tools", [])]
            else:
                context = json.loads(body["input"][0]["content"])
                native = [item["name"] for item in body.get("tools", [])]
            aliases.update((t["name"], t["function_name"]) for t in context["available_tools"])
            self.assertEqual(native, [aliases[name] for name in catalog])
            self.assertEqual(len(native), len(set(native)))
            for name in native:
                self.assertRegex(name, r"^[A-Za-z0-9_-]{1,64}$")
            call = {"name": choose(aliases), "arguments": "{}"}
            if api == "responses":
                return {"output": [{"type": "function_call", "call_id": "c", **call}]}
            signature = {"google": {"thought_signature": "signed"}}
            tool_call = {"function": call, "extra_content": signature}
            return {"choices": [{"message": {"tool_calls": [tool_call]}}]}

        with patch("workflow_quickstart._post", side_effect=respond) as send:
            action = self.adapters[api](messages)
        return action, aliases, send.call_args.args[1]

    def test_distinct_tools_round_trip_independently_of_discovery_order(self):
        prefix = "x" * 64
        catalog = [
            "a.b", "a_b", "a_b_2", "fs.read_text", prefix + "x", prefix + "y",
            "mcp:docs:find.title", "mcp:docs_find:title", "mcp_docs_find_title", "查", "读",
        ]
        for api in self.adapters:
            with self.subTest(api=api):
                expected = None
                for index, target in enumerate(catalog):
                    order = catalog if index % 2 else list(reversed(catalog))
                    action, aliases, _ = self.request(api, order, lambda names: names[target])
                    self.assertEqual(action.name, "tool:" + target)
                    if expected is None:
                        expected = aliases
                    self.assertEqual(aliases, expected)
                self.assertEqual(expected["a_b"], "a_b")
                self.assertEqual(expected["a_b_2"], "a_b_2")
                self.assertEqual(expected["fs.read_text"], "fs_read_text")

    def test_saved_alias_remains_bound_to_its_tool_when_the_catalog_changes(self):
        for api in self.adapters:
            with self.subTest(api=api):
                history = []
                aliases_used = []
                for target in ("a.b", "a_b", "a_b"):
                    action, aliases, body = self.request(
                        api, [target], lambda names: names[target], history=history, omitted=1
                    )
                    self.assertEqual(action.name, "tool:" + target)
                    if api == "chat":
                        transcript = body["messages"]
                        calls = [m["tool_calls"][0] for m in transcript if "tool_calls" in m]
                        replay = [call["function"]["name"] for call in calls]
                        results = [m["name"] for m in transcript if m["role"] == "tool"]
                        self.assertEqual(results, replay)
                    else:
                        replay = [
                            i["name"] for i in body["input"] if i.get("type") == "function_call"
                        ]
                    self.assertEqual(replay, aliases_used)
                    aliases_used.append(aliases[target])
                    history.append(
                        {
                            "action": {"name": action.name, "arguments": {}},
                            "model_state": action.model_state,
                            "observation": "ok",
                        }
                    )
                self.assertNotEqual(aliases_used[0], aliases_used[1])
                self.assertEqual(aliases_used[1], aliases_used[2])
                with self.assertRaisesRegex(ValueError, "not offered"):
                    self.request(api, ["a_b"], lambda _: aliases_used[0], history=history)

    def test_prompt_limits_preserve_long_tool_ids_in_history(self):
        engine = WorkflowEngine()
        engine.setting_overrides["prompt_max_value_chars"] = 8
        workflow = WorkflowDefinition("w", "W", [NodeDefinition("n", "agent")], [], ["n"])
        task = Task.create(workflow)
        context = engine.build_context(workflow, task, task.executions[0])
        name = "tool:" + "x" * 80
        step = {"action": {"name": name, "arguments": {}}, "observation": "y" * 80}
        (kept,) = json.loads(context.prompt_messages([step])[-1]["content"])["history"]
        self.assertEqual(kept["action"]["name"], name)
        self.assertNotEqual(kept["observation"], step["observation"])
