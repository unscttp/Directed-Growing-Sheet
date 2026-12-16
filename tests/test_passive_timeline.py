"""The passive timeline is a read-only, timestamp-ordered view of objective events."""

import json
import tempfile
import unittest
from pathlib import Path

from workflow_core import (
    AllowanceSet,
    NodeDefinition,
    NodeResult,
    ReActAction,
    Task,
    WorkflowDefinition,
    WorkflowEngine,
    create_engine,
    record_event,
    task_memory,
)
from workflow_logging import context_memory
from workflow_settings import load_settings

START = "2025-01-01T10:00:00Z"
END = "2025-01-01T10:15:00Z"


class PassiveTimelineTests(unittest.TestCase):
    def setUp(self):
        self.node = NodeDefinition("review", "agent", outputs={"answer": "/decision"})
        self.workflow = WorkflowDefinition("w", "W", [self.node], [], ["review"])
        self.task = Task.create(self.workflow)
        self.task.events[0]["timestamp"] = START
        self.engine = WorkflowEngine()

    def context(self):
        return self.engine.build_context(self.workflow, self.task, self.task.executions[0])

    def add(self, when, kind, **details):
        record_event(self.task, kind, details, self.task.executions[0])
        event = self.task.events[-1]
        event["timestamp"] = when
        return event

    def test_order_calls_changes_and_latest_window(self):
        last = self.add("2025-01-01T10:04:59.999999Z", "action.requested", action="review")
        first = self.add(
            "2025-01-01T11:00:01+01:00",
            "tool.requested",
            action="tool:fs.write_text",
            arguments={"content": "old raw text"},
        )
        first["task_id"] = "merged-source"
        first["sequence"] = 0
        self.add("2025-01-01T10:00:02Z", "tool.executing", call_id=first["id"])
        self.add("2025-01-01T10:00:03Z", "file.accessed", operation="fs.write_text", path="a.txt")
        self.add("2025-01-01T10:00:04Z", "tool.completed", call_id=first["id"])
        self.add("2025-01-01T10:00:05Z", "file.accessed", operation="fs.read_text", path="b.txt")
        self.add("2025-01-01T10:00:06Z", "tool.requested", action="tool:fs.write_text")
        latest = self.add("2025-01-01T10:05:00Z", "edge.entered", edge_id="yes")
        original = self.task.to_dict()
        memory = task_memory(self.task)
        old, new = memory["objective_memory"]["index"]
        self.assertEqual(old["end"], new["start"])
        self.assertEqual(old["calls"], {"tool:fs.write_text": 2, "review": 1})
        self.assertEqual(old["first_call"]["id"], first["id"])
        self.assertEqual(old["last_call"]["id"], last["id"])
        self.assertEqual(old["event_counts"]["tool.executing"], 1)
        self.assertEqual(
            old["changes"], [{"operation": "fs.write_text", "target": "a.txt", "count": 1}]
        )
        self.assertIsNone(new["first_call"])
        self.assertIsNone(new["last_call"])
        self.assertEqual(memory["events"], [latest])
        self.assertNotIn("old raw text", json.dumps(memory))
        memory["events"][0]["details"].clear()
        old["first_call"].clear()
        self.assertEqual(self.task.to_dict(), original)

    def test_exact_query_offsets_ties_and_private_tool_config(self):
        a = self.add("2025-01-01T10:04:45Z", "action.requested", action="audit")
        b = self.add("2025-01-01T10:04:45Z", "tool.executing", tool={"config": {"key": "hidden"}})
        c = self.add("2025-01-01T10:05:15Z", "edge.entered", edge_id="ok")
        self.add("2025-01-01T10:05:16Z", "outside")
        args = {"start": "2025-01-01T11:04:45+01:00", "end": "2025-01-01T10:05:16Z"}
        result = self.context().use_tool("memory.query", args)
        ids = [a["id"], b["id"], c["id"]]
        self.assertEqual([event["id"] for event in result["events"]], ids)
        self.assertNotIn("hidden", json.dumps(result))
        result["events"][0]["details"].clear()
        self.assertEqual(a["details"]["action"], "audit")
        receipt = next(e for e in self.task.events if e["type"] == "tool.completed")
        self.assertEqual(receipt["details"]["result"]["event_ids"], ids)
        self.assertNotIn("events", receipt["details"]["result"])
        index = self.context().use_tool("memory.query", {**args, "view": "index"})["index"]
        self.assertEqual([row["event_count"] for row in index], [2, 1])
        self.assertEqual(index[0]["start"], result["start"])
        self.assertEqual(index[-1]["end"], result["end"])

    def test_pages_freeze_membership_across_appends_and_jsonl_restore(self):
        self.add("2025-01-01T10:06:00Z", "application.changed", value=1)
        self.add("2025-01-01T10:07:00Z", "application.changed", value=2)
        expected = [event["id"] for event in self.task.events]
        self.engine.setting_overrides["prompt_max_events"] = 1
        args = {"start": START, "end": "2099-01-01T00:00:00Z"}
        page = self.context().use_tool("memory.query", args)
        self.assertEqual(page["total"], 3)
        self.add("2025-01-01T10:01:00Z", "late.arrival")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "task.json"
            self.task.save(path)
            self.task = Task.load(path)
        seen = []
        for _ in expected:
            seen.extend(e["id"] for e in page["events"])
            if page["next"] is None:
                break
            page = self.context().use_tool("memory.query", page["next"])
        self.assertIsNone(page["next"])
        self.assertEqual(seen, expected)
        self.assertEqual(len([e for e in self.task.events if e["type"] == "tool.completed"]), 3)

    def test_query_is_available_to_the_model_and_subject_to_allowances(self):
        self.add("2025-01-01T10:01:00Z", "application.fact", text="prior evidence")
        with tempfile.TemporaryDirectory() as folder:
            self.engine = create_engine(folder)
            self.node.allowance = "safe-default"
            self.engine.setting_overrides["prompt_max_value_chars"] = 8
            prompts = []

            def model(messages):
                payload = json.loads(messages[-1]["content"])
                prompts.append(payload)
                if len(prompts) == 1:
                    args = {"start": START, "end": END, "limit": 1}
                    return ReActAction("tool:memory.query", args)
                page = payload["history"][-1]["observation"]
                if len(prompts) == 2:
                    return ReActAction("tool:memory.query", page["next"])
                return NodeResult(values={"answer": page["events"][0]["id"]})

            self.engine.register_llm("agent", model, memory_writer=False)
            result = self.engine.run_execution(self.workflow, self.task, self.task.executions[0])
            self.assertEqual(result.status, "completed", result.error)
            self.assertEqual(self.task.data["decision"], self.task.events[1]["id"])
            self.assertIn("memory.query", [t["name"] for t in prompts[0]["available_tools"]])
            self.assertNotIn("prior evidence", json.dumps(prompts[0]))
            self.node.allowance = "none"
            self.engine.allowances.register(AllowanceSet("none", []))
            self.assertEqual(self.context().prompt_context["available_tools"], [])
            with self.assertRaises(PermissionError):
                self.context().use_tool("memory.query", {"start": START, "end": END})

    def test_window_setting_budget_and_checkpoint_scope(self):
        first = self.task.events[0]
        for minute in (1, 2, 3):
            self.add(f"2025-01-01T10:0{minute}:00Z", "tool.requested", action="tool:read")
        with tempfile.TemporaryDirectory() as folder:
            settings = Path(folder) / "settings.json"
            settings.write_text('{"passive_window_seconds": 300}')
            self.engine = WorkflowEngine(memory_settings_path=settings)
            context = self.context()
            self.assertEqual(len(context_memory(context)["objective_memory"]["index"]), 1)
            settings.write_text('{"passive_window_seconds": 60, "prompt_budget_chars": 600}')
            directory = context_memory(context)["objective_memory"]
            self.assertGreater(directory["omitted_windows"], 0)
            self.assertEqual(directory["index"][-1]["start"], directory["expanded_start"])
            self.assertEqual(directory["omitted_windows"] + len(directory["index"]), 4)
            args = {"start": directory["start"], "end": directory["end"], "view": "index"}
            page = context.use_tool("memory.query", args)
            self.assertEqual(page["total"], 4)
            self.assertEqual(page["index"][0]["start"], directory["start"])
            self.assertIsNotNone(page["next"])
            evidence = context_memory(context, events=[first])
            self.assertEqual(evidence["events"], [first])
            self.assertNotIn("index", evidence["objective_memory"])
            for invalid in (True, 0, -1, 0.5, "30"):
                with self.assertRaises(ValueError):
                    load_settings(settings, {"passive_window_seconds": invalid})

    def test_actual_data_changes_and_invalid_queries(self):
        for answer in ("yes", "yes", "no"):
            self.engine.apply_result(
                self.task, self.node, self.task.executions[0], NodeResult(values={"answer": answer})
            )
        changes = [e for e in self.task.events if e["type"].startswith("data.")]
        self.assertEqual([e["type"] for e in changes], ["data.created", "data.updated"])
        self.assertEqual(changes[0]["details"]["path"], "/decision")
        for extra in (
            {"start": END}, {"end": "invalid"}, {"start": "2025-01-01T10:00:00"},
            {"view": "write"}, {"limit": False}, {"task_id": "other"},
            {"cursor": {"through": "missing", "offset": 0}},
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.context().use_tool("memory.query", {"start": START, "end": END, **extra})
