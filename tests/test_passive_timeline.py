"""The passive timeline is a read-only, timestamp-ordered view of objective events."""

import json
import tempfile
import unittest
from pathlib import Path

from workflow_core import (
    AllowanceSet,
    NodeDefinition,
    NodeResult,
    ObservedBrowser,
    ReActAction,
    Task,
    TaskExecution,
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

    def test_order_calls_changes_and_one_recent_event(self):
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
        memory = task_memory(self.task, recent_events=1)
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

    def test_query_is_separate_from_node_and_parent_allowances(self):
        self.add("2025-01-01T10:01:00Z", "application.fact", text="prior evidence")
        with tempfile.TemporaryDirectory() as folder:
            self.engine = create_engine(folder)
            self.node.allowance = "safe-default"
            self.engine.setting_overrides.update(prompt_max_value_chars=8, passive_recent_events=1)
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
            self.assertNotIn("memory.query", [t["name"] for t in prompts[0]["available_tools"]])
            self.assertEqual([t["name"] for t in prompts[0]["essential_tools"]], ["memory.query"])
            self.assertNotIn("prior evidence", json.dumps(prompts[0]))
            self.node.allowance = "none"
            self.engine.allowances.register(AllowanceSet("none", []))
            self.engine.graph_permission_ceilings = [(self.context(), None)]
            self.engine.allowance_check = lambda *args: self.fail("Unexpected policy call")
            ctx = self.context()
            self.assertEqual(ctx.prompt_context["available_tools"], [])
            self.assertEqual(ctx.prompt_context["essential_tools"][0]["name"], "memory.query")
            self.assertEqual(ctx.use_tool("memory.query", {"start": START, "end": END})["total"], 2)
            with self.assertRaises(PermissionError):
                ctx.use_tool("fs.read_text", {"path": "a.txt"})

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
            self.assertEqual(directory["expanded_start"], "2025-01-01T10:02:00+00:00")
            self.assertEqual(directory["included_events"], 2)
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

    def test_call_and_phase_cuts_are_stable_under_range_queries(self):
        self.engine.setting_overrides.update(
            passive_max_calls=2, passive_phase_events=["custom.phase"], passive_index_fold=0
        )
        first = self.add("2025-01-01T10:00:01Z", "tool.requested", action="tool:one")
        self.add("2025-01-01T10:00:02Z", "tool.completed", call_id=first["id"])
        self.add("2025-01-01T10:00:03Z", "action.requested", action="two")
        self.add("2025-01-01T10:00:04Z", "tool.requested", action="tool:three")
        self.add("2025-01-01T10:00:05Z", "custom.phase")
        self.add("2025-01-01T10:05:00Z", "last")
        ctx = self.context()
        index = context_memory(ctx)["objective_memory"]["index"]
        self.assertEqual([w["boundary"] for w in index], ["time", "calls", "custom.phase", "time"])
        self.assertEqual(index[0]["event_count"], 4)
        args = {"start": "2025-01-01T10:00:02Z", "end": END, "view": "index"}
        clipped = ctx.use_tool("memory.query", args)["index"]
        self.assertEqual(clipped[0]["calls"], {"two": 1})
        self.assertEqual(clipped[1:], index[1:])
        for invalid in ({"passive_max_calls": 0}, {"passive_recent_events": False},
                        {"passive_phase_events": "node.started"}, {"passive_phase_events": [""]},
                        {"passive_index_fold": -1}):
            with self.assertRaises(ValueError):
                load_settings(overrides=invalid)

    def test_recent_limit_and_second_level_directory(self):
        self.engine.setting_overrides.update(passive_index_fold=2)
        for minute in (1, 2, 3, 4):
            self.add(f"2025-01-01T10:0{minute}:00Z", "phase.started")
        for second in range(1, 36):
            self.add(f"2025-01-01T10:04:{second:02}Z", "sample", number=second)
        ctx = self.context()
        memory = context_memory(ctx)
        self.assertEqual([e["details"]["number"] for e in memory["events"]], list(range(6, 36)))
        group, second, recent = memory["objective_memory"]["index"]
        self.assertEqual((group["level"], second["window_count"]), (2, 2))
        self.assertEqual(recent["event_count"], 36)
        self.assertEqual(memory["objective_memory"]["omitted_windows"], 0)
        self.engine.setting_overrides.update(passive_index_fold=0, passive_recent_events=3)
        unfolded = context_memory(ctx)
        self.assertEqual(len(unfolded["events"]), 3)
        self.assertEqual(len(unfolded["objective_memory"]["index"]), 5)
        self.engine.setting_overrides["passive_index_fold"] = 2
        args = {"start": group["start"], "end": group["end"], "view": "index"}
        page = ctx.use_tool("memory.query", args)
        self.assertEqual(page["index"], unfolded["objective_memory"]["index"][:2])

    def test_live_expansion_modes_share_the_index_and_isolate_repeated_nodes(self):
        earlier = self.add(START, "work.before")
        marker = self.add("2025-01-01T10:01:00Z", "memory.checkpoint", name="review")
        # A tie with the checkpoint is resolved by the journal's append order.
        after = self.add(marker["timestamp"], "work.after")
        sibling = TaskExecution.create(self.node.id)
        self.task.executions.append(sibling)
        record_event(self.task, "memory.checkpoint", {"name": "other"}, sibling)
        self.task.events[-1]["timestamp"] = "2025-01-01T10:02:00Z"
        other = self.add("2025-01-01T10:03:00Z", "work.merged")
        other["task_id"] = "merged-source"
        newest = self.add("2025-01-01T10:06:00Z", "work.latest")
        self.add("2025-01-01T10:10:00Z", "llm.started")
        original = self.task.to_dict()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "memory.json")
            path.write_text("{}")
            self.engine = WorkflowEngine(memory_settings_path=path)
            ctx = self.context()
            initial = context_memory(ctx)
            self.assertEqual(initial["objective_memory"]["expand_mode"], "recent")
            self.assertEqual(initial["events"][-2:], [other, newest])
            for mode, expected in (
                ("current_node", [earlier, marker, after, newest]),
                ("since_checkpoint", [after, newest]),
                ("recent", [other, newest]),
            ):
                with self.subTest(mode=mode):
                    path.write_text(json.dumps({
                        "passive_expand_mode": mode, "passive_recent_events": 2,
                    }))
                    memory = json.loads(ctx.prompt_messages()[-1]["content"])["task_memory"]
                    directory = memory["objective_memory"]
                    self.assertEqual(memory["events"], expected)
                    self.assertEqual(directory["expand_mode"], mode)
                    self.assertEqual(directory["index"], initial["objective_memory"]["index"])
                    checkpoint = marker["id"] if mode == "since_checkpoint" else None
                    self.assertEqual(directory["checkpoint_event_id"], checkpoint)
        self.assertEqual(self.task.to_dict(), original)

    def test_checkpoint_expansion_after_restore_keeps_writer_evidence_independent(self):
        self.engine.setting_overrides.update(
            passive_expand_mode="since_checkpoint", passive_recent_events=1
        )
        self.node.memory_checkpoints = ["review"]
        writer_prompts = []

        def writer(messages):
            writer_prompts.append(json.loads(messages[-1]["content"]))
            return "Observed"

        self.engine.register_memory_writer("agent", writer)
        ctx = self.context()
        before = self.add(START, "before")
        another = self.add(END, "another")
        self.assertEqual(context_memory(ctx)["events"], [before, another])
        ctx.checkpoint("review")
        self.assertEqual(context_memory(ctx)["events"], [])
        self.assertIsNone(context_memory(ctx)["objective_memory"]["expanded_start"])
        evidence = writer_prompts[0]["task_memory"]["events"]
        self.assertEqual(evidence[:2], [before, another])
        self.assertEqual(evidence[-1]["type"], "memory.checkpoint")
        # An event appended after the checkpoint can have an earlier host clock.
        later = self.add(START, "late.arrival")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "task.json")
            self.task.save(path)
            self.task = Task.load(path)
        restored = context_memory(self.context())
        self.assertEqual(restored["events"], [later])
        self.assertEqual(restored["objective_memory"]["checkpoint_event_id"], evidence[-1]["id"])
        self.assertEqual(len(writer_prompts), 1)

    def test_tool_checkpoint_excludes_earlier_events_but_preserves_react_step(self):
        prompts = []

        def model(messages):
            payload = json.loads(messages[-1]["content"])
            prompts.append(payload)
            if not payload["history"]:
                return ReActAction("tool:fs.list_directory", {"path": "."})
            return NodeResult(values={"answer": "done"})

        with tempfile.TemporaryDirectory() as folder:
            self.engine = create_engine(folder)
            self.engine.setting_overrides["passive_expand_mode"] = "since_checkpoint"
            self.engine.register_llm("agent", model, memory_writer=False)
            result = self.engine.run_execution(self.workflow, self.task, self.task.executions[0])
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[1]["history"][0]["action"]["name"], "tool:fs.list_directory")
        checkpoint_names = {
            e["id"]: e["details"]["name"] for e in self.task.events
            if e["type"] == "memory.checkpoint"
        }
        for prompt, name in zip(prompts, ("node_start", "tool"), strict=True):
            memory = prompt["task_memory"]
            marker = memory["objective_memory"]["checkpoint_event_id"]
            self.assertEqual(checkpoint_names[marker], name)
            self.assertEqual(memory["events"], [])

    def test_expansion_modes_respect_limits_and_reject_unknown_values(self):
        for mode in ("current_node", "since_checkpoint", "recent"):
            self.engine.setting_overrides.update(passive_expand_mode=mode, prompt_max_events=1)
            self.add(START, "first")
            last = self.add(START, "last")
            self.assertEqual(context_memory(self.context())["events"], [last])
        for invalid in ("node", "all", "", 1, None, [], {}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "expand_mode"):
                load_settings(overrides={"passive_expand_mode": invalid})

    def test_identical_timestamps_have_exact_group_and_leaf_lookups(self):
        self.engine.setting_overrides.update(passive_max_calls=1, passive_index_fold=2)
        for name in ("one", "two", "three"):
            self.add(START, "tool.requested", action=name)
        ctx = self.context()
        group, newest = context_memory(ctx)["objective_memory"]["index"]
        args = {k: group[k] for k in ("start", "end", "bounds")}
        self.assertEqual(ctx.use_tool("memory.query", args)["total"], 3)
        index = ctx.use_tool("memory.query", {**args, "view": "index"})["index"]
        self.assertEqual([w["calls"] for w in index], [{"one": 1}, {"two": 1}])
        leaf = {k: newest[k] for k in ("start", "end", "bounds")}
        page = ctx.use_tool("memory.query", leaf)
        self.assertEqual(page["total"], 1)
        self.assertEqual(page["events"][0]["details"]["action"], "three")
        self.assertEqual(ctx.use_tool("memory.query", {"start": START, "end": END})["total"], 4)
        with self.assertRaises(ValueError):
            ctx.use_tool("memory.query", {**args, "bounds": {"first": "x", "last": "y"}})

    def test_long_approval_is_annotated_at_request_and_resumes_in_new_window(self):
        self.add("2025-01-01T10:00:01Z", "approval.requested", id="a")
        self.add("2025-01-01T10:02:31Z", "approval.resolved", request_id="a", approved=True)
        self.add("2025-01-01T10:02:32Z", "approval.requested", id="b")
        self.add("2025-01-01T10:42:32Z", "approval.resolved", request_id="b", approved=True)
        self.add("2025-01-01T10:42:33Z", "action.requested", action="work")
        original = self.task.to_dict()
        memory = task_memory(self.task)
        before, after = memory["objective_memory"]["index"]
        self.assertEqual(before["event_count"], 4)
        wait, = before["approval_waits"]
        self.assertEqual((wait["request_id"], wait["minutes"]), ("b", 40))
        self.assertEqual(wait["note"], "等待审批 40 分钟")
        self.assertEqual(after["boundary"], "approval")
        self.assertEqual(after["start"], "2025-01-01T10:42:32+00:00")
        self.assertEqual(memory["events"][-2]["type"], "approval.resolved")
        self.assertEqual(self.task.to_dict(), original)
        args = {"start": before["start"], "end": before["end"], "view": "index"}
        self.assertEqual(self.context().use_tool("memory.query", args)["index"], [before])

    def test_long_route_wait_splits_even_inside_one_utc_window(self):
        self.add("2025-01-01T10:00:10Z", "routing.human_requested", id="route")
        self.add("2025-01-01T10:03:10Z", "routing.human_resolved", id="route")
        old, new = task_memory(self.task)["objective_memory"]["index"]
        self.assertEqual(old["approval_waits"][0]["minutes"], 3)
        self.assertEqual(old["end"], new["start"])

    def test_failures_and_confirmed_effects_remain_visible_between_calls(self):
        request = self.add("2025-01-01T10:00:01Z", "tool.requested", action="tool:fs.delete_file")
        self.add("2025-01-01T10:00:02Z", "phase.started")
        self.add("2025-01-01T10:00:03Z", "tool.failed", call_id=request["id"], error="denied")
        self.add("2025-01-01T10:00:04Z", "tool.requested", action="tool:read")
        self.add("2025-01-01T10:00:05Z", "file.accessed", operation="fs.delete_file", path="a")
        self.add("2025-01-01T10:00:06Z", "browser.opened", url="https://example.org")
        self.add("2025-01-01T10:00:07Z", "browser.downloaded", name="report.csv", bytes=30)
        self.add("2025-01-01T10:00:08Z", "http.sent", method="GET", url="https://example.org")
        self.add("2025-01-01T10:00:09Z", "http.sent", method="POST", url="https://example.org")
        self.add("2025-01-01T10:00:10Z", "http.response", method="HEAD", status=403)
        self.add("2025-01-01T10:00:11Z", "tool.requested", action="tool:finish")
        window = task_memory(self.task)["objective_memory"]["index"][-1]
        self.assertEqual(window["failures"][0]["action"], "tool:fs.delete_file")
        self.assertEqual(window["failures"][1]["status"], 403)
        delete, post, head = window["side_effects"]
        self.assertEqual((delete["path"], post["method"], head["method"]), ("a", "POST", "HEAD"))
        self.assertEqual(window["pages_opened"], 1)
        self.assertEqual(window["downloads"][0]["name"], "report.csv")

    def test_observed_downloads_record_metadata_only(self):
        ctx = self.context()
        browser = ObservedBrowser(lambda url: {
            "url": url,
            "status": 200,
            "downloads": [{"name": "a.zip", "bytes": 80, "body": "unlogged"}, {}, None],
        })
        browser.open(ctx, "https://example.org/final")
        index = context_memory(ctx)["objective_memory"]["index"]
        self.assertEqual(sum(w["pages_opened"] for w in index), 1)
        transfer, = [item for w in index for item in w["downloads"]]
        self.assertEqual((transfer["name"], transfer["bytes"]), ("a.zip", 80))
        self.assertNotIn("unlogged", json.dumps(self.task.events))

    def test_builtin_writes_have_measured_line_deltas(self):
        with tempfile.TemporaryDirectory() as folder:
            self.engine = create_engine(folder)
            ctx = self.context()
            for text in ("one\n", "one\ntwo\nthree", "four"):
                ctx.use_tool("fs.write_text", {"path": "a.py", "content": text, "overwrite": True})
            Path(folder, "raw").write_bytes(b"\xff\xfe")
            ctx.use_tool("fs.write_text", {"path": "raw", "content": "ok", "overwrite": True})
            effects = [
                e for w in context_memory(ctx)["objective_memory"]["index"]
                for e in w["side_effects"]
            ]
            self.assertEqual([e.get("line_delta") for e in effects], [1, 2, -2, None])
            index = context_memory(ctx)["objective_memory"]["index"]
            self.assertEqual(sum(w["net_line_delta"] for w in index), 1)
            self.assertEqual(sum(w["unmeasured_edits"] for w in index), 1)

    def test_system_read_never_queues_a_model_call_or_allows_local_shadowing(self):
        from workflow_core import LocalToolModule, ToolDefinition

        self.engine.register_llm("agent", lambda *a: self.fail("No model needed for indexing"))
        ctx = self.context()
        initial = ctx.prompt_context["task_memory"]
        self.assertEqual(initial["objective_memory"]["window_count"], 1)
        ctx.use_tool("memory.query", {"start": START, "end": END, "view": "index"})
        with self.assertRaises(ValueError):
            ctx.use_tool("memory.query", {"start": START, "end": END, "other": "write"})
        self.assertFalse(ctx.execution.memory_state.get("pending"))
        self.assertEqual([e["type"] for e in self.task.events if e["type"].startswith("tool.")],
                         ["tool.requested", "tool.executing", "tool.completed",
                          "tool.requested", "tool.executing", "tool.failed"])
        tools = LocalToolModule()
        tools.register(ToolDefinition("memory.query", "low"), lambda *a: self.fail("shadowed"))
        self.engine = WorkflowEngine(tools=tools)
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.context().prompt_context
        page = self.context().use_tool("memory.query", {"start": START, "end": END})
        self.assertEqual(page["total"], 1)

    def test_event_settings_leave_routing_knowledge_and_writer_evidence_unchanged(self):
        from workflow_core import EdgeDefinition, KnowledgeStore

        self.node.routing = {"mode": "llm"}
        self.node.memory_checkpoints = ["review"]
        self.workflow.nodes.extend([NodeDefinition("a", "agent"), NodeDefinition("b", "agent")])
        self.workflow.edges.extend([
            EdgeDefinition("review", "a", id="a"), EdgeDefinition("review", "b", id="b")
        ])
        self.engine.setting_overrides.update(
            passive_expand_mode="since_checkpoint", passive_recent_events=1, passive_index_fold=2
        )
        writer_inputs, routes = [], []

        def writer(messages):
            writer_inputs.append(json.loads(messages[-1]["content"])["task_memory"])
            return "Checked"

        def select(messages):
            routes.append(json.loads(messages[-1]["content"])["task_memory"])
            return {"edges": ["a"], "reason": "First eligible route"}

        def work(ctx):
            ctx.record_activity("before.review", {})
            ctx.checkpoint("review")
            ctx.record_activity("after.review", {})
            self.assertEqual([e["type"] for e in context_memory(ctx)["events"]], ["after.review"])
            return NodeResult(values={"answer": "done"})

        self.engine.register("agent", work)
        self.engine.register_memory_writer("agent", writer)
        self.engine.register_branch_selector("agent", select)
        result = self.engine.run_execution(self.workflow, self.task, self.task.executions[0])
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(len(routes), 1)
        self.assertEqual(
            [e["type"] for e in writer_inputs[1]["events"]],
            ["memory.writer_started", "memory.appended", "before.review", "memory.checkpoint"],
        )
        with tempfile.TemporaryDirectory() as folder:
            self.engine.knowledge = KnowledgeStore(folder)
            messages = self.engine.knowledge_tools._consolidation_messages(
                self.task, ["support"], self.engine.settings()
            )
        consolidation = json.loads(messages[-1]["content"])["task_memory"]
        for memory in [*routes, consolidation, *writer_inputs]:
            self.assertNotIn("index", memory["objective_memory"])
        for memory in (routes[0], consolidation):
            kinds = [e["type"] for e in memory["events"]]
            self.assertIn("before.review", kinds)
            self.assertIn("after.review", kinds)
            self.assertNotIn("memory.writer_started", kinds)

    def test_react_archive_and_read_are_independent_of_event_directory(self):
        self.node.allowance = "none"
        self.engine.allowances.register(AllowanceSet("none", []))
        ctx = self.context()
        steps = [
            {"action": {"name": "tool:work", "arguments": {}}, "observation": n}
            for n in range(16)
        ]
        ctx.execution.local["react"] = steps
        for minute in range(1, 6):
            self.add(f"2025-01-01T10:0{minute}:00Z", "phase.started")

        def prompt():
            return json.loads(ctx.prompt_messages(steps)[-1]["content"])

        def directory(payload):
            return payload["task_memory"]["objective_memory"]["index"]

        before = prompt()
        self.assertEqual([s["step"] for s in before["history"]], [12, 13, 14, 15, 16])
        self.assertEqual(len(before["history_index"]["steps"]), 2)
        self.assertEqual([t["name"] for t in before["available_tools"]], ["history.read"])
        self.assertEqual([t["name"] for t in before["essential_tools"]], ["memory.query"])
        self.engine.setting_overrides.update(passive_index_fold=2, passive_expand_mode="current_node")
        changed = prompt()
        self.assertNotEqual(directory(before), directory(changed))
        self.assertEqual(before["history_index"], changed["history_index"])
        self.assertEqual(before["history"], changed["history"])
        self.engine.setting_overrides["react_index_fold"] = 0
        unfolded = prompt()
        self.assertEqual(directory(changed), directory(unfolded))
        self.assertEqual(len(unfolded["history_index"]["steps"]), 11)
        result = ctx.use_tool("history.read", {"steps": "1"})
        self.assertEqual(result["steps"][0]["observation"], 0)
        self.assertEqual(self.task.events[-1]["type"], "memory.checkpoint")
        self.assertEqual(self.task.events[-1]["details"]["name"], "tool")
