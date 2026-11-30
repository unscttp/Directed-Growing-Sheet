import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Event
from unittest.mock import patch

import workflow_memory_store as store
from workflow_core import (
    MeteredDecision,
    NodeDefinition,
    NodeResult,
    ReActAction,
    Task,
    WorkflowDefinition,
    WorkflowEngine,
)
from workflow_memory import write_checkpoint


class MemorySystemTests(unittest.TestCase):
    def setUp(self):
        self.workflow = WorkflowDefinition("w", "W", [NodeDefinition("n", "agent")], [], ["n"])
        self.task = Task.create(self.workflow)

    def test_live_limits_citations_and_jsonl_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Path(directory) / "settings.json"
            settings.write_text('{"react_rounds": 9, "token_limit": 12}')
            engine = WorkflowEngine(memory_settings_path=settings)
            decisions = iter([ReActAction("change"), NodeResult()])

            def change(ctx, args):
                settings.write_text('{"react_rounds": 2, "token_limit": 10}')

            def writer(messages):
                self.assertIn("takes precedence", messages[0]["content"])
                checkpoint = json.loads(messages[1]["content"])["checkpoint"]
                return {"text": checkpoint["name"], "references": [checkpoint["event_id"]]}

            engine.register_action("change", change)
            engine.register_llm(
                "agent", lambda messages: MeteredDecision(next(decisions), 5), memory_writer=writer
            )
            result = engine.run_execution(self.workflow, self.task, self.task.executions[0])
            self.assertEqual(result.status, "completed", result.error)
            (summary,) = self.task.active_memory["current"]
            notes = self.task.active_memory["archive"]
            self.assertEqual(
                {n["checkpoint"] for n in notes}, {"node_start", "react_rounds", "token_limit"}
            )
            self.assertEqual(summary["archived_ids"], [n["id"] for n in notes])
            ids = {e["id"] for e in self.task.events}
            for note in [*notes, summary]:
                self.assertTrue(note["references"])
                self.assertTrue(set(note["references"]) <= ids)

            path = Path(directory) / "task.json"
            self.task.save(path)
            manifest = json.loads(path.read_text())["memory_streams"]
            archive = (
                path.parent / "task.json.memory" / "archive" / (manifest["archive"] + ".jsonl")
            )
            self.assertEqual(
                [json.loads(line) for line in archive.read_bytes().splitlines()], notes
            )
            self.assertEqual(Task.load(path).to_dict(), self.task.to_dict())
            archive.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Damaged archive"):
                Task.load(path)

    def test_reject_fabricated_citation_before_publishing(self):
        engine = WorkflowEngine()
        ctx = engine.build_context(self.workflow, self.task, self.task.executions[0])
        with self.assertRaisesRegex(ValueError, "unknown objective event"):
            write_checkpoint(ctx, lambda _: {"text": "note", "references": ["invented"]}, "review")
        self.assertEqual(self.task.active_memory["current"], [])

    def test_concurrent_snapshot_writers_and_reader(self):
        newer = Task.create(self.workflow, {"generation": 2})
        pruning, release, second_started = Event(), Event(), Event()
        prune = store._prune

        def pause_first_prune(path, referenced):
            if not pruning.is_set():
                pruning.set()
                if not release.wait(10):
                    raise TimeoutError("Timed out waiting to release the first save")
            prune(path, referenced)

        def save_second(path):
            second_started.set()
            newer.save(path)

        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(3) as workers:
            path = Path(directory) / "task.json"
            with patch.object(store, "_prune", side_effect=pause_first_prune):
                first = workers.submit(self.task.save, path)
                try:
                    self.assertTrue(pruning.wait(5))
                    second = workers.submit(save_second, path)
                    self.assertTrue(second_started.wait(5))
                    reader = workers.submit(Task.load, path)
                    with self.assertRaises(TimeoutError):
                        second.result(timeout=0.15)
                finally:
                    release.set()
                first.result(timeout=10)
                second.result(timeout=10)
                observed = reader.result(timeout=10).to_dict()
            self.assertIn(observed, [self.task.to_dict(), newer.to_dict()])
            self.assertEqual(Task.load(path).to_dict(), newer.to_dict())

            # Snapshots saved before the lock was introduced still load without writing.
            marker = path.with_name("task.json.memory") / "lock.json"
            self.assertEqual(json.loads(marker.read_bytes()), {})
            marker.unlink()
            self.assertEqual(Task.load(path).to_dict(), newer.to_dict())
            self.assertFalse(marker.exists())
