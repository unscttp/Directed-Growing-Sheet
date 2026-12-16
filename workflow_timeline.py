"""Deterministic time index over a task's append-only objective events."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from itertools import groupby

from workflow_types import JsonDict

QUERY_TOOL = "memory.query"
QUERY_ACTION = "tool:" + QUERY_TOOL
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
FILE_CHANGES = {"fs.write_text", "fs.make_directory", "fs.delete_file"}


def utc_time(value: str) -> datetime:
    """Accept an explicit UTC or offset time, including Z on Python 3.10."""
    if not isinstance(value, str):
        raise ValueError("Expected an ISO 8601 timestamp with a time zone.")
    try:
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        instant = datetime.fromisoformat(value)
        if instant.tzinfo is not None:
            return instant.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        pass
    raise ValueError("Expected an ISO 8601 timestamp with a time zone.")


def _changes(kind: str, details: JsonDict):
    """Only report effects attested by the host. Requests alone are not writes."""
    if kind == "file.accessed" and details.get("operation") in FILE_CHANGES:
        yield details["operation"], details.get("path")
    elif kind in ("data.created", "data.updated", "data.deleted"):
        yield kind, details.get("path")
    elif kind in ("edge.entered", "edge.skipped"):
        yield kind, details.get("edge_id")
    elif kind == "task.status_changed":
        yield kind, f"{details.get('from')} -> {details.get('to')}"
    elif kind in ("tool.added", "tool.updated") and isinstance(details.get("tool"), dict):
        yield kind, details["tool"].get("name")
    elif kind == "skill.write.completed":
        yield kind, details.get("skill")
    elif kind in ("skill.graph.saved", "graph.created"):
        yield kind, details.get("graph_id")
    elif kind == "knowledge.proposed" and isinstance(details.get("pages"), list):
        for page in details["pages"]:
            yield f"knowledge.{details.get('status', 'proposed')}", page
    elif kind == "approval.resolved" and type(details.get("approved")) is bool:
        yield "approved" if details.get("approved") else "rejected", details.get("request_id")


def _summary(start: datetime, end: datetime, events: list[JsonDict]) -> JsonDict:
    event_counts = Counter()
    calls = Counter()
    changes = Counter()
    first = last = None
    for event in events:
        kind = event["type"]
        event_counts[kind] += 1
        details = event.get("details")
        if not isinstance(details, dict):
            continue
        # The requested, executing and completed events all refer to a single call.
        if kind in ("tool.requested", "action.requested"):
            action = details.get("action")
            if isinstance(action, str):
                calls[action] += 1
                last = {
                    "id": event["id"],
                    "timestamp": event["timestamp"],
                    "node_id": event.get("node_id"),
                    "action": action,
                }
                if first is None:
                    first = last
        for operation, target in _changes(kind, details):
            if isinstance(target, str):
                changes[operation, target] += 1
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "event_count": len(events),
        "event_counts": dict(event_counts),
        "calls": dict(calls),
        "changes": [
            {"operation": operation, "target": target, "count": count}
            for (operation, target), count in changes.items()
        ],
        "first_call": first,
        "last_call": last,
    }


class Timeline:
    """A derived view. The original journal retains its append order and event IDs."""

    def __init__(self, events, seconds: int, *, start=None, end=None):
        if type(seconds) is not int or seconds < 1:
            raise ValueError("Window length must be a positive integer number of seconds.")
        self.width = timedelta(seconds=seconds)
        self.start = start
        self.end = end
        self.undated = 0
        self.rows = []
        for event in events:
            try:
                instant = utc_time(event.get("timestamp"))
            except ValueError:
                # Legacy host events without a clock cannot be placed in a time range.
                self.undated += 1
                continue
            if (start is None or instant >= start) and (end is None or instant < end):
                self.rows.append((instant, event))
        # Source-local sequence numbers can repeat after task or subgraph joins.
        self.rows.sort(key=lambda row: row[0])

    def _bucket(self, row):
        instant = row[0]
        return instant - (instant - EPOCH) % self.width

    def windows(self):
        for bucket, group in groupby(self.rows, key=self._bucket):
            start = max(bucket, self.start) if self.start else bucket
            end = bucket + self.width
            if self.end:
                end = min(end, self.end)
            events = [event for _, event in group]
            yield _summary(start, end, events), events


def journal_result(action: str, result):
    """Audit query results by reference so later reads never nest copies of prior pages."""
    if action != QUERY_ACTION:
        return result
    receipt = {k: v for k, v in result.items() if k not in ("events", "index")}
    if "events" in result:
        receipt["event_ids"] = [event["id"] for event in result["events"]]
    else:
        receipt["window_starts"] = [window["start"] for window in result["index"]]
    return receipt
