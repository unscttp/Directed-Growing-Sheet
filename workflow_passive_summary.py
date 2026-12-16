"""Objective window summaries computed exclusively from host journal records."""

from __future__ import annotations

from collections import Counter

from workflow_types import JsonDict

REQUESTS = {"tool.requested", "action.requested"}
FILE_CHANGES = {"fs.write_text", "fs.make_directory", "fs.delete_file"}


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


def _failure(kind, details):
    if kind.endswith((".failed", "_failed", ".timed_out", ".run_error")):
        return True
    if kind == "node.exited":
        return details.get("status") == "failed"
    status = details.get("status")
    return kind in ("http.response", "browser.opened") and type(status) is int and status >= 400


def _fields(details, *keys):
    return {key: details[key] for key in keys if type(details.get(key)) in (str, int, bool)}


def _effect(kind, details):
    if kind == "file.accessed" and details.get("operation") in FILE_CHANGES:
        return _fields(details, "operation", "path", "line_delta", "bytes_written")
    if kind == "http.sent" or (kind == "http.response" and not details.get("sent_id")):
        method = details.get("method")
        if isinstance(method, str) and method.upper() != "GET":
            return {"operation": "http.request", **_fields(details, "method", "url")}


def _download(kind, details):
    if kind in ("download.completed", "browser.downloaded", "file.downloaded"):
        return _fields(details, "url", "name", "path", "bytes")
    if kind == "http.response" and details.get("attachment"):
        return _fields(details, "url", "name", "bytes", "truncated", "content_type")


def summarize(events, actions, waits):
    """Keep noteworthy events individually addressable, even between the first and last call."""
    kinds, calls, changes = Counter(), Counter(), Counter()
    failures, effects, downloads, approvals = [], [], [], []
    first = last = None
    pages = 0
    for event in events:
        kind, key = event["type"], event["id"]
        kinds[kind] += 1
        details = event.get("details")
        if not isinstance(details, dict):
            continue
        if kind in REQUESTS and isinstance(details.get("action"), str):
            action = details["action"]
            calls[action] += 1
            last = {
                "id": key,
                "timestamp": event["timestamp"],
                "node_id": event.get("node_id"),
                "action": action,
            }
            if first is None:
                first = last
        for operation, target in _changes(kind, details):
            if isinstance(target, str):
                changes[operation, target] += 1
        if key in waits:
            approvals.append(waits[key])
        if _failure(kind, details):
            failure = _fields(details, "call_id", "action", "error_type", "status", "method", "url")
            if failure.get("call_id") in actions:
                failure["action"] = actions[failure["call_id"]]
            if isinstance(details.get("error"), str):
                failure["error"] = details["error"][:160]
            failures.append({"id": key, "type": kind, **failure})
        effect = _effect(kind, details)
        if effect:
            effects.append({"id": key, **effect})
        if kind == "browser.opened" or (kind == "http.response" and details.get("page")):
            pages += 1
        download = _download(kind, details)
        if download:
            downloads.append({"id": key, **download})
    measured = [effect["line_delta"] for effect in effects if "line_delta" in effect]
    edits = sum(e["operation"] in ("fs.write_text", "fs.delete_file") for e in effects)
    return {
        "event_count": len(events),
        "event_counts": dict(kinds),
        "calls": dict(calls),
        "changes": [
            {"operation": operation, "target": target, "count": count}
            for (operation, target), count in changes.items()
        ],
        "first_call": first,
        "last_call": last,
        "failures": failures,
        "side_effects": effects,
        "net_line_delta": sum(measured),
        "unmeasured_edits": edits - len(measured),
        "pages_opened": pages,
        "downloads": downloads,
        "approval_waits": approvals,
    }


def fold_windows(windows: list[JsonDict], fold: int):
    """Only fold complete groups of closed windows. Queries always return the leaf index."""
    if fold <= 1:
        return windows
    closed = max(0, len(windows) - 1)
    stop = closed - closed % fold
    result = []
    for offset in range(0, stop, fold):
        group = windows[offset : offset + fold]
        calls = Counter()
        for window in group:
            calls.update(window["calls"])
        directory = {
            "level": 2,
            "window_count": fold,
            "bounds": {"first": group[0]["bounds"]["first"], "last": group[-1]["bounds"]["last"]},
            "start": group[0]["start"],
            "end": group[-1]["end"],
            "event_count": sum(w["event_count"] for w in group),
            "first_call": next((w["first_call"] for w in group if w["first_call"]), None),
            "last_call": next((w["last_call"] for w in reversed(group) if w["last_call"]), None),
            "calls": dict(calls),
            "failure_count": sum(len(w["failures"]) for w in group),
            "side_effect_count": sum(len(w["side_effects"]) for w in group),
            "net_line_delta": sum(w["net_line_delta"] for w in group),
            "unmeasured_edits": sum(w["unmeasured_edits"] for w in group),
            "pages_opened": sum(w["pages_opened"] for w in group),
            "download_count": sum(len(w["downloads"]) for w in group),
            "approval_waits": [item for w in group for item in w["approval_waits"]],
        }
        result.append(directory)
    result.extend(windows[stop:])
    return result
