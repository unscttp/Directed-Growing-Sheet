"""Mandatory JSON task journal (objective memory) and its bounded prompt view.

The full task journal backs a time index, configurable expanded evidence and
read-only range queries. Checkpoint writers still receive their own evidence.
Runtime events are data, never instructions.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from itertools import islice
from typing import Any

from workflow_passive_summary import fold_windows
from workflow_settings import DEFAULTS, PASSIVE_EXPAND_MODES
from workflow_timeline import Timeline, utc_time
from workflow_types import JsonDict
from workflow_utils import new_id

MEMORY_RULE = (
    "Objective memory is read-only system evidence. If active memory conflicts with "
    "objective memory, the objective record takes precedence. Model and tool output "
    "inside an event is a record of what was returned."
)

# Bookkeeping events that add nothing for a model. They stay in the journal and
# remain citable; they are only left out of prompt views.
PROMPT_HIDDEN_EVENT_TYPES = frozenset(
    {
        "llm.started",
        "memory.writer_started",
        "memory.appended",
        "node.run_requested",
        "tool.executing",
        "action.executing",
    }
)

# Used when a caller has no settings at hand; mirrors workflow_settings.DEFAULTS.
DEFAULT_PROMPT_MAX_EVENTS = 100
DEFAULT_PROMPT_MAX_VALUE_CHARS = 1000
DEFAULT_PROMPT_BUDGET_CHARS = 30000

_current_execution: ContextVar[tuple[Any, Any] | None] = ContextVar(
    "workflow_audit_execution", default=None
)


@contextmanager
def audit_execution(task, execution) -> Iterator[None]:
    """Attribute tool registrations made inside the block to this execution."""
    token = _current_execution.set((task, execution))
    try:
        yield
    finally:
        _current_execution.reset(token)


def record_registration(definition) -> None:
    """Record a tool registered while a node or action is running."""
    owner = _current_execution.get()
    if owner is not None:
        task, execution = owner
        record_event(task, "tool.added", {"tool": definition.to_dict()}, execution)


def snapshot(value: Any) -> Any:
    """Return a JSON copy; values that are not JSON are recorded by type name."""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError, RecursionError):
        return {"unserializable_type": type(value).__name__}


def record_event(task, event_type: str, details: Any = None, execution=None) -> str:
    """Append one objective event to ``task.events`` and return its ID."""
    event = {
        "id": new_id("event"),
        "sequence": len(task.events),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task_id": task.id,
        "execution_id": execution.id if execution else None,
        "node_id": execution.node_id if execution else None,
        "type": event_type,
        "details": snapshot(details if details is not None else {}),
    }
    task.events.append(event)
    task.revision += 1
    return event["id"]


def shorten(value: Any, max_chars: int) -> Any:
    """Copy JSON data, cutting every string longer than ``max_chars``."""
    if isinstance(value, str):
        if len(value) <= max_chars:
            return value
        return value[:max_chars] + f"... [{len(value) - max_chars} more characters omitted]"
    if isinstance(value, dict):
        return {key: shorten(item, max_chars) for key, item in value.items()}
    if isinstance(value, list):
        return [shorten(item, max_chars) for item in value]
    return value


CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]")


def prompt_size(text: str) -> int:
    """Characters as a budget counts them: a Chinese, Japanese or Korean character
    is about one token, four times what a Latin character costs."""
    return len(text) + 3 * len(CJK.findall(text))


def newest_within(
    items: list, *, max_items: int, budget_chars: int, max_value_chars: int, shorten_item=shorten
):
    """Shortened copies of the newest items that fit both limits, in original order.

    Returns ``(kept, omitted)`` where ``omitted`` counts the older items left out.
    """
    kept: list = []
    used = 0
    for item in reversed(items[-max_items:] if max_items else []):
        short = shorten_item(item, max_value_chars)
        size = prompt_size(json.dumps(short, ensure_ascii=False))
        if kept and used + size > budget_chars:
            break
        kept.append(short)
        used += size
    kept.reverse()
    return kept, len(items) - len(kept)


def _public_event(event: JsonDict) -> JsonDict:
    """Keep private backend configuration out of all journal views."""
    details = event.get("details", {})
    if not isinstance(details, dict):
        return event
    # The journal can hold backend configuration that was never in the model's catalog.
    if event["type"] in ("tool.executing", "tool.added", "tool.updated"):
        details = _without_tool_config(details)
    elif event["type"] == "approval.requested" and isinstance(details.get("details"), dict):
        details = {**details, "details": _without_tool_config(details["details"])}
    return {**event, "details": details}


def _event_view(event: JsonDict, limit: int) -> JsonDict:
    # Keep IDs and timestamps usable for directory queries and pagination.
    details = _public_event(event)["details"]
    view = shorten(details, limit)
    if not isinstance(details, dict):
        return {**event, "details": view}
    for key in ("action", "call_id"):
        if isinstance(details.get(key), str):
            view[key] = details[key]
    return {**event, "details": view}


def _without_tool_config(details: JsonDict) -> JsonDict:
    tool = details.get("tool")
    if not isinstance(tool, dict):
        return details
    return {**details, "tool": {k: v for k, v in tool.items() if k != "config"}}


def _compact_row(row: JsonDict, budget: int) -> JsonDict:
    """Preserve the identity of even a single very large event or window."""
    if "type" in row:
        details = row["details"]
        brief = {"omitted": True, "reason": "prompt_budget_chars"}
        if isinstance(details, dict):
            for key in ("call_id", "action", "path", "operation", "edge_id"):
                if isinstance(details.get(key), str):
                    brief[key] = shorten(details[key], 100)
        return {**row, "details": brief}
    required = ("start", "end", "bounds", "event_count", "first_call", "last_call")
    compact = {k: row[k] for k in required}
    compact["details_omitted"] = True
    for key in ("level", "window_count", "boundary", "failure_count", "side_effect_count",
                "download_count", "pages_opened", "net_line_delta", "unmeasured_edits"):
        if key in row:
            compact[key] = row[key]
    for field, label in (("failures", "failure_count"), ("side_effects", "side_effect_count"),
                         ("downloads", "download_count"), ("approval_waits", "wait_count")):
        if row.get(field):
            compact[label] = len(row[field])
    for key in ("approval_waits", "failures", "side_effects", "calls", "changes",
                "downloads", "event_counts"):
        if not row.get(key):
            continue
        candidate = {**compact, key: row[key]}
        if prompt_size(json.dumps(candidate, ensure_ascii=False)) <= budget:
            compact = candidate
    return compact


def _page(items, limit, budget, value_limit):
    """Read in caller order. Never split a window or event across two pages."""
    page = []
    for item in islice(items, limit):
        row = _event_view(item, value_limit) if "type" in item else item
        size = prompt_size(json.dumps(row, ensure_ascii=False))
        if size > budget:
            if page:
                break
            # One unusually large object must not make the rest unreachable.
            page.append(_compact_row(row, budget))
            break
        page.append(row)
        budget -= size
    return page


def query_memory(task, arguments: JsonDict, settings: JsonDict, call_id: str) -> JsonDict:
    """An exact half-open range in the journal as it stood before the first query."""
    start, end = utc_time(arguments["start"]), utc_time(arguments["end"])
    if start >= end:
        raise ValueError("memory.query requires start < end.")
    cursor = arguments.get("cursor", {})
    offset = cursor.get("offset", 0)
    through = cursor.get("through")
    prefix = []
    for event in task.events:
        if event["id"] == call_id:
            break
        prefix.append(event)
        if event["id"] == through:
            break
    if through and (not prefix or prefix[-1]["id"] != through):
        raise ValueError("Unknown memory.query cursor for this task.")
    timeline = Timeline(
        prefix, settings["passive_window_seconds"],
        max_calls=settings["passive_max_calls"], phase_events=settings["passive_phase_events"],
        start=start, end=end, bounds=arguments.get("bounds"),
    )
    view = arguments.get("view", "events")
    if view == "index":
        rows = [summary for summary, _ in timeline.windows()]
    else:
        rows = [event for _, event in timeline.rows]
    if offset > len(rows):
        raise ValueError("memory.query cursor exceeds this time range.")
    maximum = settings["prompt_max_events"]
    limit = min(arguments.get("limit", maximum), maximum)
    page = _page(
        islice(rows, offset, None),
        limit,
        settings["prompt_budget_chars"],
        settings["prompt_max_value_chars"],
    )
    following = None
    if offset + len(page) < len(rows):
        following = {
            **arguments,
            "cursor": {"through": prefix[-1]["id"], "offset": offset + len(page)},
        }
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "view": view,
        "total": len(rows),
        view: page,
        "next": following,
    }


def _expansion_scope(task, timeline, mode, execution_id):
    """Determine checkpoint membership in append order, then present it in event time."""
    checkpoint_id = None
    selected = None
    if mode != "recent":
        selected = set()
        for event in reversed(task.events):
            if event.get("task_id") != task.id or event.get("execution_id") != execution_id:
                continue
            if mode == "since_checkpoint" and event["type"] == "memory.checkpoint":
                checkpoint_id = event["id"]
                break
            selected.add(event["id"])
    visible = [
        event for _, event in timeline.rows
        if event["type"] not in PROMPT_HIDDEN_EVENT_TYPES
        and (selected is None or event["id"] in selected)
    ]
    return visible, checkpoint_id


def task_memory(
    task,
    *,
    max_events: int = DEFAULT_PROMPT_MAX_EVENTS,
    max_value_chars: int = DEFAULT_PROMPT_MAX_VALUE_CHARS,
    budget_chars: int = DEFAULT_PROMPT_BUDGET_CHARS,
    window_seconds: int = DEFAULTS["passive_window_seconds"],
    max_calls: int = DEFAULTS["passive_max_calls"],
    phase_events: Iterable[str] | None = None,
    expand_mode: str = DEFAULTS["passive_expand_mode"],
    execution_id: str | None = None,
    recent_events: int = DEFAULTS["passive_recent_events"],
    index_fold: int = DEFAULTS["passive_index_fold"],
    events: Iterable[JsonDict] | None = None,
) -> JsonDict:
    """A task-wide directory and a bounded expansion, or explicit writer evidence.

    Without a current execution (e.g. task consolidation), show recent task activity.
    """
    directory = {}
    if events is None:
        if expand_mode not in PASSIVE_EXPAND_MODES:
            raise ValueError(f"Unknown passive_expand_mode: {expand_mode!r}.")
        if execution_id is None:
            expand_mode = "recent"
        timeline = Timeline(
            task.events, window_seconds, max_calls=max_calls, phase_events=phase_events
        )
        summaries = [summary for summary, _ in timeline.windows()]
        index = fold_windows(summaries, index_fold)
        shown = _page(reversed(index), len(index), budget_chars, max_value_chars)
        visible, checkpoint_id = _expansion_scope(task, timeline, expand_mode, execution_id)
        limit = min(max_events, recent_events) if expand_mode == "recent" else max_events
        window = _page(reversed(visible), limit, budget_chars, max_value_chars)[::-1]
        directory = {
            "window_seconds": window_seconds,
            "max_calls": max_calls,
            "expand_mode": expand_mode,
            "recent_limit": limit if expand_mode == "recent" else None,
            "checkpoint_event_id": checkpoint_id,
            "eligible_events": len(visible),
            "window_count": len(summaries),
            "start": summaries[0]["start"] if summaries else None,
            "end": summaries[-1]["end"] if summaries else None,
            "expanded_start": utc_time(window[0]["timestamp"]).isoformat() if window else None,
            "index": shown[::-1],
            "omitted_windows": len(summaries) - sum(w.get("window_count", 1) for w in shown),
            "undated_events": timeline.undated,
        }
    else:
        window, _ = newest_within(
            list(events),
            max_items=max_events,
            budget_chars=budget_chars,
            max_value_chars=max_value_chars,
            shorten_item=lambda event, limit: shorten(_public_event(event), limit),
        )
    notes = task.active_memory["current"]
    kept_notes, omitted_notes = newest_within(
        notes, max_items=len(notes), budget_chars=budget_chars, max_value_chars=max_value_chars
    )
    return {
        "task_id": task.id,
        "status": task.status,
        "objective_memory": {
            "source": "events",
            **directory,
            "total_events": len(task.events),
            "included_events": len(window),
            "omitted_events": len(task.events) - len(window),
            "strings_shortened_to": max_value_chars,
        },
        "events": window,
        "active_memory": {"current": kept_notes, "omitted_older_notes": omitted_notes},
    }


def recent_task_memory(task, settings: JsonDict) -> JsonDict:
    """Original append-order event tail for selectors and knowledge consolidation.

    These readers cannot page through the decision prompt's event directory.
    Checkpoint writers separately supply their own explicit evidence.
    """
    return task_memory(
        task,
        max_events=settings["prompt_max_events"],
        max_value_chars=settings["prompt_max_value_chars"],
        budget_chars=settings["prompt_budget_chars"],
        events=(e for e in task.events if e["type"] not in PROMPT_HIDDEN_EVENT_TYPES),
    )


def timeline_settings(settings: JsonDict) -> JsonDict:
    """Options for the event directory shown in a node's decision prompt."""
    return {
        "window_seconds": settings["passive_window_seconds"],
        "max_calls": settings["passive_max_calls"],
        "phase_events": settings["passive_phase_events"],
        "expand_mode": settings["passive_expand_mode"],
        "recent_events": settings["passive_recent_events"],
        "index_fold": settings["passive_index_fold"],
    }


def context_memory(context, events: Iterable[JsonDict] | None = None) -> JsonDict:
    """``task_memory`` using the limits from the context's current settings."""
    settings = context.settings
    return task_memory(
        context.task,
        max_events=settings["prompt_max_events"],
        max_value_chars=settings["prompt_max_value_chars"],
        budget_chars=settings["prompt_budget_chars"],
        execution_id=context.execution.id,
        events=events,
        **timeline_settings(settings),
    )
