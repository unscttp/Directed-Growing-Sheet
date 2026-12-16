"""Deterministic time index over a task's append-only objective events."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from workflow_passive_summary import REQUESTS, summarize
from workflow_settings import DEFAULTS

QUERY_TOOL = "memory.query"
QUERY_ACTION = "tool:" + QUERY_TOOL
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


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


class Timeline:
    """Partition the full journal before filtering a range, so a query cannot shift cuts."""

    def __init__(
        self,
        events,
        seconds: int,
        *,
        max_calls=DEFAULTS["passive_max_calls"],
        phase_events=None,
        bounds=None,
        start=None,
        end=None,
    ):
        if type(seconds) is not int or seconds < 1:
            raise ValueError("Window length must be a positive integer number of seconds.")
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("Call limit must be a positive integer.")
        self.width = timedelta(seconds=seconds)
        self.max_calls = max_calls
        self.phases = frozenset(
            DEFAULTS["passive_phase_events"] if phase_events is None else phase_events
        )
        self.start, self.end = start, end
        self.undated = 0
        self._all = []
        for event in events:
            try:
                instant = utc_time(event.get("timestamp"))
            except ValueError:
                self.undated += 1
                continue
            self._all.append((instant, event))
        # Source sequence numbers can repeat after joins. Keep append order for ties.
        self._all.sort(key=lambda row: row[0])

        self._first, self._last = 0, len(self._all) - 1
        if bounds is not None:
            # Clocks can tie across a phase/call cut. An entry's event IDs disambiguate
            # its exact extent, while time-only queries still return every tied event.
            positions = {event["id"]: i for i, (_, event) in enumerate(self._all)}
            self._first = positions.get(bounds["first"], -1)
            self._last = positions.get(bounds["last"], -1)
            if not 0 <= self._first <= self._last:
                raise ValueError("Unknown or reversed memory.query bounds for this task.")
            for i in (self._first, self._last):
                if not self._included(i, self._all[i][0]):
                    raise ValueError("memory.query bounds lie outside the time range.")

    def _included(self, position, instant):
        return (
            self._first <= position <= self._last
            and (self.start is None or self.start <= instant)
            and (self.end is None or instant < self.end)
        )

    @property
    def rows(self):
        return (row for i, row in enumerate(self._all) if self._included(i, row[0]))

    def _links(self):
        """Resolve cross-window references without relying on the current wall clock."""
        actions, pending, waits, resumes = {}, {}, {}, set()
        for instant, event in self._all:
            kind, key, details = event["type"], event["id"], event.get("details")
            if not isinstance(details, dict):
                continue
            if kind in REQUESTS and isinstance(details.get("action"), str):
                actions[key] = details["action"]
            if kind in ("approval.requested", "routing.human_requested"):
                if isinstance(details.get("id"), str):
                    pending[details["id"]] = (instant, key)
            elif kind in ("approval.resolved", "routing.human_resolved"):
                request = details.get("request_id", details.get("id"))
                if not isinstance(request, str) or request not in pending:
                    continue
                started, origin = pending.pop(request)
                elapsed = instant - started
                if elapsed > self.width / 2:
                    seconds = elapsed.total_seconds()
                    minutes = round(seconds / 60, 2)
                    waits[origin] = {
                        "request_id": request,
                        "seconds": seconds,
                        "minutes": minutes,
                        "note": f"等待审批 {minutes:g} 分钟",
                    }
                    resumes.add(key)
        return actions, waits, resumes

    def _blocks(self, resumes):
        start = deadline = last = None
        group, calls = [], 0
        reason = "time"
        entering = False
        for position, (instant, event) in enumerate(self._all):
            kind = event["type"]
            request = kind in REQUESTS
            boundary = None
            if event["id"] in resumes:
                boundary = "approval"
            elif deadline is None or instant >= deadline:
                boundary = "time"
            elif request and calls >= self.max_calls:
                boundary = "calls"
            elif kind in self.phases and not (entering and kind == "node.started"):
                boundary = kind
            if boundary:
                if group:
                    # A coarse host clock can timestamp both sides of a cut identically.
                    # Keep the last tied event reachable by a half-open time query.
                    stop = min(deadline, instant)
                    if stop == last:
                        stop += timedelta(microseconds=1)
                    yield start, stop, reason, group
                bucket = instant - (instant - EPOCH) % self.width
                start = bucket if boundary == "time" else instant
                deadline = bucket + self.width
                reason = boundary
                group, calls = [], 0
                # The resumed node belongs to the block opened by this decision or arrival.
                entering = boundary in ("approval", "join.released", "edge.entered")
            if request or kind == "node.started":
                entering = False
            if self._included(position, instant):
                group.append(event)
                last = instant
            calls += int(request)
        if group:
            yield start, deadline, reason, group

    def windows(self):
        actions, waits, resumes = self._links()
        for start, end, reason, events in self._blocks(resumes):
            yield {
                "start": (max(start, self.start) if self.start else start).isoformat(),
                "end": (min(end, self.end) if self.end else end).isoformat(),
                "boundary": reason,
                "bounds": {"first": events[0]["id"], "last": events[-1]["id"]},
                **summarize(events, actions, waits),
            }, events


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
