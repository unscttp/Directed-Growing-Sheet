"""Fixed, read-only system tools. Local and MCP catalogs cannot extend this set."""

from __future__ import annotations

from pathlib import Path

from workflow_logging import query_memory
from workflow_schema import validate_schema
from workflow_timeline import QUERY_TOOL
from workflow_tools import ToolDefinition

ESSENTIAL_NAMES = (QUERY_TOOL,)
ESSENTIAL_ACTIONS = frozenset("tool:" + name for name in ESSENTIAL_NAMES)


class EssentialTools:
    """Offer only records from the current task, never arbitrary host tools."""

    def __init__(self):
        self.query = ToolDefinition.load(Path(__file__).with_name("tools") / "memory_query.json")
        if self.query.name != QUERY_TOOL:
            raise ValueError("Unexpected system tool name in memory_query.json.")

    def get_tool(self, name):
        if name == QUERY_TOOL:
            return self.query
        raise KeyError(name)

    def execute(self, context, tool, arguments, call_id):
        validate_schema(arguments, tool.input_schema, path="arguments")
        if tool.name == QUERY_TOOL:
            return query_memory(context.task, arguments, context.settings, call_id)
        raise KeyError(tool.name)
