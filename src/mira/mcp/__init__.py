"""Stdio MCP server allowing coding agents (such as T3 Code) to manage Mira."""

from mira.mcp.server import MiraDashboardClient, MiraMcpServer, run_stdio_server

__all__ = ["MiraDashboardClient", "MiraMcpServer", "run_stdio_server"]
