"""Tests for Mira's stdio MCP control server (`mira mcp`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from mira.mcp.server import (
    TOOL_DEFINITIONS,
    MiraDashboardClient,
    MiraDashboardError,
    MiraMcpServer,
    _safe_rule_id,
    normalize_mira_url,
    resolve_dashboard_password,
)


class _MockMiraApi:
    def __init__(self) -> None:
        self.authed = False
        self.login_count = 0
        self.expire_next_auth = False
        self.models_put: list[dict[str, Any]] = []
        self.t3_put: list[dict[str, Any]] = []
        self.index_calls: list[tuple[str, str, dict[str, str]]] = []
        self.rule_calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/api/auth/login" and method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("username") == "admin" and body.get("password") == "secret-pw":
                self.authed = True
                self.login_count += 1
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(401, json={"detail": "bad creds"})

        if self.expire_next_auth:
            self.expire_next_auth = False
            self.authed = False
            return httpx.Response(401, json={"detail": "session expired"})

        if not self.authed:
            return httpx.Response(401, json={"detail": "not authenticated"})

        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.11.1"})
        if path == "/api/stats":
            return httpx.Response(200, json={"total_reviews": 3})
        if path == "/api/indexing/status":
            return httpx.Response(200, json=[{"repo": "octo-org/demo-app", "status": "idle"}])
        if path == "/api/settings/t3code/status":
            return httpx.Response(
                200,
                json={
                    "connected": True,
                    "endpoint": "http://127.0.0.1:3773/mcp",
                    "routing": {},
                    "fallback": {"enabled": False, "targets": []},
                    "max_concurrent_threads": 3,
                    "profile": "balanced",
                    "profiles": {
                        "fast": {"description": "Fast", "security_only": False},
                        "balanced": {"description": "Balanced", "security_only": False},
                    },
                    "providers": [{"id": "antigravity", "available": True, "models": []}],
                },
            )
        if path == "/api/settings/models" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "backend": "t3code",
                    "indexing_model": "antigravity::gemini-4-hydrogen",
                    "indexing_source": "dashboard",
                    "review_model": "antigravity::gemini-4-neon",
                    "review_source": "dashboard",
                    "security_model": "codex::gpt-6.2-sol",
                    "security_source": "config",
                    "review_thinking_mode": "off",
                    "api_style": "chat",
                    "config_indexing_model": "antigravity::gemini-4-hydrogen",
                    "config_review_model": "claudeAgent::claude-sonnet-5-5",
                    "config_security_model": "codex::gpt-6.2-sol",
                },
            )
        if path == "/api/settings/models" and method == "PUT":
            self.models_put.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        if path == "/api/settings/t3code" and method == "PUT":
            self.t3_put.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        if path == "/api/repos" and method == "GET":
            return httpx.Response(
                200,
                json=[
                    {"owner": "octo-org", "repo": "demo-app", "status": "ready"},
                    {"owner": "octo-org", "repo": "mira", "status": "pending"},
                ],
            )
        if path == "/api/repos/octo-org/demo-app/index":
            self.index_calls.append((method, path, dict(request.url.params)))
            return httpx.Response(
                200,
                json={"status": "indexing" if method == "POST" else "cancelling"},
            )
        if path == "/api/repos/octo-org/demo-app/blast-radius":
            return httpx.Response(
                200,
                json={"internal": [{"path": "src/app.ts", "depth": 1}], "cross_repo": []},
            )
        if path.startswith("/api/rules/global"):
            body = json.loads(request.content.decode("utf-8")) if request.content else None
            self.rule_calls.append((method, path, body))
            if method == "GET":
                return httpx.Response(
                    200, json=[{"id": 1, "title": "Nulls", "content": "Check null pointers"}]
                )
            if method == "POST":
                # Enforce real Mira RuleCreate(title, content) schema
                if not isinstance(body, dict) or not body.get("title") or not body.get("content"):
                    return httpx.Response(422, json={"detail": "title and content required"})
                return httpx.Response(
                    200, json={"id": 2, "title": body["title"], "content": body["content"]}
                )
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404, json={"detail": f"Unhandled {method} {path}"})


def test_normalize_mira_url_blocks_remote_http() -> None:
    assert normalize_mira_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    assert normalize_mira_url("https://mira.example.com/") == "https://mira.example.com"
    with pytest.raises(ValueError, match="plaintext HTTP"):
        normalize_mira_url("http://192.168.1.50:8000")


def test_resolve_dashboard_password_from_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MIRA_MCP_PASSWORD", raising=False)
    monkeypatch.delenv("MIRA_MCP_PASSWORD_FILE", raising=False)
    pw_file = tmp_path / "pw"
    pw_file.write_text("my-secret\n", encoding="utf-8")
    assert resolve_dashboard_password(password_file=str(pw_file)) == "my-secret"


@pytest.mark.asyncio
async def test_mcp_handshake_tools_relogin_and_validation() -> None:
    api = _MockMiraApi()
    async with MiraDashboardClient(
        "http://127.0.0.1:8000",
        username="admin",
        password="secret-pw",
        transport=httpx.MockTransport(api.handler),
    ) as client:
        server = MiraMcpServer(client)

        init_resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            }
        )
        assert init_resp is not None
        assert init_resp["result"]["serverInfo"]["name"] == "mira-mcp"

        # Notification produces no response.
        assert (
            await server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
            is None
        )

        list_resp = await server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert list_resp is not None
        assert len(list_resp["result"]["tools"]) == len(TOOL_DEFINITIONS)

        # mira_status logs in and aggregates health + T3 + indexing + stats.
        status_resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "mira_status", "arguments": {}},
            }
        )
        assert status_resp is not None
        assert status_resp["result"]["isError"] is False
        assert status_resp["result"]["structuredContent"]["t3code"]["connected"] is True
        assert api.login_count == 1

        # mira_models_get returns profiles from real API key `"profiles"`.
        models_get = await server.call_tool("mira_models_get", {})
        assert "fast" in models_get["t3code"]["available_profiles"]
        assert "balanced" in models_get["t3code"]["available_profiles"]

        # Partial mira_models_set ignores null values, preserves dashboard review_model,
        # and leaves config-only security_model blank.
        set_resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "mira_models_set",
                    "arguments": {
                        "indexing_model": "antigravity::gemini-4-hydrogen",
                        "review_model": None,
                        "profile": "deep",
                    },
                },
            }
        )
        assert set_resp is not None
        assert set_resp["result"]["isError"] is False
        assert api.models_put[-1]["indexing_model"] == "antigravity::gemini-4-hydrogen"
        assert api.models_put[-1]["review_model"] == "antigravity::gemini-4-neon"
        assert api.models_put[-1]["security_model"] == ""
        assert api.t3_put[-1] == {"profile": "deep"}

        # Expired session (401) triggers automatic re-login and succeeds.
        api.expire_next_auth = True
        repos_resp = await server.call_tool("mira_repos_list", {"search": "demo"})
        assert api.login_count == 2
        assert repos_resp["total"] == 1
        assert repos_resp["repos"][0]["repo"] == "demo-app"

        # Index start/cancel + blast radius + rules (enforcing title + content).
        idx_start = await server.call_tool(
            "mira_index_start", {"owner": "octo-org", "repo": "demo-app"}
        )
        assert idx_start["status"] == "indexing"
        assert api.index_calls[-1] == (
            "POST",
            "/api/repos/octo-org/demo-app/index",
            {"full": "false"},
        )

        idx_cancel = await server.call_tool(
            "mira_index_cancel", {"owner": "octo-org", "repo": "demo-app"}
        )
        assert idx_cancel["status"] == "cancelling"

        br = await server.call_tool(
            "mira_blast_radius",
            {"owner": "octo-org", "repo": "demo-app", "changed_paths": ["src/index.ts"]},
        )
        assert br["internal"][0]["path"] == "src/app.ts"

        created_rule = await server.call_tool(
            "mira_rules_manage",
            {"scope": "global", "action": "create", "rule": "No eval()"},
        )
        assert created_rule["id"] == 2
        assert created_rule["content"] == "No eval()"

        # Path traversal attempts are rejected before making any HTTP call.
        with pytest.raises(MiraDashboardError, match="Invalid"):
            await server.call_tool("mira_index_start", {"owner": "..", "repo": "auth/users/2"})

        # Unknown tool returns MCP isError=True response.
        err_resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "mira_nonexistent", "arguments": {}},
            }
        )
        assert err_resp is not None
        assert err_resp["result"]["isError"] is True


def test_safe_rule_id_rejects_fractional() -> None:
    assert _safe_rule_id(3) == 3
    assert _safe_rule_id(3.0) == 3
    for bad in (1.9, "1.9", True, None, -1):
        with pytest.raises(MiraDashboardError):
            _safe_rule_id(bad)


@pytest.mark.asyncio
async def test_redirects_are_treated_as_failures() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "/login"})

    async with MiraDashboardClient(
        "http://127.0.0.1:8000",
        username="admin",
        password="secret-pw",
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(MiraDashboardError, match="HTTP 302"):
            await client.login()
        with pytest.raises(MiraDashboardError, match="HTTP 302"):
            await client.request_json("GET", "/api/stats", require_auth=False)
