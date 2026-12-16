"""Stdio JSON-RPC 2.0 MCP server for inspecting and controlling a running Mira instance.

Talks exclusively to Mira's existing authenticated dashboard HTTP API
(``MIRA_URL``, default ``http://127.0.0.1:8000``) so there is zero SQLite lock
contention and zero extra runtime dependencies beyond ``httpx``.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

MCP_PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "mira-mcp"
SERVER_VERSION = "0.1.0"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def normalize_mira_url(url: str) -> str:
    """Validate and normalize the target Mira dashboard base URL."""
    cleaned = (url or "http://127.0.0.1:8000").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid Mira URL: {url!r}")
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing plaintext HTTP to non-loopback Mira host {host!r}; use https:// instead."
        )
    return cleaned


def resolve_dashboard_password(
    *,
    password: str | None = None,
    password_file: str | None = None,
) -> str:
    """Resolve the Mira dashboard password from explicit value, env, or file."""
    if password and password.strip():
        return password.strip()
    env_pw = os.environ.get("MIRA_MCP_PASSWORD", "").strip()
    if env_pw:
        return env_pw

    candidate_file = (
        password_file
        or os.environ.get("MIRA_MCP_PASSWORD_FILE", "").strip()
        or (
            str(Path(os.environ["MIRA_INDEX_DIR"]).expanduser() / "initial_admin_password")
            if os.environ.get("MIRA_INDEX_DIR")
            else ""
        )
    )
    if candidate_file:
        path = Path(candidate_file).expanduser()
        if path.is_file():
            val = path.read_text(encoding="utf-8").strip()
            if val:
                return val
    return ""


class MiraDashboardError(RuntimeError):
    """Raised when a Mira dashboard API call fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class MiraDashboardClient:
    """Async HTTP client wrapping Mira's dashboard REST API with session cookie auth."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        username: str = "admin",
        password: str = "",
        password_file: str | None = None,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = normalize_mira_url(base_url)
        self.username = username.strip() or "admin"
        self._password = password
        self._password_file = password_file
        self._timeout = timeout
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._logged_in = False

    async def __aenter__(self) -> MiraDashboardClient:
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self._timeout,
            transport=self._transport,
        )
        return self

    async def __aexit__(self, *args: object) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._logged_in = False

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("MiraDashboardClient must be entered as an async context manager")
        return self._client

    async def login(self) -> None:
        client = self._require_client()
        pw = resolve_dashboard_password(password=self._password, password_file=self._password_file)
        if not pw:
            raise MiraDashboardError(
                "Mira dashboard credentials not configured. Set MIRA_MCP_PASSWORD or MIRA_MCP_PASSWORD_FILE.",
                status_code=401,
            )
        resp = await client.post(
            "/api/auth/login",
            json={"username": self.username, "password": pw},
        )
        if not resp.is_success:
            raise MiraDashboardError(
                f"Mira dashboard login failed (HTTP {resp.status_code}): {resp.text[:200]}",
                status_code=resp.status_code,
            )
        self._logged_in = True

    async def request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        require_auth: bool = True,
    ) -> Any:
        client = self._require_client()
        if require_auth and not self._logged_in:
            pw = resolve_dashboard_password(
                password=self._password, password_file=self._password_file
            )
            if pw:
                await self.login()

        resp = await client.request(method, path, params=params, json=json_body)
        if resp.status_code == 401 and require_auth:
            self._logged_in = False
            await self.login()
            resp = await client.request(method, path, params=params, json=json_body)

        if not resp.is_success:
            detail = resp.text[:400]
            try:
                parsed = resp.json()
                if isinstance(parsed, dict) and parsed.get("detail"):
                    detail = str(parsed["detail"])
            except Exception:
                pass
            raise MiraDashboardError(
                f"{method} {path} failed (HTTP {resp.status_code}): {detail}",
                status_code=resp.status_code,
            )
        if not resp.content:
            return {"ok": True}
        return resp.json()


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "mira_status",
        "description": (
            "Get Mira health, version, T3 Code MCP connection status, discovered providers/models, "
            "active indexing jobs, and high-level org review stats."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "refresh_t3": {
                    "type": "boolean",
                    "description": "Force a fresh T3 Code capability discovery call.",
                    "default": False,
                },
                "model_search": {
                    "type": "string",
                    "description": "Optional T3 Code model search query (e.g. 'deepseek', 'claude').",
                },
            },
        },
    },
    {
        "name": "mira_models_get",
        "description": (
            "Read current Mira model configuration: indexing_model, review_model, security_model, "
            "review_thinking_mode, T3 Code per-stage routing, fallback, concurrency, and review profile."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "mira_models_set",
        "description": (
            "Update Mira model settings and/or T3 Code routing, fallback, concurrency, or review profile. "
            "Omitted fields keep their current values. Pass empty string '' to clear a model override back to mira.yaml."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "indexing_model": {
                    "type": "string",
                    "description": "Model spec e.g. 'antigravity::gemini-4-hydrogen' or 'freebuff::deepseek/deepseek-v4-flash'.",
                },
                "review_model": {
                    "type": "string",
                    "description": "Model spec e.g. 'antigravity::gemini-4-neon' or 'claudeAgent::claude-sonnet-5-5'.",
                },
                "security_model": {
                    "type": "string",
                    "description": "Model spec for security pass.",
                },
                "review_thinking_mode": {
                    "type": "string",
                    "enum": ["off", "low", "medium", "high", "xhigh", "max"],
                },
                "routing": {
                    "type": "object",
                    "description": "Optional per-stage T3 Code routing map (stage -> model spec). Replaces dashboard t3code_routing.",
                    "additionalProperties": {"type": "string"},
                },
                "fallback_enabled": {"type": "boolean"},
                "fallback_targets": {"type": "array", "items": {"type": "string"}},
                "fallback_on_usage_limit": {"type": "boolean"},
                "fallback_on_error": {"type": "boolean"},
                "max_concurrent_threads": {"type": "integer", "minimum": 1, "maximum": 20},
                "profile": {
                    "type": "string",
                    "description": "Review profile preset (fast, balanced, deep, security, or custom).",
                },
            },
        },
    },
    {
        "name": "mira_repos_list",
        "description": "List repositories tracked by Mira with their indexing status and file counts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "search": {
                    "type": "string",
                    "description": "Optional substring filter on owner/repo.",
                },
                "status": {
                    "type": "string",
                    "description": "Optional status filter (e.g. 'ready', 'pending', 'indexing', 'failed', 'empty').",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50},
            },
        },
    },
    {
        "name": "mira_repo_detail",
        "description": "Get detailed status, indexed counts, recent reviews, and optionally indexed files for owner/repo.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
                "repo": {"type": "string"},
                "include_files": {"type": "boolean", "default": False},
                "reviews_limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
            },
            "required": ["owner", "repo"],
        },
    },
    {
        "name": "mira_repos_sync",
        "description": "Sync installed repositories from connected Git platforms (GitHub App, etc.).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "mira_index_start",
        "description": "Start indexing a repository. Incremental by default (skips unchanged already-indexed files); pass full=true to wipe and rebuild.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
                "repo": {"type": "string"},
                "full": {"type": "boolean", "default": False},
            },
            "required": ["owner", "repo"],
        },
    },
    {
        "name": "mira_index_cancel",
        "description": "Cancel an in-progress indexing job for owner/repo.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
                "repo": {"type": "string"},
            },
            "required": ["owner", "repo"],
        },
    },
    {
        "name": "mira_index_status",
        "description": "Get live status of active and recent indexing jobs across all repositories.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "mira_reviews_activity",
        "description": "List recent PR review activity, status, and linked T3 Code sessions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
            },
        },
    },
    {
        "name": "mira_rules_list",
        "description": "List Mira review rules (global, repo-specific, or learned rules, which the dashboard calls Learnings).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "enum": ["global", "repo", "learned"],
                    "default": "global",
                },
                "owner": {"type": "string", "description": "Required when scope='repo'."},
                "repo": {"type": "string", "description": "Required when scope='repo'."},
            },
        },
    },
    {
        "name": "mira_rules_manage",
        "description": "Create, toggle, or delete a global/repo review rule, or approve/reject a learned rule (a pending item on the dashboard's Learnings page).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope": {"type": "string", "enum": ["global", "repo", "learned"]},
                "action": {
                    "type": "string",
                    "enum": ["create", "delete", "toggle", "approve", "reject"],
                },
                "owner": {"type": "string"},
                "repo": {"type": "string"},
                "rule_id": {"type": "integer"},
                "title": {
                    "type": "string",
                    "description": "Short rule title when action='create'.",
                },
                "content": {
                    "type": "string",
                    "description": "Rule instructions/body when action='create'.",
                },
                "rule": {
                    "type": "string",
                    "description": "Alias for content when action='create'.",
                },
            },
            "required": ["scope", "action"],
        },
    },
    {
        "name": "mira_blast_radius",
        "description": "Query Mira's persistent cross-file and cross-repo blast-radius graph for owner/repo.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
                "repo": {"type": "string"},
                "changed_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional file paths to trace downstream dependents for. Omit to list the highest-impact files.",
                },
            },
            "required": ["owner", "repo"],
        },
    },
]


def _safe_path_segment(value: Any, name: str, *, allow_slash: bool = False) -> str:
    """Validate and URL-encode a path parameter so it cannot traverse admin routes."""
    from urllib.parse import quote

    raw = str(value or "").strip()
    if (
        not raw
        or any(ch in raw for ch in ("?", "#", "\\", "\r", "\n"))
        or any(ch.isspace() for ch in raw)
    ):
        raise MiraDashboardError(f"Invalid {name}: {value!r}")
    parts = raw.split("/") if allow_slash else [raw]
    if not allow_slash and "/" in raw:
        raise MiraDashboardError(f"Invalid {name}: must not contain '/'")
    if any(p in {"", ".", ".."} for p in parts):
        raise MiraDashboardError(f"Invalid {name}: path traversal segment not allowed")
    return "/".join(quote(p, safe="") for p in parts)


def _safe_rule_id(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        raise MiraDashboardError(f"Invalid rule_id: {value!r}")
    if isinstance(value, float) and not value.is_integer():
        raise MiraDashboardError(f"Invalid rule_id: {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise MiraDashboardError(f"Invalid rule_id: {value!r}") from exc
    if parsed < 0:
        raise MiraDashboardError(f"Invalid rule_id: {value!r}")
    return parsed


def _clamp_limit(value: Any, default: int, *, maximum: int = 200) -> int:
    if value is None:
        return default
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, min(maximum, n))


class MiraMcpServer:
    """Handles MCP JSON-RPC 2.0 requests and dispatches Mira control tools."""

    def __init__(self, client: MiraDashboardClient) -> None:
        self.client = client

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}

        if name == "mira_status":
            t3_params: dict[str, Any] = {}
            if args.get("refresh_t3"):
                t3_params["refresh"] = "true"
            if args.get("model_search"):
                t3_params["search"] = str(args["model_search"])
            health, version, t3_status, indexing, stats = await asyncio.gather(
                self.client.request_json("GET", "/health", require_auth=False),
                self.client.request_json("GET", "/api/version"),
                self.client.request_json(
                    "GET", "/api/settings/t3code/status", params=t3_params or None
                ),
                self.client.request_json("GET", "/api/indexing/status"),
                self.client.request_json("GET", "/api/stats"),
            )
            return {
                "health": health,
                "version": version,
                "t3code": t3_status,
                "indexing": indexing,
                "stats": stats,
            }

        if name == "mira_models_get":
            models, t3 = await asyncio.gather(
                self.client.request_json("GET", "/api/settings/models"),
                self.client.request_json("GET", "/api/settings/t3code/status"),
            )
            return {
                "backend": models.get("backend"),
                "indexing_model": models.get("indexing_model"),
                "indexing_source": models.get("indexing_source"),
                "review_model": models.get("review_model"),
                "review_source": models.get("review_source"),
                "security_model": models.get("security_model"),
                "security_source": models.get("security_source"),
                "review_thinking_mode": models.get("review_thinking_mode"),
                "api_style": models.get("api_style"),
                "config_defaults": {
                    "indexing_model": models.get("config_indexing_model"),
                    "review_model": models.get("config_review_model"),
                    "security_model": models.get("config_security_model"),
                },
                "t3code": {
                    "connected": t3.get("connected"),
                    "endpoint": t3.get("endpoint"),
                    "routing": t3.get("routing"),
                    "fallback": t3.get("fallback"),
                    "max_concurrent_threads": t3.get("max_concurrent_threads"),
                    "profile": t3.get("profile"),
                    "available_profiles": t3.get("profiles"),
                },
            }

        if name == "mira_models_set":
            updated: dict[str, Any] = {}
            model_fields = {
                "indexing_model",
                "review_model",
                "security_model",
                "review_thinking_mode",
            }
            if any(k in args for k in model_fields):
                current = await self.client.request_json("GET", "/api/settings/models")

                def _opt_str(key: str, source_key: str) -> str:
                    if key in args and args[key] is not None:
                        return str(args[key])
                    return (
                        str(current.get(key) or "")
                        if current.get(source_key) == "dashboard"
                        else ""
                    )

                thinking_raw = (
                    args.get("review_thinking_mode") if "review_thinking_mode" in args else None
                )
                thinking = (
                    str(thinking_raw)
                    if thinking_raw is not None
                    else str(current.get("review_thinking_mode") or "off")
                )
                payload = {
                    "indexing_model": _opt_str("indexing_model", "indexing_source"),
                    "review_model": _opt_str("review_model", "review_source"),
                    "security_model": _opt_str("security_model", "security_source"),
                    "review_thinking_mode": thinking,
                    "api_style": str(current.get("api_style") or "chat"),
                }
                updated["models"] = await self.client.request_json(
                    "PUT", "/api/settings/models", json_body=payload
                )

            t3_fields = {
                "routing",
                "fallback_enabled",
                "fallback_targets",
                "fallback_on_usage_limit",
                "fallback_on_error",
                "max_concurrent_threads",
                "profile",
            }
            t3_payload = {k: args[k] for k in t3_fields if k in args and args[k] is not None}
            if t3_payload:
                updated["t3code"] = await self.client.request_json(
                    "PUT", "/api/settings/t3code", json_body=t3_payload
                )

            if not updated:
                raise MiraDashboardError("No model or T3 Code fields provided to update.")
            updated["current"] = await self.call_tool("mira_models_get")
            return updated

        if name == "mira_repos_list":
            repos = await self.client.request_json("GET", "/api/repos")
            search = str(args.get("search") or "").strip().lower()
            status_filter = str(args.get("status") or "").strip().lower()
            limit = _clamp_limit(args.get("limit"), 50)
            filtered = []
            for r in repos:
                full = f"{r.get('owner', '')}/{r.get('repo', '')}".lower()
                if search and search not in full:
                    continue
                if status_filter and str(r.get("status") or "").lower() != status_filter:
                    continue
                filtered.append(r)
            return {"total": len(filtered), "repos": filtered[:limit]}

        if name == "mira_repo_detail":
            owner = _safe_path_segment(args.get("owner"), "owner", allow_slash=True)
            repo = _safe_path_segment(args.get("repo"), "repo")
            reviews_limit = _clamp_limit(args.get("reviews_limit"), 10)
            detail, reviews = await asyncio.gather(
                self.client.request_json("GET", f"/api/repos/{owner}/{repo}"),
                self.client.request_json(
                    "GET", f"/api/repos/{owner}/{repo}/reviews", params={"limit": reviews_limit}
                ),
            )
            include_files = bool(args.get("include_files"))
            if isinstance(detail, dict):
                detail_copy = dict(detail)
                embedded_files = detail_copy.pop("files", None)
                out: dict[str, Any] = {"repo": detail_copy, "recent_reviews": reviews}
                if include_files:
                    out["files"] = (
                        embedded_files
                        if embedded_files is not None
                        else await self.client.request_json(
                            "GET", f"/api/repos/{owner}/{repo}/files"
                        )
                    )
                return out
            return {"repo": detail, "recent_reviews": reviews}

        if name == "mira_repos_sync":
            return await self.client.request_json("POST", "/api/repos/sync")

        if name == "mira_index_start":
            owner = _safe_path_segment(args.get("owner"), "owner", allow_slash=True)
            repo = _safe_path_segment(args.get("repo"), "repo")
            full = bool(args.get("full", False))
            return await self.client.request_json(
                "POST",
                f"/api/repos/{owner}/{repo}/index",
                params={"full": "true" if full else "false"},
            )

        if name == "mira_index_cancel":
            owner = _safe_path_segment(args.get("owner"), "owner", allow_slash=True)
            repo = _safe_path_segment(args.get("repo"), "repo")
            return await self.client.request_json("DELETE", f"/api/repos/{owner}/{repo}/index")

        if name == "mira_index_status":
            jobs = await self.client.request_json("GET", "/api/indexing/status")
            return {"jobs": jobs}

        if name == "mira_reviews_activity":
            limit = _clamp_limit(args.get("limit"), 20)
            return await self.client.request_json("GET", "/api/activity", params={"limit": limit})

        if name == "mira_rules_list":
            scope = str(args.get("scope") or "global")
            if scope == "global":
                return {
                    "scope": "global",
                    "rules": await self.client.request_json("GET", "/api/rules/global"),
                }
            if scope == "learned":
                return {
                    "scope": "learned",
                    "rules": await self.client.request_json("GET", "/api/learned-rules"),
                }
            owner = _safe_path_segment(args.get("owner"), "owner", allow_slash=True)
            repo = _safe_path_segment(args.get("repo"), "repo")
            return {
                "scope": "repo",
                "rules": await self.client.request_json("GET", f"/api/repos/{owner}/{repo}/rules"),
            }

        if name == "mira_rules_manage":
            scope = str(args.get("scope") or "")
            action = str(args.get("action") or "")

            def _rule_create_body() -> dict[str, str]:
                content = str(args.get("content") or args.get("rule") or "").strip()
                if not content:
                    raise MiraDashboardError("content (or rule) is required when action='create'")
                title = str(args.get("title") or "").strip() or content.splitlines()[0][:80]
                return {"title": title, "content": content}

            if scope == "global":
                if action == "create":
                    return await self.client.request_json(
                        "POST", "/api/rules/global", json_body=_rule_create_body()
                    )
                if action == "delete" and args.get("rule_id") is not None:
                    rid = _safe_rule_id(args.get("rule_id"))
                    return await self.client.request_json("DELETE", f"/api/rules/global/{rid}")
                if action == "toggle" and args.get("rule_id") is not None:
                    rid = _safe_rule_id(args.get("rule_id"))
                    return await self.client.request_json(
                        "PATCH", f"/api/rules/global/{rid}/toggle"
                    )
                raise MiraDashboardError(
                    f"Unsupported global rule action {action!r} (check rule_id)"
                )

            if scope == "repo":
                owner = _safe_path_segment(args.get("owner"), "owner", allow_slash=True)
                repo = _safe_path_segment(args.get("repo"), "repo")
                if action == "create":
                    return await self.client.request_json(
                        "POST", f"/api/repos/{owner}/{repo}/rules", json_body=_rule_create_body()
                    )
                if action == "delete" and args.get("rule_id") is not None:
                    rid = _safe_rule_id(args.get("rule_id"))
                    return await self.client.request_json(
                        "DELETE", f"/api/repos/{owner}/{repo}/rules/{rid}"
                    )
                raise MiraDashboardError(f"Unsupported repo rule action {action!r} (check rule_id)")

            if scope == "learned":
                owner = _safe_path_segment(args.get("owner"), "owner", allow_slash=True)
                repo = _safe_path_segment(args.get("repo"), "repo")
                rid = _safe_rule_id(args.get("rule_id"))
                if action in {"approve", "reject"}:
                    return await self.client.request_json(
                        "POST", f"/api/learned-rules/{owner}/{repo}/{rid}/{action}"
                    )
                if action == "delete":
                    return await self.client.request_json(
                        "DELETE", f"/api/learned-rules/{owner}/{repo}/{rid}"
                    )
                raise MiraDashboardError(f"Unsupported learned rule action {action!r}")

            raise MiraDashboardError(f"Unknown scope {scope!r}")

        if name == "mira_blast_radius":
            owner = _safe_path_segment(args.get("owner"), "owner", allow_slash=True)
            repo = _safe_path_segment(args.get("repo"), "repo")
            paths = args.get("changed_paths") or []
            params = {"changed_paths": ",".join(str(p) for p in paths)} if paths else None
            return await self.client.request_json(
                "GET", f"/api/repos/{owner}/{repo}/blast-radius", params=params
            )

        raise MiraDashboardError(f"Unknown tool: {name}")

    async def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request/notification and return a response dict or None."""
        method = msg.get("method")
        req_id = msg.get("id")
        raw_params = msg.get("params")
        params = raw_params if isinstance(raw_params, dict) else {}

        # Notifications carry no id and expect no reply.
        if req_id is None:
            return None

        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or MCP_PROTOCOL_VERSION)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_ver,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                result = await self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(result, indent=2, default=str),
                            }
                        ],
                        "structuredContent": result,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": str(exc)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


async def run_stdio_server(
    *,
    base_url: str = "http://127.0.0.1:8000",
    username: str = "admin",
    password: str = "",
    password_file: str | None = None,
) -> None:
    """Run the newline-delimited JSON-RPC 2.0 MCP server over stdin/stdout."""
    async with MiraDashboardClient(
        base_url=base_url,
        username=username,
        password=password,
        password_file=password_file,
    ) as client:
        server = MiraMcpServer(client)
        loop = asyncio.get_running_loop()
        while True:
            raw_line = await loop.run_in_executor(None, sys.stdin.readline)
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err_resp) + "\n")
                sys.stdout.flush()
                continue
            if not isinstance(msg, dict):
                continue
            response = await server.handle_message(msg)
            if response is not None:
                sys.stdout.write(json.dumps(response, default=str) + "\n")
                sys.stdout.flush()
