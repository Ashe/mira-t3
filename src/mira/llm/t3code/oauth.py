"""Official MCP OAuth 2.1 + PKCE helper for authenticating Mira with T3 Code.

Uses T3 Code's documented RFC 7591 dynamic client registration and PKCE S256
endpoints (`/oauth/mcp/register`, `/oauth/mcp/authorize`, `/oauth/mcp/decision`,
`/oauth/mcp/token`) to obtain a dedicated, revocable, least-privilege
`subject: "mcp-client"` Bearer token.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import secrets
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from mira.llm.t3code.models import normalize_t3_endpoint


@dataclass(frozen=True)
class T3OAuthTokenResult:
    """Result of completing the T3 Code MCP OAuth 2.1 flow."""

    access_token: str
    token_type: str
    expires_in: int | None
    scope: str | None
    client_id: str


def _origin_from_endpoint(endpoint: str) -> str:
    normalized = normalize_t3_endpoint(endpoint)
    parsed = urlparse(normalized)
    return f"{parsed.scheme}://{parsed.netloc}"


def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


async def register_mcp_client(
    origin: str,
    *,
    redirect_uri: str,
    client_name: str = "Mira Code Reviewer",
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Dynamically register Mira as a public PKCE MCP OAuth client (RFC 7591)."""
    async with httpx.AsyncClient(timeout=20.0, transport=transport) as client:
        resp = await client.post(
            f"{origin.rstrip('/')}/oauth/mcp/register",
            json={
                "client_name": client_name,
                "redirect_uris": [redirect_uri],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        resp.raise_for_status()
        return dict(resp.json())


async def exchange_authorization_code(
    origin: str,
    *,
    client_id: str,
    code: str,
    redirect_uri: str,
    code_verifier: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> T3OAuthTokenResult:
    """Exchange an approved PKCE authorization code for an `mcp-client` Bearer token."""
    async with httpx.AsyncClient(timeout=20.0, transport=transport) as client:
        resp = await client.post(
            f"{origin.rstrip('/')}/oauth/mcp/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": code_verifier,
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        return T3OAuthTokenResult(
            access_token=str(payload["access_token"]),
            token_type=str(payload.get("token_type") or "Bearer"),
            expires_in=int(payload["expires_in"])
            if payload.get("expires_in") is not None
            else None,
            scope=str(payload["scope"]) if payload.get("scope") else None,
            client_id=client_id,
        )


async def authorize_with_approval_code(
    endpoint: str,
    *,
    approval_code: str,
    access: str = "auto",
    client_name: str = "Mira Code Reviewer",
    transport: httpx.AsyncBaseTransport | None = None,
) -> T3OAuthTokenResult:
    """Headless MCP OAuth 2.1 flow approved via a T3 Code one-time approval code.

    Generate an approval code in T3 Code (level-bound prefixes: `READ-`,
    `SUPERVISED-`, `EDITS-`, `AUTO-`, `FULL-`) and pass it here so Mira receives
    a dedicated `mcp-client` Bearer token without needing a browser redirect.
    """
    origin = _origin_from_endpoint(endpoint)
    redirect_uri = "http://127.0.0.1:43119/mira-t3-callback"
    reg = await register_mcp_client(
        origin, redirect_uri=redirect_uri, client_name=client_name, transport=transport
    )
    client_id = str(reg["client_id"])
    verifier, challenge = _pkce_pair()
    state = secrets.token_urlsafe(24)

    auth_params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": state,
        "resource": normalize_t3_endpoint(endpoint),
    }
    async with httpx.AsyncClient(
        timeout=20.0, transport=transport, follow_redirects=False
    ) as client:
        # 1. Start authorization -> server redirects to /connect-agent?<signed params>
        auth_resp = await client.get(f"{origin}/oauth/mcp/authorize", params=auth_params)
        if auth_resp.status_code not in (302, 303, 307):
            auth_resp.raise_for_status()
            raise RuntimeError(f"Unexpected authorize status: {auth_resp.status_code}")
        location = auth_resp.headers.get("location") or ""
        query = parse_qs(urlparse(location).query)
        redirect_state = query.get("state", [""])[0]
        if not secrets.compare_digest(redirect_state, state):
            raise RuntimeError("T3 Code OAuth authorize state mismatch.")
        authorization: dict[str, str] = {
            "client_id": query.get("client_id", [client_id])[0],
            "redirect_uri": query.get("redirect_uri", [redirect_uri])[0],
            "response_type": query.get("response_type", ["code"])[0],
            "code_challenge": query.get("code_challenge", [challenge])[0],
            "code_challenge_method": query.get("code_challenge_method", ["S256"])[0],
            "state": state,
            "resource": query.get("resource", [auth_params["resource"]])[0],
        }
        if "scope" in query:
            authorization["scope"] = query["scope"][0]

        decision_payload: dict[str, Any] = {
            "authorization": authorization,
            "decision": {
                "_tag": "pairing-code",
                "access": access,
                "code": approval_code.strip(),
            },
        }

        decision_resp = await client.post(f"{origin}/oauth/mcp/decision", json=decision_payload)
        decision_resp.raise_for_status()
        decided = decision_resp.json()
        redirect_to = str(decided.get("redirectTo") or "")
        callback_query = parse_qs(urlparse(redirect_to).query)
        if "error" in callback_query:
            err_desc = callback_query.get("error_description", callback_query["error"])[0]
            raise RuntimeError(f"T3 Code OAuth approval rejected: {err_desc}")
        callback_state = callback_query.get("state", [""])[0]
        if not secrets.compare_digest(callback_state, state):
            raise RuntimeError("T3 Code OAuth callback state mismatch.")
        code = callback_query.get("code", [""])[0]
        if not code:
            raise RuntimeError("T3 Code OAuth decision did not return an authorization code.")

    return await exchange_authorization_code(
        origin,
        client_id=client_id,
        code=code,
        redirect_uri=redirect_uri,
        code_verifier=verifier,
        transport=transport,
    )


async def authorize_interactive(
    endpoint: str,
    *,
    client_name: str = "Mira Code Reviewer",
    on_authorize_url: Any = None,
    timeout_seconds: float = 180.0,
) -> T3OAuthTokenResult:
    """Interactive browser MCP OAuth 2.1 flow using a temporary localhost callback."""
    origin = _origin_from_endpoint(endpoint)
    verifier, challenge = _pkce_pair()
    state = secrets.token_urlsafe(24)
    loop = asyncio.get_running_loop()
    result_future: asyncio.Future[tuple[str | None, str | None]] = loop.create_future()

    async def _handle_callback(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            try:
                raw = await asyncio.wait_for(reader.read(8192), timeout=10.0)
            except TimeoutError:
                return
            if not raw:
                return
            lines = raw.decode("utf-8", errors="replace").splitlines()
            if not lines:
                return
            first_line = lines[0]
            req_target = first_line.split(" ", 2)[1] if " " in first_line else "/"
            parsed_req = urlparse(req_target)
            if parsed_req.path != "/callback":
                resp_404 = (
                    "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
                writer.write(resp_404.encode("ascii"))
                await writer.drain()
                return
            params = parse_qs(parsed_req.query)
            returned_state = params.get("state", [""])[0]
            if not secrets.compare_digest(returned_state, state):
                body = "State mismatch. Please retry `mira t3-auth`."
                if not result_future.done():
                    result_future.set_result((None, "OAuth state mismatch"))
            elif "error" in params:
                err = params.get("error_description", params["error"])[0]
                body = f"Authorization failed: {err}"
                if not result_future.done():
                    result_future.set_result((None, err))
            else:
                code = params.get("code", [""])[0]
                body = "Mira is now authorized with T3 Code. You may close this tab."
                if not result_future.done():
                    result_future.set_result((code or None, None if code else "Missing code"))
            response = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/plain; charset=utf-8\r\n"
                f"Content-Length: {len(body.encode('utf-8'))}\r\n"
                "Connection: close\r\n\r\n"
                f"{body}"
            )
            writer.write(response.encode("utf-8"))
            await writer.drain()
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    server = await asyncio.start_server(_handle_callback, host="127.0.0.1", port=0)
    try:
        sock = server.sockets[0]
        port = int(sock.getsockname()[1])
        redirect_uri = f"http://127.0.0.1:{port}/callback"
        reg = await register_mcp_client(origin, redirect_uri=redirect_uri, client_name=client_name)
        client_id = str(reg["client_id"])
        authorize_url = f"{origin}/oauth/mcp/authorize?" + urlencode(
            {
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": state,
                "resource": normalize_t3_endpoint(endpoint),
            }
        )
        if callable(on_authorize_url):
            on_authorize_url(authorize_url)
        code, error = await asyncio.wait_for(result_future, timeout=timeout_seconds)
        if error or not code:
            raise RuntimeError(f"T3 Code OAuth failed: {error or 'missing code'}")
    finally:
        server.close()
        await server.wait_closed()

    return await exchange_authorization_code(
        origin,
        client_id=client_id,
        code=code,
        redirect_uri=redirect_uri,
        code_verifier=verifier,
    )


def write_token_file(path: Path | str, token: str) -> Path:
    """Persist a T3 Code OAuth token to disk atomically with strict `0600` permissions."""
    import os

    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    # Fresh 0600 inode swapped in atomically, so fds held on an old file never see the token.
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            if hasattr(os, "fchmod"):  # absent on Windows before 3.13
                os.fchmod(fh.fileno(), 0o600)  # mkstemp's 0600 is subject to umask
            fh.write(token.strip() + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return target
