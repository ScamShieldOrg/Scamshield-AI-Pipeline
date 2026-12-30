"""Neon Serverless Postgres HTTP SQL transport (HTTPS port 443).

Used when ``DB_TRANSPORT=neon_http`` in environments where outbound TCP port
5432 is blocked (e.g. Hugging Face Spaces Free). Implements the minimal subset
of the DB-API / psycopg3 Connection & Cursor interface used by ScamShield.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Iterable
from urllib.parse import urlsplit
from uuid import UUID

import httpx

logger = logging.getLogger("ScamShield.NeonHttp")

DEFAULT_NEON_HTTP_TIMEOUT_SECONDS = 10.0

_CLIENTS_LOCK = threading.Lock()
_CLIENTS: dict[tuple[int, str], httpx.Client] = {}

_BOOL_OIDS = frozenset({16})
_INT_OIDS = frozenset({20, 21, 23})
_FLOAT_OIDS = frozenset({700, 701, 1700})
_JSON_OIDS = frozenset({114, 3802})
_TIMESTAMP_OIDS = frozenset({1114, 1184})

_CREDENTIAL_URL_RE = re.compile(r"://[^/@\s]+@")
_SHORT_TZ_RE = re.compile(r"([+-]\d{2})$")
_DOLLAR_TAG_RE = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*\$|\$\$")


@dataclass(frozen=True)
class NeonHttpConfig:
    endpoint_url: str
    connection_string: str
    timeout_seconds: float


def _sanitize_error(message: str) -> str:
    return _CREDENTIAL_URL_RE.sub("://***@", message)


def parse_neon_http_config(
    database_url: str,
    *,
    timeout_seconds: float | None = None,
) -> NeonHttpConfig:
    """Parse a Postgres connection string into a Neon HTTPS ``/sql`` config."""
    raw_url = (database_url or "").strip()
    if not raw_url:
        raise ValueError("DATABASE_URL is required for DB_TRANSPORT=neon_http")
    parsed = urlsplit(raw_url)
    if not parsed.hostname:
        raise ValueError("DATABASE_URL is missing a hostname for DB_TRANSPORT=neon_http")

    if timeout_seconds is None:
        raw_timeout = os.getenv("NEON_HTTP_TIMEOUT_SECONDS", str(DEFAULT_NEON_HTTP_TIMEOUT_SECONDS)).strip()
        resolved_timeout = float(raw_timeout) if raw_timeout else DEFAULT_NEON_HTTP_TIMEOUT_SECONDS
    else:
        resolved_timeout = float(timeout_seconds)

    return NeonHttpConfig(
        endpoint_url=f"https://{parsed.hostname}/sql",
        connection_string=raw_url,
        timeout_seconds=max(0.5, resolved_timeout),
    )


def _match_dollar_tag(sql: str, index: int) -> str | None:
    match = _DOLLAR_TAG_RE.match(sql, index)
    return match.group(0) if match else None


def convert_psycopg_sql(sql: str) -> str:
    """Convert unquoted psycopg ``%s`` placeholders to ``$1``, ``$2``, ... and ``%%`` to ``%``."""
    out: list[str] = []
    n = len(sql)
    i = 0
    param_index = 0

    while i < n:
        ch = sql[i]

        # Single-quoted SQL string literal (with '' escapes)
        if ch == "'":
            start = i
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(sql[start:i])
            continue

        # Double-quoted SQL identifier (with "" escapes)
        if ch == '"':
            start = i
            i += 1
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(sql[start:i])
            continue

        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            start = i
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append(sql[start:i])
            continue

        # Block comment: /* ... */ (supports nesting per Postgres)
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            start = i
            i += 2
            depth = 1
            while i < n and depth > 0:
                if sql[i] == "/" and i + 1 < n and sql[i + 1] == "*":
                    depth += 1
                    i += 2
                elif sql[i] == "*" and i + 1 < n and sql[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            out.append(sql[start:i])
            continue

        # Dollar-quoted string literal: $$...$$ or $tag$...$tag$
        if ch == "$":
            tag = _match_dollar_tag(sql, i)
            if tag is not None:
                start = i
                end = sql.find(tag, i + len(tag))
                if end == -1:
                    i = n
                else:
                    i = end + len(tag)
                out.append(sql[start:i])
                continue

        # Psycopg placeholder %s or escaped literal %%
        if ch == "%" and i + 1 < n:
            nxt = sql[i + 1]
            if nxt == "s":
                param_index += 1
                out.append(f"${param_index}")
                i += 2
                continue
            if nxt == "%":
                out.append("%")
                i += 2
                continue

        out.append(ch)
        i += 1

    return "".join(out)


def _has_executable_sql(statement: str) -> bool:
    """Return True if ``statement`` contains non-whitespace tokens outside SQL comments."""
    n = len(statement)
    i = 0
    while i < n:
        ch = statement[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and i + 1 < n and statement[i + 1] == "-":
            i += 2
            while i < n and statement[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and statement[i + 1] == "*":
            i += 2
            depth = 1
            while i < n and depth > 0:
                if statement[i] == "/" and i + 1 < n and statement[i + 1] == "*":
                    depth += 1
                    i += 2
                elif statement[i] == "*" and i + 1 < n and statement[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        return True
    return False


def split_sql_statements(sql: str) -> list[str]:
    """Split a multi-statement SQL script on unquoted/uncommented semicolons."""
    statements: list[str] = []
    buf: list[str] = []
    n = len(sql)
    i = 0

    while i < n:
        ch = sql[i]

        if ch == "'":
            start = i
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            buf.append(sql[start:i])
            continue

        if ch == '"':
            start = i
            i += 1
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            buf.append(sql[start:i])
            continue

        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            start = i
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            buf.append(sql[start:i])
            continue

        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            start = i
            i += 2
            depth = 1
            while i < n and depth > 0:
                if sql[i] == "/" and i + 1 < n and sql[i + 1] == "*":
                    depth += 1
                    i += 2
                elif sql[i] == "*" and i + 1 < n and sql[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            buf.append(sql[start:i])
            continue

        if ch == "$":
            tag = _match_dollar_tag(sql, i)
            if tag is not None:
                start = i
                end = sql.find(tag, i + len(tag))
                if end == -1:
                    i = n
                else:
                    i = end + len(tag)
                buf.append(sql[start:i])
                continue

        if ch == ";":
            stmt = "".join(buf).strip()
            buf.clear()
            if stmt and _has_executable_sql(stmt):
                statements.append(stmt)
            i += 1
            continue

        buf.append(ch)
        i += 1

    trailing = "".join(buf).strip()
    if trailing and _has_executable_sql(trailing):
        statements.append(trailing)

    return statements


def serialize_param(value: Any) -> Any:
    """Serialize a Python/psycopg parameter value into a JSON-compatible Neon parameter."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "obj") and hasattr(value, "dumps"):
        return json.dumps(value.obj, ensure_ascii=False, default=str)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "\\x" + bytes(value).hex()
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value


def _parse_timestamp(value: str) -> datetime | str:
    candidate = value.strip()
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    else:
        candidate = _SHORT_TZ_RE.sub(r"\1:00", candidate)
    try:
        return datetime.fromisoformat(candidate)
    except ValueError:
        return value


def coerce_value(value: Any, data_type_oid: int | None) -> Any:
    """Coerce a single cell returned by Neon's ``/sql`` array-mode endpoint."""
    if value is None or data_type_oid is None:
        return value
    if data_type_oid in _BOOL_OIDS:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"t", "true", "1", "yes"}
        return bool(value)
    if data_type_oid in _INT_OIDS:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return int(value)
    if data_type_oid in _FLOAT_OIDS:
        if isinstance(value, float):
            return value
        return float(value)
    if data_type_oid in _JSON_OIDS:
        if isinstance(value, str):
            return json.loads(value)
        return value
    if data_type_oid in _TIMESTAMP_OIDS:
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            return _parse_timestamp(value)
    return value


def coerce_row(raw_row: list[Any], fields: list[dict[str, Any]]) -> tuple[Any, ...]:
    """Convert one array-mode Neon row into a typed Python tuple matching psycopg3."""
    return tuple(
        coerce_value(
            cell,
            fields[idx].get("dataTypeID") if idx < len(fields) else None,
        )
        for idx, cell in enumerate(raw_row)
    )


def get_http_client(endpoint_url: str) -> httpx.Client:
    """Return a shared, pooled ``httpx.Client`` keyed by ``(pid, endpoint_url)``."""
    client_key = (os.getpid(), endpoint_url)
    with _CLIENTS_LOCK:
        client = _CLIENTS.get(client_key)
        if client is not None and not client.is_closed:
            return client
        client = httpx.Client(
            limits=httpx.Limits(
                max_connections=20,
                max_keepalive_connections=10,
                keepalive_expiry=60.0,
            ),
        )
        _CLIENTS[client_key] = client
        return client


def close_all_http_clients() -> None:
    """Close all cached Neon HTTP clients cleanly."""
    with _CLIENTS_LOCK:
        clients = list(_CLIENTS.values())
        _CLIENTS.clear()
    for client in clients:
        try:
            if not client.is_closed:
                client.close()
        except Exception as exc:
            logger.debug("Error closing Neon HTTP client: %s", exc)


class NeonHttpCursor:
    """Minimal DB-API / psycopg3-compatible cursor backed by Neon's ``/sql`` HTTPS API."""

    def __init__(self, connection: NeonHttpConnection) -> None:
        self._connection = connection
        self._rows: list[tuple[Any, ...]] = []
        self._index = 0

    def __enter__(self) -> NeonHttpCursor:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def execute(self, sql: str, params: Iterable[Any] | None = None) -> NeonHttpCursor:
        self._rows = []
        self._index = 0

        if params is None:
            statements = split_sql_statements(sql)
            for statement in statements:
                self._rows = self._connection._execute_single(statement, None)
            self._index = 0
            return self

        converted_sql = convert_psycopg_sql(sql)
        serialized_params = [serialize_param(p) for p in params]
        self._rows = self._connection._execute_single(converted_sql, serialized_params)
        self._index = 0
        return self

    def fetchone(self) -> tuple[Any, ...] | None:
        if self._index >= len(self._rows):
            return None
        row = self._rows[self._index]
        self._index += 1
        return row

    def fetchall(self) -> list[tuple[Any, ...]]:
        rows = self._rows[self._index:]
        self._index = len(self._rows)
        return rows


class NeonHttpConnection:
    """Minimal DB-API / psycopg3-compatible connection over Neon's HTTPS ``/sql`` endpoint.

    Note:
        Neon's ``/sql`` endpoint is stateless; every executed statement auto-commits
        independently. ``commit()`` and ``rollback()`` are no-ops, so multi-statement
        writes must be ordered to remain safe and idempotent if interrupted mid-flight.
    """

    def __init__(self, config: NeonHttpConfig, *, connect_timeout: float = 5.0) -> None:
        self.config = config
        connect_sec = max(0.5, float(connect_timeout))
        self._timeout = httpx.Timeout(
            connect=connect_sec,
            read=config.timeout_seconds,
            write=config.timeout_seconds,
            pool=connect_sec,
        )
        self._client = get_http_client(config.endpoint_url)

    def __enter__(self) -> NeonHttpConnection:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def cursor(self) -> NeonHttpCursor:
        return NeonHttpCursor(self)

    def execute(self, sql: str, params: Iterable[Any] | None = None) -> NeonHttpCursor:
        cur = self.cursor()
        cur.execute(sql, params)
        return cur

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def _execute_single(self, query: str, params: list[Any] | None) -> list[tuple[Any, ...]]:
        headers = {
            "Content-Type": "application/json",
            "Neon-Connection-String": self.config.connection_string,
            "Neon-Array-Mode": "true",
            "Neon-Raw-Text-Output": "false",
        }
        body: dict[str, Any] = {"query": query, "params": params if params is not None else []}
        try:
            response = self._client.post(
                self.config.endpoint_url,
                json=body,
                headers=headers,
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            raise RuntimeError(_sanitize_error(f"Neon HTTP request failed: {type(exc).__name__}: {exc}")) from None

        if response.status_code >= 400:
            detail = ""
            try:
                err_payload = response.json()
                if isinstance(err_payload, dict):
                    msg = str(err_payload.get("message") or err_payload.get("detail") or "").strip()
                    code = str(err_payload.get("code") or "").strip()
                    detail = f"{code}: {msg}" if (code and msg) else (msg or code)
            except ValueError:
                detail = response.text[:200].strip()
            sanitized = _sanitize_error(detail) or f"HTTP {response.status_code}"
            raise RuntimeError(f"Neon HTTP SQL error ({response.status_code}): {sanitized}")

        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(f"Neon HTTP returned invalid JSON: {type(exc).__name__}") from None

        raw_rows = payload.get("rows") or []
        fields = payload.get("fields") or []
        return [coerce_row(row, fields) for row in raw_rows]
