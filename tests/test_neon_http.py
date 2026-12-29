"""Unit and mocked end-to-end tests for Neon HTTPS SQL transport."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from psycopg.types.json import Json

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline import db_pool, neon_http
from pipeline.neon_http import (
    NeonHttpConnection,
    coerce_row,
    coerce_value,
    convert_psycopg_sql,
    parse_neon_http_config,
    serialize_param,
    split_sql_statements,
)
from pipeline.persistence import CORE_SCHEMA_SQL, check_database
from pipeline.rag import MODEL_NAME, MODEL_REVISION, RagRetriever, _HYBRID_RETRIEVE_SQL
from pipeline.tier2_cache import Tier2CacheManager

NEON_TEST_URL = "postgresql://neondb_owner:super_secret_pw@ep-test-123.ap-southeast-1.aws.neon.tech/neondb?sslmode=require"
NEON_TEST_ENDPOINT = "https://ep-test-123.ap-southeast-1.aws.neon.tech/sql"


def _install_mock_client(monkeypatch: pytest.MonkeyPatch, handler) -> list[httpx.Request]:
    recorded: list[httpx.Request] = []

    def _wrapped(request: httpx.Request) -> httpx.Response:
        recorded.append(request)
        return handler(request)

    client = httpx.Client(transport=httpx.MockTransport(_wrapped))
    monkeypatch.setattr(neon_http, "get_http_client", lambda endpoint_url: client)
    return recorded


def test_parse_neon_http_config_defaults_and_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("NEON_HTTP_TIMEOUT_SECONDS", raising=False)
    cfg = parse_neon_http_config(NEON_TEST_URL)
    assert cfg.endpoint_url == NEON_TEST_ENDPOINT
    assert cfg.connection_string == NEON_TEST_URL
    assert cfg.timeout_seconds == 10.0

    monkeypatch.setenv("NEON_HTTP_TIMEOUT_SECONDS", "15.5")
    cfg_env = parse_neon_http_config(NEON_TEST_URL)
    assert cfg_env.timeout_seconds == 15.5

    cfg_override = parse_neon_http_config(NEON_TEST_URL, timeout_seconds=3.0)
    assert cfg_override.timeout_seconds == 3.0

    conn_cold = NeonHttpConnection(cfg, connect_timeout=1.0)
    assert conn_cold._timeout == 10.0

    conn_long = NeonHttpConnection(cfg, connect_timeout=25.0)
    assert conn_long._timeout == 25.0

    with pytest.raises(ValueError):
        parse_neon_http_config("")
    with pytest.raises(ValueError):
        parse_neon_http_config("not-a-valid-url")


def test_resolve_db_transport(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("DB_TRANSPORT", raising=False)
    assert db_pool.resolve_db_transport() == "psycopg"

    monkeypatch.setenv("DB_TRANSPORT", "neon_http")
    assert db_pool.resolve_db_transport() == "neon_http"

    monkeypatch.setenv("DB_TRANSPORT", "invalid_transport")
    with pytest.raises(ValueError):
        db_pool.resolve_db_transport()


def test_convert_psycopg_sql_quotes_comments_and_escaped_percent():
    sql = (
        "SELECT '%s ''quoted'' %%', col -- ignore %s and %%\n"
        "/* block %s /* nested %s */ %% */ "
        "FROM tbl WHERE a = %s AND b <%% %s AND c LIKE '100%%' AND d = %s"
    )
    converted = convert_psycopg_sql(sql)
    assert "'%s ''quoted'' %%'" in converted
    assert "-- ignore %s and %%" in converted
    assert "/* block %s /* nested %s */ %% */" in converted
    assert "WHERE a = $1 AND b <% $2 AND c LIKE '100%%' AND d = $3" in converted


def test_convert_psycopg_sql_on_real_hybrid_retrieve_sql():
    converted = convert_psycopg_sql(_HYBRID_RETRIEVE_SQL)
    for idx in range(1, 12):
        assert f"${idx}" in converted
    assert "$12" not in converted
    assert "%s" not in converted
    assert "AND $8 <% c.chunk_text" in converted
    assert "d.review_status = 'VERIFIED'" in converted


def test_split_sql_statements_respects_quotes_and_comments():
    script = """
    -- Leading comment; with semicolon
    CREATE TABLE t1 (name text DEFAULT 'a;b''c;d');
    /* Block comment;
       with; semicolons */
    INSERT INTO t1 VALUES ($$semi;colon;inside;dollar$$);
    -- Trailing comment only;
    """
    stmts = split_sql_statements(script)
    assert len(stmts) == 2
    assert "CREATE TABLE t1" in stmts[0]
    assert "'a;b''c;d'" in stmts[0]
    assert "$$semi;colon;inside;dollar$$" in stmts[1]


def test_split_sql_statements_on_real_core_and_rag_migrations():
    core_stmts = split_sql_statements(CORE_SCHEMA_SQL)
    assert len(core_stmts) == 12
    assert core_stmts[0].startswith("CREATE SEQUENCE IF NOT EXISTS ai_service_generated_core_check_id_seq")
    assert all(stmt.lstrip().upper().startswith("CREATE ") for stmt in core_stmts)

    rag_sql = (ROOT_DIR / "db" / "migrations" / "002_rag.sql").read_text(encoding="utf-8")
    rag_stmts = split_sql_statements(rag_sql)
    assert len(rag_stmts) == 14
    assert "CREATE EXTENSION IF NOT EXISTS vector" in rag_stmts[0]
    assert any(stmt.startswith("ALTER TABLE rag_documents") for stmt in rag_stmts)
    assert any("USING hnsw" in stmt for stmt in rag_stmts)
    assert any("USING gin" in stmt for stmt in rag_stmts)


def test_serialize_param_types():
    assert serialize_param(None) is None
    assert serialize_param(True) is True
    assert serialize_param(False) is False
    assert serialize_param(42) == 42
    assert serialize_param(0.75) == 0.75
    assert serialize_param("hello") == "hello"

    wrapped = Json({"verdict": "SCAM_RISK", "note": "Cảnh báo"})
    serialized_json = serialize_param(wrapped)
    assert isinstance(serialized_json, str)
    assert json.loads(serialized_json) == {"verdict": "SCAM_RISK", "note": "Cảnh báo"}

    dt = datetime(2026, 4, 17, 12, 30, 0, tzinfo=timezone.utc)
    assert serialize_param(dt) == "2026-04-17T12:30:00+00:00"
    assert serialize_param(date(2026, 4, 17)) == "2026-04-17"
    assert serialize_param(UUID("12345678-1234-5678-1234-567812345678")) == "12345678-1234-5678-1234-567812345678"
    assert serialize_param(Decimal("0.95123")) == "0.95123"


def test_coerce_value_and_coerce_row():
    assert coerce_value(None, 23) is None
    assert coerce_value("t", 16) is True
    assert coerce_value("f", 16) is False
    assert coerce_value("123", 20) == 123
    assert coerce_value("7", 21) == 7
    assert coerce_value("9", 23) == 9
    assert coerce_value("0.9125", 1700) == pytest.approx(0.9125)
    assert coerce_value('{"a": 1}', 3802) == {"a": 1}
    assert coerce_value({"a": 2}, 114) == {"a": 2}

    ts_pg = coerce_value("2026-04-17 10:00:00.123456+00", 1184)
    assert isinstance(ts_pg, datetime)
    assert ts_pg.tzinfo == timezone.utc

    ts_z = coerce_value("2026-04-17T10:00:00Z", 1184)
    assert isinstance(ts_z, datetime)
    assert ts_z.tzinfo == timezone.utc

    row = coerce_row(
        ["42", "t", "0.88", '{"ok": true}', "2026-04-17 10:00:00+00", "text"],
        [
            {"name": "id", "dataTypeID": 20},
            {"name": "active", "dataTypeID": 16},
            {"name": "score", "dataTypeID": 701},
            {"name": "meta", "dataTypeID": 3802},
            {"name": "created_at", "dataTypeID": 1184},
            {"name": "label", "dataTypeID": 25},
        ],
    )
    assert row[0] == 42
    assert row[1] is True
    assert row[2] == pytest.approx(0.88)
    assert row[3] == {"ok": True}
    assert isinstance(row[4], datetime)
    assert row[5] == "text"


def test_check_database_over_neon_http(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_TRANSPORT", "neon_http")
    monkeypatch.setenv("DATABASE_URL", NEON_TEST_URL)

    recorded = _install_mock_client(
        monkeypatch,
        lambda req: httpx.Response(
            200,
            json={"rows": [[1]], "fields": [{"name": "?column?", "dataTypeID": 23}]},
        ),
    )
    assert check_database() is True
    assert len(recorded) == 1
    req = recorded[0]
    assert str(req.url) == NEON_TEST_ENDPOINT
    assert req.headers["neon-connection-string"] == NEON_TEST_URL
    assert req.headers["neon-array-mode"] == "true"
    assert req.headers["neon-raw-text-output"] == "false"
    assert json.loads(req.content) == {"query": "SELECT 1", "params": []}

    _install_mock_client(
        monkeypatch,
        lambda req: httpx.Response(500, json={"message": "server error"}),
    )
    assert check_database() is False


def test_neon_http_sanitizes_credentials_in_errors(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_TRANSPORT", "neon_http")
    monkeypatch.setenv("DATABASE_URL", NEON_TEST_URL)

    def _boom(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed connecting with {NEON_TEST_URL}")

    _install_mock_client(monkeypatch, _boom)
    with pytest.raises(RuntimeError) as exc_info:
        with db_pool.get_connection() as conn:
            conn.execute("SELECT 1")
    assert "super_secret_pw" not in str(exc_info.value)
    assert "://***@" in str(exc_info.value)


def test_rag_retriever_over_neon_http_and_trgm_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("DB_TRANSPORT", "neon_http")
    monkeypatch.setenv("DATABASE_URL", NEON_TEST_URL)

    calibration = tmp_path / "threshold.json"
    calibration.write_text(
        json.dumps(
            {
                "embedding_model": MODEL_NAME,
                "embedding_version": MODEL_REVISION,
                "similarity_threshold": 0.80,
                "calibration_precision": 1.0,
                "holdout": {"precision": 1.0, "accepted": 2},
                "sample_count": 25,
            }
        ),
        encoding="utf-8",
    )

    class _Embedder:
        model_name = MODEL_NAME
        revision = MODEL_REVISION

        def encode(self, texts: list[str]) -> list[list[float]]:
            return [[0.5] + [0.0] * 1023 for _ in texts]

    # 1. Hybrid query succeeds over Neon HTTP
    recorded = _install_mock_client(
        monkeypatch,
        lambda req: httpx.Response(
            200,
            json={
                "rows": [
                    ["7", "Cảnh báo VCB", "https://example.org/vcb", "Mạo danh ngân hàng", "0.91", "hash-1", "0.72"],
                ],
                "fields": [
                    {"name": "id", "dataTypeID": 20},
                    {"name": "title", "dataTypeID": 1043},
                    {"name": "source_url", "dataTypeID": 1043},
                    {"name": "chunk_text", "dataTypeID": 25},
                    {"name": "dense_similarity", "dataTypeID": 701},
                    {"name": "chunk_hash", "dataTypeID": 1043},
                    {"name": "lexical_similarity", "dataTypeID": 700},
                ],
            },
        ),
    )

    chunks, meta = RagRetriever(_Embedder(), threshold_path=calibration).retrieve("Tài khoản VCB bị khóa")
    assert meta["status"] == "USED"
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == 7
    assert chunks[0]["dense_similarity"] == pytest.approx(0.91)
    payload = json.loads(recorded[0].content)
    assert "AND $8 <% c.chunk_text" in payload["query"]
    assert len(payload["params"]) == 11

    # 2. Missing pg_trgm word_similarity triggers dense-only fallback
    calls = {"n": 0}

    def _fallback_handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                400,
                json={"code": "42883", "message": "function word_similarity(text, text) does not exist"},
            )
        return httpx.Response(
            200,
            json={
                "rows": [["9", "Dense Only", "https://example.org/d", "Nội dung", "0.89", "hash-d"]],
                "fields": [
                    {"name": "id", "dataTypeID": 20},
                    {"name": "title", "dataTypeID": 1043},
                    {"name": "source_url", "dataTypeID": 1043},
                    {"name": "chunk_text", "dataTypeID": 25},
                    {"name": "similarity", "dataTypeID": 701},
                    {"name": "chunk_hash", "dataTypeID": 1043},
                ],
            },
        )

    _install_mock_client(monkeypatch, _fallback_handler)
    chunks_fb, meta_fb = RagRetriever(_Embedder(), threshold_path=calibration).retrieve("Tài khoản VCB bị khóa")
    assert calls["n"] == 2
    assert meta_fb["status"] == "USED"
    assert meta_fb["retrieval_method"] == "BGE_M3_DENSE_COSINE"
    assert chunks_fb[0]["chunk_id"] == 9


def test_tier2_cache_roundtrip_over_neon_http(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_TRANSPORT", "neon_http")
    monkeypatch.setenv("DATABASE_URL", NEON_TEST_URL)

    stored_rows: list[dict] = []

    def _cache_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        sql = body["query"]
        params = body["params"]
        if sql.lstrip().upper().startswith("INSERT INTO AI_ANALYSIS_CACHE"):
            stored_rows.append(
                {
                    "id": 101,
                    "input_type": params[0],
                    "exact_hash": params[1],
                    "indicator_hash": params[2],
                    "verdict": params[3],
                    "risk_level": params[4],
                    "confidence": params[5],
                    "routing_path": params[6],
                    "ai_snapshot": params[7],
                    "hit_count": 0,
                    "created_at": params[11],
                    "expires_at": params[12],
                }
            )
            return httpx.Response(200, json={"rows": [], "fields": []})
        if "SELECT id, verdict" in sql:
            row = stored_rows[-1]
            return httpx.Response(
                200,
                json={
                    "rows": [
                        [
                            str(row["id"]),
                            row["verdict"],
                            row["risk_level"],
                            str(row["confidence"]),
                            row["routing_path"],
                            row["ai_snapshot"],
                            row["indicator_hash"],
                            str(row["hit_count"]),
                            row["created_at"],
                            row["expires_at"],
                        ]
                    ],
                    "fields": [
                        {"name": "id", "dataTypeID": 20},
                        {"name": "verdict", "dataTypeID": 1043},
                        {"name": "risk_level", "dataTypeID": 1043},
                        {"name": "confidence", "dataTypeID": 1700},
                        {"name": "routing_path", "dataTypeID": 1043},
                        {"name": "ai_snapshot", "dataTypeID": 3802},
                        {"name": "indicator_hash", "dataTypeID": 1043},
                        {"name": "hit_count", "dataTypeID": 23},
                        {"name": "created_at", "dataTypeID": 1184},
                        {"name": "expires_at", "dataTypeID": 1184},
                    ],
                },
            )
        if sql.lstrip().upper().startswith("UPDATE AI_ANALYSIS_CACHE"):
            stored_rows[-1]["hit_count"] += 1
            return httpx.Response(200, json={"rows": [], "fields": []})
        raise AssertionError(f"Unexpected SQL: {sql}")

    _install_mock_client(monkeypatch, _cache_handler)

    cache = Tier2CacheManager(database_url=NEON_TEST_URL)
    content = "Tài khoản VCB bị khóa, truy cập https://vcb-fake.xyz ngay!"
    raw_result = {
        "routing_path": "TIER_2_FORENSIC_COUNCIL",
        "final_label": "SCAM-RISK",
        "is_scam": True,
        "final_confidence": 0.96,
        "risk_level": "HIGH",
        "scam_type": "Giả mạo ngân hàng",
        "explanation": "Domain giả mạo.",
        "scan_id": "SC-NEON-001",
    }

    assert cache.store("MESSAGE", content, raw_result) is True
    assert len(stored_rows) == 1
    assert isinstance(stored_rows[0]["ai_snapshot"], str)

    # Clear L1 memory to force L2 Neon HTTP lookup
    cache._memory_cache.clear()
    hit = cache.lookup_postgres("MESSAGE", content)
    assert hit is not None
    assert hit["is_scam"] is True
    assert hit["decided_by"] == "CACHE"
    assert hit["hit_count"] == 1
    assert hit["source_scan_id"] == "SC-NEON-001"
    assert stored_rows[0]["hit_count"] == 1

    # Confirm L1 backfill stored timezone-aware expires_at
    key = cache.build_key("MESSAGE", content)
    assert cache._memory_cache[key]["expires_at"] > datetime.now(timezone.utc) - timedelta(seconds=1)


def test_close_all_pools_closes_neon_http_clients():
    client = neon_http.get_http_client(NEON_TEST_ENDPOINT)
    assert not client.is_closed
    db_pool.close_all_pools()
    assert client.is_closed


def test_db_auto_migrate_false_skips_startup_and_rag_migrations(monkeypatch: pytest.MonkeyPatch):
    import api.app as api_module

    called = {"core": 0, "rag": 0}
    monkeypatch.setenv("DB_AUTO_MIGRATE", "false")
    monkeypatch.setenv("RAG_ENABLED", "true")
    monkeypatch.setenv("AI_SERVICE_TOKEN", "test-token")
    monkeypatch.setenv("PHISHTANK_AUTO_DOWNLOAD", "false")
    monkeypatch.delenv("RAG_EMBEDDER_URL", raising=False)
    monkeypatch.delenv("RAG_ONNX_MODEL_DIR", raising=False)

    monkeypatch.setattr(api_module, "router_instance", None)
    monkeypatch.setattr(api_module.app.state, "rag_embedder", None, raising=False)
    monkeypatch.setattr(api_module.app.state, "rag_ingestor", None, raising=False)
    monkeypatch.setattr(api_module, "ensure_core_schema", lambda: called.__setitem__("core", called["core"] + 1))
    monkeypatch.setattr(api_module, "apply_rag_migration", lambda: called.__setitem__("rag", called["rag"] + 1))
    monkeypatch.setattr(api_module, "BgeM3Embedder", lambda: SimpleNamespace(model_name=MODEL_NAME, revision=MODEL_REVISION))
    monkeypatch.setattr(api_module, "RagIngestor", lambda embedder: SimpleNamespace(start_daily_refresh=lambda: None))
    monkeypatch.setattr(
        api_module,
        "TwoTierRouter",
        lambda **kwargs: SimpleNamespace(
            council=None,
            url_signals=SimpleNamespace(safe_browsing=SimpleNamespace(api_key="")),
        ),
    )

    api_module.startup_event()
    assert called == {"core": 0, "rag": 0}
    assert api_module.router_instance is not None
