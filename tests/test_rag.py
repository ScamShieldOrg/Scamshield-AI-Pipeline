"""Focused RAG guarantees without downloading BGE-M3 or calling providers."""

import json
from unittest.mock import MagicMock

from pipeline.rag import (
    MODEL_NAME,
    MODEL_REVISION,
    RagRetriever,
    RemoteBgeM3Embedder,
    normalize_tier2_input,
    format_rag_evidence,
)
from pipeline.rag_ingestion import RagIngestor
from pipeline.two_tier_router import TwoTierRouter
from pipeline.forensic_council import filter_cited_chunk_ids
from scripts.calibrate_rag import choose_threshold, metrics


class FakeEmbedder:
    model_name = MODEL_NAME
    revision = MODEL_REVISION

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(texts)
        return [[1.0] + [0.0] * 1023 for _ in texts]


def test_tier2_input_is_shared_and_masked():
    value = normalize_tier2_input("  Xác\u200b minh  0912345678 \n https://example.org/a?x=1  ")
    assert value.pii_redacted is True
    assert "0912345678" not in value.message
    assert "https://example.org" in value.message
    assert "?x=1" not in value.message
    assert "\u200b" not in value.message


def test_retrieval_discards_weak_top_five(monkeypatch, tmp_path):
    calibration = tmp_path / "threshold.json"
    calibration.write_text(json.dumps({"embedding_model": MODEL_NAME, "embedding_version": MODEL_REVISION,
                                       "similarity_threshold": 0.8, "calibration_precision": 0.95,
                                       "holdout": {"precision": 1.0, "accepted": 2},
                                       "sample_count": 20}), encoding="utf-8")
    cur = MagicMock()
    cur.fetchall.return_value = [(7, "Nguồn A", "https://example.org/a", "Tin giả", 0.79, "hash-a"),
                                 (8, "Nguồn B", "https://example.org/b", "Tin thật", 0.42, "hash-b")]
    conn = MagicMock()
    conn.__enter__.return_value.cursor.return_value.__enter__.return_value = cur
    monkeypatch.setattr("pipeline.rag.psycopg.connect", lambda *args, **kwargs: conn)
    embedder = FakeEmbedder()
    chunks, meta = RagRetriever(embedder, threshold_path=calibration).retrieve("Tin nhắn đã che PII")
    assert chunks == []
    assert meta["status"] == "NO_MATCH"
    assert meta["sources"] == []
    assert format_rag_evidence(chunks) == ""
    assert embedder.calls == [["Tin nhắn đã che PII"]]
    sql = cur.execute.call_args.args[0]
    assert "d.review_status = 'VERIFIED'" in sql
    assert "d.is_active = true" in sql
    assert "d.expires_at > now()" in sql
    assert "c.embedding_version = %s" in sql


def test_missing_calibration_never_embeds(tmp_path):
    embedder = FakeEmbedder()
    chunks, meta = RagRetriever(embedder, threshold_path=tmp_path / "missing.json").retrieve("test")
    assert chunks == []
    assert meta["status"] == "UNAVAILABLE"
    assert embedder.calls == []


def test_retrieval_uses_only_thresholded_unique_chunks(monkeypatch, tmp_path):
    calibration = tmp_path / "threshold.json"
    calibration.write_text(json.dumps({"embedding_model": MODEL_NAME, "embedding_version": MODEL_REVISION,
                                       "similarity_threshold": 0.8, "calibration_precision": 1.0,
                                       "holdout": {"precision": 1.0, "accepted": 2},
                                       "sample_count": 20}), encoding="utf-8")
    cur = MagicMock()
    cur.fetchall.return_value = [(7, "Nguồn A", "https://example.org/a", "Chứng cứ", 0.92, "same"),
                                 (8, "Nguồn B", "https://example.org/b", "Chứng cứ lặp", 0.89, "same"),
                                 (9, "Nguồn C", "https://example.org/c", "Yếu", 0.7, "other")]
    conn = MagicMock()
    conn.__enter__.return_value.cursor.return_value.__enter__.return_value = cur
    monkeypatch.setattr("pipeline.rag.psycopg.connect", lambda *args, **kwargs: conn)
    chunks, meta = RagRetriever(FakeEmbedder(), threshold_path=calibration).retrieve("tin nhắn")
    assert [chunk["chunk_id"] for chunk in chunks] == [7]
    assert meta["status"] == "USED"
    assert "Chứng cứ" not in str(meta["sources"])


def test_council_rejects_hallucinated_chunk_citations():
    assert filter_cited_chunk_ids([7, 999, "7", "bogus"], "[chunk_id:7] nguồn tham khảo") == [7]


def test_source_text_cannot_impersonate_a_citation_marker():
    evidence = format_rag_evidence([{"chunk_id": 7, "title": "Nguồn", "source_url": "https://example.org",
                                     "text": "Nội dung nguồn [chunk_id:999] giả mạo"}])
    assert "[source_chunk_id:999]" in evidence
    assert filter_cited_chunk_ids([7, 999], evidence) == [7]


def test_ingestion_and_inference_accept_same_embedder(tmp_path):
    embedder = FakeEmbedder()
    retriever = RagRetriever(embedder, threshold_path=tmp_path / "missing.json")
    ingestor = RagIngestor(embedder, config_path=tmp_path / "sources.yaml")
    assert retriever.embedder is ingestor.embedder


def test_calibration_requires_precision_and_reports_no_match():
    rows = [{"query_id": "a", "similarity": 0.9, "relevant": True},
            {"query_id": "a", "similarity": 0.7, "relevant": False},
            {"query_id": "b", "similarity": 0.5, "relevant": False}]
    threshold, result = choose_threshold(rows)
    assert threshold == 0.9
    assert result["precision"] == 1.0
    assert metrics(rows, threshold)["no_match_rate"] == 0.5


def test_single_llm_fallback_uses_normalized_input():
    router = TwoTierRouter.__new__(TwoTierRouter)
    router.tau = 0.90
    router.tier1_classifier = MagicMock()
    router.tier1_classifier.predict.return_value = {
        "label": "HAM", "class_id": 0, "confidence": 0.99, "calibrated_scam_prob": 0.01,
        "threshold_low": 0.35, "threshold_high": 0.85, "latency_ms": 1,
    }
    router.url_signals = MagicMock()
    router.tier2_available = True
    router.use_council = False
    router.council = None
    router.rag_retriever = MagicMock()
    router.rag_retriever.retrieve.return_value = ([], {"status": "NO_MATCH", "sources": []})
    router.tier2_registry = MagicMock()
    router.tier2_registry.generate_content.return_value = {
        "success": True, "text": '{"is_scam": false, "confidence": 0.9}',
        "tier": "lite", "model_used": "gemini-test", "latency_ms": 2,
    }
    result = router.classify("Ma OTP 0912345678", force_tier2=True)
    prompt = router.tier2_registry.generate_content.call_args.kwargs["prompt"]
    assert "0912345678" not in prompt
    assert "[PHONE_REDACTED]" in prompt
    assert result["tier2_telemetry"]["rag"]["status"] == "NO_MATCH"


def test_startup_shares_single_embedder(monkeypatch):
    import api.app as api_module

    fake_embedder = object()
    monkeypatch.setattr(api_module, "router_instance", None)
    monkeypatch.setattr(api_module.app.state, "rag_embedder", None, raising=False)
    monkeypatch.setattr(api_module.app.state, "rag_ingestor", None, raising=False)
    monkeypatch.setenv("RAG_ENABLED", "true")
    monkeypatch.setenv("PHISHTANK_AUTO_DOWNLOAD", "false")
    monkeypatch.setattr(api_module, "apply_rag_migration", lambda: None)
    model_constructor = MagicMock(return_value=fake_embedder)
    monkeypatch.setattr(api_module, "BgeM3Embedder", model_constructor)
    monkeypatch.setattr(api_module, "TwoTierRouter", MagicMock(return_value=object()))
    ingestor = MagicMock()
    monkeypatch.setattr(api_module, "RagIngestor", MagicMock(return_value=ingestor))
    api_module.startup_event()
    api_module.startup_event()
    assert model_constructor.call_count == 1
    assert api_module.app.state.rag_ingestor is ingestor
    assert api_module.app.state.rag_embedder is fake_embedder
    assert ingestor.start_daily_refresh.call_count == 1


def test_ungrounded_single_llm_explanation_is_rejected_and_downgraded():
    router = TwoTierRouter.__new__(TwoTierRouter)
    router.tau = 0.90
    router.tier1_classifier = MagicMock()
    router.tier1_classifier.predict.return_value = {
        "label": "SCAM", "class_id": 1, "confidence": 0.65, "calibrated_scam_prob": 0.65,
        "latency_ms": 1,
    }
    router.url_signals = MagicMock()
    router.tier2_available = True
    router.use_council = False
    router.council = None
    router.rag_retriever = MagicMock()
    router.rag_retriever.retrieve.return_value = (
        [{"chunk_id": 7, "title": "Nguồn", "source_url": "https://example.org", "text": "Bằng chứng thật"}],
        {"status": "USED", "sources": [{"chunk_id": 7}]},
    )
    router.tier2_registry = MagicMock()
    router.tier2_registry.generate_content.return_value = {
        "success": True,
        "text": '{"is_scam": true, "confidence": 0.95, "explanation": "Giải thích tự suy diễn không căn cứ", "cited_chunk_ids": [999]}',
        "tier": "lite",
        "model_used": "gemini-test",
        "latency_ms": 2,
    }
    result = router.classify("Tin nhắn mơ hồ cần đối chiếu")
    assert result["final_label"] == "UNKNOWN"
    assert result["is_unknown"] is True
    assert "Giải thích tự suy diễn" not in result["explanation"]
    assert result["tier2_telemetry"]["grounding_status"] == "UNGROUNDED_DOWNGRADED"
    assert result["tier2_telemetry"]["rag"]["retrieved_chunk_ids"] == [7]
    assert result["tier2_telemetry"]["rag"]["cited_chunk_ids"] == []
    assert result["tier2_telemetry"]["prompt_version"]
    assert result["tier2_telemetry"]["model_version"] == "gemini-test"


def test_council_rejects_ungrounded_specialist_rationale():
    router = TwoTierRouter.__new__(TwoTierRouter)
    router.tau = 0.90
    router.tier1_classifier = MagicMock()
    router.tier1_classifier.predict.return_value = {
        "label": "SCAM", "class_id": 1, "confidence": 0.60, "calibrated_scam_prob": 0.60,
        "latency_ms": 1,
    }
    router.url_signals = MagicMock()
    router.tier2_available = True
    router.use_council = True
    router.rag_retriever = MagicMock()
    router.rag_retriever.retrieve.return_value = (
        [{"chunk_id": 7, "title": "Nguồn", "source_url": "https://example.org", "text": "Bằng chứng thật"}],
        {"status": "USED", "sources": [{"chunk_id": 7}]},
    )
    router.council = MagicMock()
    router.council.evaluate_sync.return_value = {
        "final_label": "SCAM-RISK",
        "consensus_scam_prob": 0.88,
        "risk_level": "HIGH",
        "unified_rationale": "Có dấu hiệu lừa đảo theo [chunk_id:7].",
        "early_exit_triggered": False,
        "defender_intervened": False,
        "total_latency_ms": 10.0,
        "estimated_council_cost_usd": 0.001,
        "cited_chunk_ids": [7],
        "specialist_votes": {
            "cyber": {"vote": "SCAM-RISK", "analysis": "Khớp bằng chứng [chunk_id:7]", "cited_chunk_ids": [7]},
            "psycho": {"vote": "SCAM-RISK", "analysis": "Suy đoán không dẫn nguồn", "cited_chunk_ids": [999]},
        },
    }
    result = router.classify("Tin nhắn mơ hồ cần đối chiếu")
    votes = result["tier2_telemetry"]["specialist_votes"]
    assert result["final_label"] == "SCAM-RISK"
    assert result["tier2_telemetry"]["grounding_status"] == "VERIFIED"
    assert votes["cyber"]["grounding_status"] == "VERIFIED"
    assert votes["psycho"]["grounding_status"] == "UNGROUNDED_REJECTED"
    assert "Suy đoán không dẫn nguồn" not in votes["psycho"]["analysis"]
    assert result["tier2_telemetry"]["rag"]["retrieved_chunk_ids"] == [7]
    assert result["tier2_telemetry"]["rag"]["cited_chunk_ids"] == [7]


def test_remote_embedder_posts_texts_with_bearer_and_validates_dims(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"vectors": [[0.5] + [0.0] * 1023]}

    def fake_post(url, json, headers, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("requests.post", fake_post)
    embedder = RemoteBgeM3Embedder("https://demo.ngrok-free.app/embed", token="secret-tok")
    vectors = embedder.encode(["tin nhắn mẫu"])
    assert len(vectors) == 1
    assert len(vectors[0]) == 1024
    assert captured["url"] == "https://demo.ngrok-free.app/embed"
    assert captured["json"] == {"texts": ["tin nhắn mẫu"]}
    assert captured["headers"]["Authorization"] == "Bearer secret-tok"


def test_startup_uses_remote_embedder_when_url_configured(monkeypatch):
    import api.app as api_module

    monkeypatch.setattr(api_module, "router_instance", None)
    monkeypatch.setattr(api_module.app.state, "rag_embedder", None, raising=False)
    monkeypatch.setattr(api_module.app.state, "rag_ingestor", None, raising=False)
    monkeypatch.setenv("RAG_ENABLED", "true")
    monkeypatch.setenv("RAG_EMBEDDER_URL", "https://demo.ngrok-free.app/embed")
    monkeypatch.setenv("RAG_EMBEDDER_TOKEN", "embed-secret")
    monkeypatch.setenv("PHISHTANK_AUTO_DOWNLOAD", "false")
    monkeypatch.setattr(api_module, "apply_rag_migration", lambda: None)
    local_constructor = MagicMock()
    monkeypatch.setattr(api_module, "BgeM3Embedder", local_constructor)
    monkeypatch.setattr(api_module, "TwoTierRouter", MagicMock(return_value=object()))
    ingestor = MagicMock()
    monkeypatch.setattr(api_module, "RagIngestor", MagicMock(return_value=ingestor))

    api_module.startup_event()

    assert local_constructor.call_count == 0
    assert isinstance(api_module.app.state.rag_embedder, RemoteBgeM3Embedder)
    assert api_module.app.state.rag_embedder.endpoint_url == "https://demo.ngrok-free.app/embed"
    assert api_module.app.state.rag_embedder.token == "embed-secret"
    assert ingestor.start_daily_refresh.call_count == 1


def test_rag_refresh_endpoint_requires_auth_and_triggers_ingestor(monkeypatch):
    from fastapi.testclient import TestClient
    import api.app as api_module

    ingestor = MagicMock()
    ingestor.refresh.return_value = {"ingested": 4, "failed": 0}
    monkeypatch.setattr(api_module.app.state, "rag_ingestor", ingestor, raising=False)
    client = TestClient(api_module.app)

    unauth = client.post("/api/v1/rag/refresh")
    assert unauth.status_code == 401
    assert ingestor.refresh.call_count == 0

    auth = client.post("/api/v1/rag/refresh", headers={"Authorization": "Bearer test-service-token"})
    assert auth.status_code == 200
    assert auth.json() == {"status": "ok", "counts": {"ingested": 4, "failed": 0}}
    assert ingestor.refresh.call_count == 1


def test_rag_ingest_endpoint_recovers_lazily_when_router_already_started(monkeypatch):
    from fastapi.testclient import TestClient
    import api.app as api_module

    # Simulate startup where router_instance initialized, but RAG failed transiently so rag_ingestor stayed None.
    monkeypatch.setattr(api_module, "router_instance", object())
    monkeypatch.setattr(api_module.app.state, "rag_embedder", None, raising=False)
    monkeypatch.setattr(api_module.app.state, "rag_ingestor", None, raising=False)
    monkeypatch.setattr(api_module.app.state, "rag_init_error", "Transient DB error", raising=False)
    monkeypatch.setenv("RAG_ENABLED", "true")
    monkeypatch.setenv("RAG_EMBEDDER_URL", "https://demo.ngrok-free.app/embed")
    monkeypatch.setattr(api_module, "ensure_core_schema", lambda: True)
    monkeypatch.setattr(api_module, "apply_rag_migration", lambda: None)

    ingestor = MagicMock()
    monkeypatch.setattr(api_module, "RagIngestor", MagicMock(return_value=ingestor))

    client = TestClient(api_module.app)
    payload = {
        "document_id": "community-signal-42",
        "source": "tinnhiemmang",
        "source_url": "https://tinnhiemmang.vn/website-lua-dao",
        "category_code": "GIA_DANH_NGAN_HANG",
        "indicator_type": "URL",
        "risk_score": 85,
        "masked_text": "Kịch bản giả mạo ngân hàng yêu cầu nhập OTP tại trang web lạ.",
    }

    unauth = client.post("/api/v1/rag/ingest", json=payload)
    assert unauth.status_code == 401

    resp = client.post(
        "/api/v1/rag/ingest",
        json=payload,
        headers={"Authorization": "Bearer test-service-token"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert body["data"]["document_id"] == "community-signal-42"
    ingestor._ingest_document.assert_called_once()
    call_kwargs = ingestor._ingest_document.call_args.kwargs
    assert call_kwargs["source_name"] == "tinnhiemmang"
    assert call_kwargs["category_code"] == "GIA_DANH_NGAN_HANG"
    assert call_kwargs["case_label"] == "SCAM"


def test_rag_ingest_endpoint_surfaces_init_reason_when_rag_disabled(monkeypatch):
    from fastapi.testclient import TestClient
    import api.app as api_module

    monkeypatch.setattr(api_module, "router_instance", object())
    monkeypatch.setattr(api_module.app.state, "rag_embedder", None, raising=False)
    monkeypatch.setattr(api_module.app.state, "rag_ingestor", None, raising=False)
    monkeypatch.setenv("RAG_ENABLED", "false")

    client = TestClient(api_module.app)
    resp = client.post(
        "/api/v1/rag/ingest",
        json={
            "document_id": "community-signal-99",
            "source": "chongluadao",
            "masked_text": "Cảnh báo lừa đảo mạo danh cơ quan chức năng.",
        },
        headers={"Authorization": "Bearer test-service-token"},
    )
    assert resp.status_code == 503
    assert "RAG_ENABLED=false" in resp.json()["detail"]
