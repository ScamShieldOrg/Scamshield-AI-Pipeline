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
    monkeypatch.setattr("pipeline.rag.get_connection", lambda *args, **kwargs: conn)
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


def test_calibrated_threshold_caches_by_mtime_and_invalidates_on_change(monkeypatch, tmp_path):
    from pipeline.rag import _calibrated_threshold, _THRESHOLD_CACHE

    _THRESHOLD_CACHE.clear()
    calibration = tmp_path / "threshold.json"
    payload = {
        "embedding_model": MODEL_NAME,
        "embedding_version": MODEL_REVISION,
        "similarity_threshold": 0.81,
        "calibration_precision": 1.0,
        "holdout": {"precision": 1.0, "accepted": 2},
        "sample_count": 20,
    }
    calibration.write_text(json.dumps(payload), encoding="utf-8")

    read_calls = 0
    original_read_text = type(calibration).read_text

    def counting_read_text(self, *args, **kwargs):
        nonlocal read_calls
        if self == calibration:
            read_calls += 1
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(type(calibration), "read_text", counting_read_text)

    assert _calibrated_threshold(calibration, MODEL_NAME, MODEL_REVISION) == 0.81
    assert _calibrated_threshold(calibration, MODEL_NAME, MODEL_REVISION) == 0.81
    assert read_calls == 1

    # Rewrite with different size/mtime -> must re-read and reflect new value
    payload["similarity_threshold"] = 0.855
    calibration.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    assert _calibrated_threshold(calibration, MODEL_NAME, MODEL_REVISION) == 0.855
    assert read_calls == 2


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
    monkeypatch.setattr("pipeline.rag.get_connection", lambda *args, **kwargs: conn)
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
    from types import SimpleNamespace
    import api.app as api_module

    fake_embedder = object()
    fake_router = SimpleNamespace(
        council=None,
        url_signals=SimpleNamespace(safe_browsing=SimpleNamespace(api_key="")),
    )
    monkeypatch.setattr(api_module, "router_instance", None)
    monkeypatch.setattr(api_module.app.state, "rag_embedder", None, raising=False)
    monkeypatch.setattr(api_module.app.state, "rag_ingestor", None, raising=False)
    monkeypatch.delenv("RAG_EMBEDDER_URL", raising=False)
    monkeypatch.delenv("RAG_ONNX_MODEL_DIR", raising=False)
    monkeypatch.setenv("RAG_ENABLED", "true")
    monkeypatch.setenv("PHISHTANK_AUTO_DOWNLOAD", "false")
    monkeypatch.setattr(api_module, "ensure_core_schema", lambda: True)
    monkeypatch.setattr(api_module, "apply_rag_migration", lambda: None)
    model_constructor = MagicMock(return_value=fake_embedder)
    monkeypatch.setattr(api_module, "BgeM3Embedder", model_constructor)
    monkeypatch.setattr(api_module, "TwoTierRouter", MagicMock(return_value=fake_router))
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
    captured = []

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"vectors": [[0.5] + [0.0] * 1023]}

    def fake_post(self, url, json, headers, timeout):
        captured.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return FakeResponse()

    monkeypatch.setattr("httpx.Client.post", fake_post)
    embedder = RemoteBgeM3Embedder("https://demo.ngrok-free.app/embed", token="secret-tok")
    try:
        vectors = embedder.encode(["tin nhắn mẫu"])
        assert len(vectors) == 1
        assert len(vectors[0]) == 1024
        assert captured[0]["url"] == "https://demo.ngrok-free.app/embed"
        assert captured[0]["json"] == {"texts": ["tin nhắn mẫu"]}
        assert captured[0]["headers"]["Authorization"] == "Bearer secret-tok"
        assert captured[0]["timeout"] == 3.0

        embedder.encode(["chunk ingestion"], priority="ingestion")
        assert captured[1]["timeout"] == 20.0
    finally:
        embedder.close()


def test_inference_priority_gate_preempts_queued_ingestion():
    import threading
    import time
    from pipeline.rag import _InferencePriorityGate

    gate = _InferencePriorityGate()
    order = []
    started = threading.Event()
    release_first = threading.Event()

    def first_ingestion():
        with gate.acquire(priority="ingestion"):
            order.append("ingest-1")
            started.set()
            release_first.wait(timeout=2.0)

    def second_ingestion():
        started.wait(timeout=2.0)
        with gate.acquire(priority="ingestion"):
            order.append("ingest-2")

    def realtime_inference():
        started.wait(timeout=2.0)
        time.sleep(0.03)
        with gate.acquire(priority="inference"):
            order.append("inference")

    t1 = threading.Thread(target=first_ingestion)
    t2 = threading.Thread(target=second_ingestion)
    t3 = threading.Thread(target=realtime_inference)
    t1.start()
    t2.start()
    t3.start()
    time.sleep(0.08)
    release_first.set()
    for t in (t1, t2, t3):
        t.join(timeout=2.0)

    assert order == ["ingest-1", "inference", "ingest-2"]


def test_hybrid_retrieval_boosts_borderline_dense_and_falls_back_without_pg_trgm(monkeypatch, tmp_path):
    calibration = tmp_path / "threshold.json"
    calibration.write_text(json.dumps({"embedding_model": MODEL_NAME, "embedding_version": MODEL_REVISION,
                                       "similarity_threshold": 0.80, "calibration_precision": 1.0,
                                       "holdout": {"precision": 1.0, "accepted": 2},
                                       "sample_count": 20}), encoding="utf-8")
    cur = MagicMock()
    # Chunk 10: dense 0.76 (>= 0.75 floor) + lexical 1.0 (>= 0.60) -> hybrid 0.82 >= 0.80 -> ACCEPTED
    # Chunk 11: dense 0.70 (< 0.75 floor) + lexical 1.0 -> REJECTED (strict precision guard)
    cur.fetchall.return_value = [
        (10, "Nguồn Hybrid", "https://example.org/h", "Cảnh báo sinh trắc học QĐ 2345", 0.76, "hash-h", 1.0),
        (11, "Nguồn Nhiễu", "https://example.org/n", "Từ khóa trùng nhưng sai ngữ nghĩa", 0.70, "hash-n", 1.0),
    ]
    conn = MagicMock()
    conn.__enter__.return_value.cursor.return_value.__enter__.return_value = cur
    monkeypatch.setattr("pipeline.rag.get_connection", lambda *args, **kwargs: conn)

    chunks, meta = RagRetriever(FakeEmbedder(), threshold_path=calibration).retrieve("cập nhật sinh trắc học 2345")
    assert [c["chunk_id"] for c in chunks] == [10]
    assert meta["status"] == "USED"
    assert meta["retrieval_method"] == "BGE_M3_HYBRID_TRGM"
    assert meta["similarity_kind"] == "hybrid_cosine_trgm_not_scam_probability"
    assert chunks[0]["similarity"] == 0.82
    executed_sql = cur.execute.call_args.args[0]
    executed_params = cur.execute.call_args.args[1]
    assert "WITH dense_top AS" in executed_sql
    assert "lexical_top AS" in executed_sql
    assert "<%%" in executed_sql
    assert "ORDER BY word_similarity(%s, c.chunk_text) DESC, c.id" in executed_sql
    assert len(executed_params) == 11

    # Fallback when pg_trgm extension is missing
    class UndefinedFunction(Exception):
        pass

    fallback_cur = MagicMock()
    fallback_cur.execute.side_effect = [UndefinedFunction("function word_similarity does not exist"), None]
    fallback_cur.fetchall.return_value = [
        (12, "Nguồn Dense", "https://example.org/d", "Chứng cứ dense", 0.88, "hash-d"),
    ]
    fallback_conn = MagicMock()
    fallback_conn.__enter__.return_value.cursor.return_value.__enter__.return_value = fallback_cur
    monkeypatch.setattr("pipeline.rag.get_connection", lambda *args, **kwargs: fallback_conn)

    fb_chunks, fb_meta = RagRetriever(FakeEmbedder(), threshold_path=calibration).retrieve("cập nhật sinh trắc học")
    assert [c["chunk_id"] for c in fb_chunks] == [12]
    assert fb_meta["retrieval_method"] == "BGE_M3_DENSE_COSINE"
    assert fb_meta["similarity_kind"] == "cosine_not_scam_probability"


def test_remote_embedder_timeout_fails_fast_to_unavailable(monkeypatch, tmp_path):
    import httpx

    calibration = tmp_path / "threshold.json"
    calibration.write_text(json.dumps({"embedding_model": MODEL_NAME, "embedding_version": MODEL_REVISION,
                                       "similarity_threshold": 0.80, "calibration_precision": 1.0,
                                       "holdout": {"precision": 1.0, "accepted": 2},
                                       "sample_count": 20}), encoding="utf-8")
    monkeypatch.setattr("httpx.Client.post", MagicMock(side_effect=httpx.ReadTimeout("timed out")))
    embedder = RemoteBgeM3Embedder("https://demo.ngrok-free.app/embed", timeout=2.5)
    try:
        chunks, meta = RagRetriever(embedder, threshold_path=calibration).retrieve("tin nhắn test timeout")
        assert chunks == []
        assert meta["status"] == "UNAVAILABLE"
        assert meta["reason"] == "ReadTimeout"
    finally:
        embedder.close()


def test_onnx_embedder_cls_pooling_and_l2_normalization(monkeypatch, tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from pipeline.rag import OnnxBgeM3Embedder

    (tmp_path / "bge_m3_int8.onnx").write_bytes(b"fake-onnx")

    class FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

        def run(self, _outputs, ort_inputs):
            batch = ort_inputs["input_ids"].shape[0]
            arr = np.zeros((batch, 4, 1024), dtype=np.float32)
            arr[:, 0, 0] = 3.0
            arr[:, 0, 1] = 4.0
            return [arr]

    fake_ort = SimpleNamespace(
        SessionOptions=lambda: SimpleNamespace(graph_optimization_level=None),
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99),
        InferenceSession=lambda *args, **kwargs: FakeSession(),
    )
    fake_tok = MagicMock(return_value={
        "input_ids": np.ones((1, 4), dtype=np.int64),
        "attention_mask": np.ones((1, 4), dtype=np.int64),
    })
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: fake_tok)
    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", fake_ort)

    embedder = OnnxBgeM3Embedder(tmp_path)
    vecs = embedder.encode(["Tin nhắn kiểm thử ONNX"])
    assert len(vecs) == 1
    assert len(vecs[0]) == 1024
    assert abs(vecs[0][0] - 0.6) < 1e-5
    assert abs(vecs[0][1] - 0.8) < 1e-5


def test_approved_cases_corpus_matches_ingestor_schema():
    from pipeline.rag_ingestion import CASES_DIR

    files = sorted(CASES_DIR.glob("*.json"))
    assert len(files) >= 8
    labels = set()
    for path in files:
        case = json.loads(path.read_text(encoding="utf-8"))
        assert case["review_status"] == "VERIFIED"
        assert case["case_label"] in {"SCAM", "HAM"}
        assert len(case["title"].strip()) >= 10
        assert len(case["text"].strip()) >= 100
        assert case["source_url"].startswith("https://")
        labels.add(case["case_label"])
    assert labels == {"SCAM", "HAM"}


def test_council_strong_consensus_without_rag_citation_sets_advisory_and_allows_cache():
    from pipeline.tier2_cache import Tier2CacheManager

    cache = MagicMock(spec=Tier2CacheManager)
    cache.lookup.return_value = None
    cache.lookup_memory.return_value = None
    cache.acquire_inflight.return_value = ("k-adv", True, MagicMock())

    router = TwoTierRouter.__new__(TwoTierRouter)
    router.tau = 0.90
    router.use_council = True
    router.cache_manager = cache
    router.tier1_classifier = MagicMock()
    router.tier1_classifier.predict.return_value = {
        "label": "SCAM", "class_id": 1, "confidence": 0.62, "calibrated_scam_prob": 0.62, "latency_ms": 1,
    }
    router.url_signals = MagicMock()
    router.url_signals.analyze.return_value = {"known_threat_match": False, "signals": []}
    router.rag_retriever = MagicMock()
    router.rag_retriever.retrieve.return_value = (
        [{"chunk_id": 7, "title": "Nguồn", "source_url": "https://example.org", "text": "Bằng chứng tham khảo"}],
        {"status": "USED", "sources": [{"chunk_id": 7}]},
    )
    router.council = MagicMock(
        council_version="ForensicCouncil-v2.0",
        consensus_rules={"scam_risk_threshold": 0.60, "low_risk_threshold": 0.40},
    )
    router.council.evaluate_sync.return_value = {
        "final_label": "SCAM-RISK",
        "consensus_scam_prob": 0.91,
        "risk_level": "CRITICAL",
        "unified_rationale": "Cả 3 chuyên gia đồng thuận lừa đảo rõ ràng.",
        "early_exit_triggered": False,
        "defender_intervened": False,
        "degraded_fallback": False,
        "total_latency_ms": 12.0,
        "estimated_council_cost_usd": 0.001,
        "cited_chunk_ids": [],
        "specialist_votes": {
            "cyber_financial_analyst": {"role_id": "ROLE_CYBER_BANK", "status": "SUCCESS", "vote": "SCAM-RISK", "scam_prob": 0.95, "analysis": "Tên miền giả", "cited_chunk_ids": []},
            "psycholinguistic_slang_profiler": {"role_id": "ROLE_PSYCHO_TEENCODE", "status": "SUCCESS", "vote": "SCAM-RISK", "scam_prob": 0.90, "analysis": "Ép thời gian 24h", "cited_chunk_ids": []},
            "public_defender_advocate": {"role_id": "ROLE_DEFENDER", "status": "SUCCESS", "vote": "SCAM-RISK", "scam_prob": 0.88, "analysis": "Không có bằng chứng hợp lệ", "cited_chunk_ids": []},
        },
    }

    res = router.classify("Vietcombank: tai khoan bi khoa, truy cap https://vcb-fake.xyz")
    assert res["final_label"] == "SCAM-RISK"
    assert res["tier2_telemetry"]["grounding_status"] == "UNGROUNDED_ADVISORY"
    assert res["tier2_telemetry"]["specialist_votes"]["cyber_financial_analyst"]["grounding_status"] == "UNGROUNDED_ADVISORY"
    assert "Tên miền giả" in res["tier2_telemetry"]["specialist_votes"]["cyber_financial_analyst"]["analysis"]
    assert cache.store.call_count == 1

    # Weak / split council without RAG citations must still downgrade to UNKNOWN and NOT cache
    cache.store.reset_mock()
    router.council.evaluate_sync.return_value = {
        "final_label": "SCAM-RISK",
        "consensus_scam_prob": 0.61,
        "risk_level": "HIGH",
        "unified_rationale": "Phiếu phân vân 1-1.",
        "early_exit_triggered": False,
        "defender_intervened": False,
        "degraded_fallback": False,
        "total_latency_ms": 12.0,
        "estimated_council_cost_usd": 0.001,
        "cited_chunk_ids": [],
        "specialist_votes": {
            "cyber_financial_analyst": {"role_id": "ROLE_CYBER_BANK", "status": "SUCCESS", "vote": "SCAM-RISK", "scam_prob": 0.65, "analysis": "Hơi lạ", "cited_chunk_ids": []},
            "psycholinguistic_slang_profiler": {"role_id": "ROLE_PSYCHO_TEENCODE", "status": "SUCCESS", "vote": "LOW-RISK", "scam_prob": 0.35, "analysis": "Bình thường", "cited_chunk_ids": []},
            "public_defender_advocate": {"role_id": "ROLE_DEFENDER", "status": "SUCCESS", "vote": "UNKNOWN", "scam_prob": 0.50, "analysis": "Chưa rõ", "cited_chunk_ids": []},
        },
    }
    weak_res = router.classify("Tin nhan mo ho khong ro rang")
    assert weak_res["final_label"] == "UNKNOWN"
    assert weak_res["tier2_telemetry"]["grounding_status"] == "UNGROUNDED_DOWNGRADED"
    assert cache.store.call_count == 0

    # Regression #1 & #2: ungrounded LOW-RISK (even with url_threat_match=True or 3-0 votes)
    # and 2 weak SCAM-RISK live votes (< 0.75) MUST fail closed to UNKNOWN and never cache.
    from pipeline.rag_grounding import has_strong_non_rag_consensus

    assert has_strong_non_rag_consensus({"specialist_votes": {}}, "LOW-RISK", url_threat_match=True) is False
    assert has_strong_non_rag_consensus({"specialist_votes": {}}, "SCAM-RISK", url_threat_match=True) is True
    assert has_strong_non_rag_consensus(
        {
            "specialist_votes": {
                "cyber_financial_analyst": {"status": "SUCCESS", "vote": "LOW-RISK", "scam_prob": 0.05},
                "psycholinguistic_slang_profiler": {"status": "SUCCESS", "vote": "LOW-RISK", "scam_prob": 0.05},
                "public_defender_advocate": {"status": "SUCCESS", "vote": "LOW-RISK", "scam_prob": 0.05},
            }
        },
        "LOW-RISK",
    ) is False
    assert has_strong_non_rag_consensus(
        {
            "specialist_votes": {
                "cyber_financial_analyst": {"status": "SUCCESS", "vote": "SCAM-RISK", "scam_prob": 0.65},
                "psycholinguistic_slang_profiler": {"status": "SUCCESS", "vote": "SCAM-RISK", "scam_prob": 0.65},
                "public_defender_advocate": {"status": "DEGRADED_FALLBACK", "vote": "LOW-RISK", "scam_prob": 0.50},
            }
        },
        "SCAM-RISK",
    ) is False


def test_startup_uses_remote_embedder_when_url_configured(monkeypatch):
    from types import SimpleNamespace
    import api.app as api_module

    fake_router = SimpleNamespace(
        council=None,
        url_signals=SimpleNamespace(safe_browsing=SimpleNamespace(api_key="")),
    )
    monkeypatch.setattr(api_module, "router_instance", None)
    monkeypatch.setattr(api_module.app.state, "rag_embedder", None, raising=False)
    monkeypatch.setattr(api_module.app.state, "rag_ingestor", None, raising=False)
    monkeypatch.setenv("RAG_ENABLED", "true")
    monkeypatch.setenv("RAG_EMBEDDER_URL", "https://demo.ngrok-free.app/embed")
    monkeypatch.setenv("RAG_EMBEDDER_TOKEN", "embed-secret")
    monkeypatch.setenv("PHISHTANK_AUTO_DOWNLOAD", "false")
    monkeypatch.setattr(api_module, "ensure_core_schema", lambda: True)
    monkeypatch.setattr(api_module, "apply_rag_migration", lambda: None)
    local_constructor = MagicMock()
    monkeypatch.setattr(api_module, "BgeM3Embedder", local_constructor)
    monkeypatch.setattr(api_module, "TwoTierRouter", MagicMock(return_value=fake_router))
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
