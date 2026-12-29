"""
Unit tests for Tier-2 Forensic Analysis Cache Manager (Phase 5 / GĐ5)
"""

import sys
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pytest
from pipeline.tier2_cache import (
    Tier2CacheManager,
    compute_exact_hash,
    compute_indicator_hash,
    extract_indicators,
)


def test_indicator_extraction():
    text = "Tai khoan VCB 0123456789 bi khoa. Truy cap https://vcb-fake.xyz hoac lien he 0912345678."
    indicators = extract_indicators(text)
    assert "https://vcb-fake.xyz" in indicators
    assert "0912345678" in indicators
    assert "0123456789" in indicators


def test_indicator_hash_difference_prevents_cache_poisoning():
    """If scammer reuses exact same wording but changes malicious URL, indicator hash MUST differ."""
    text1 = "Nhan thuong 500k tai https://gift-a.xyz"
    text2 = "Nhan thuong 500k tai https://gift-b.xyz"

    h1 = compute_indicator_hash(text1)
    h2 = compute_indicator_hash(text2)
    assert h1 != h2, "Indicator hash must differ when URLs differ!"


def test_tier2_cache_store_and_lookup():
    cache = Tier2CacheManager()

    content = "Viettel: Quy khach duoc tang 50k vao tai khoan."
    council_result = {
        "routing_path": "TIER_2_FORENSIC_COUNCIL",
        "is_scam": False,
        "final_confidence": 0.92,
        "risk_level": "LOW",
        "scam_type": "Chương trình khuyến mãi chính danh",
        "explanation": "Hội đồng 3 chuyên gia xác nhận không có yếu tố chiếm đoạt.",
        "scan_id": "SC-TEST-001",
        "tier1_telemetry": {"label": "HAM", "confidence": 0.82},
        "tier2_telemetry": {"status": "EXECUTED", "consensus_score": 0.08},
    }

    # Store
    stored = cache.store("MESSAGE", content, council_result)
    assert stored is True

    # Lookup hit
    hit = cache.lookup("MESSAGE", content)
    assert hit is not None
    assert hit["is_scam"] is False
    assert hit["decided_by"] == "CACHE"
    assert hit["hit_count"] == 1

    # Second lookup increments hit_count
    hit2 = cache.lookup("MESSAGE", content)
    assert hit2 is not None
    assert hit2["hit_count"] == 2


def test_tier2_cache_rejects_tier1_fastpath():
    """Cache must ONLY store Tier-2 analyses, never Tier-1 fastpath or failures."""
    cache = Tier2CacheManager()

    content = "Thong bao giao dich."
    fastpath_result = {
        "routing_path": "TIER_1_DIRECT_FASTPATH",
        "is_scam": False,
        "final_confidence": 0.99,
    }

    stored = cache.store("MESSAGE", content, fastpath_result)
    assert stored is False, "Tier 1 fastpath must NOT be cached!"

    hit = cache.lookup("MESSAGE", content)
    assert hit is None


def test_tier2_cache_rejects_degradation_failure():
    """Cache must NEVER store graceful degradation or offline errors."""
    cache = Tier2CacheManager()

    content = "Nghi van lua dao."
    failure_result = {
        "routing_path": "TIER_1_GRACEFUL_DEGRADATION",
        "is_scam": False,
        "final_confidence": 0.85,
    }

    stored = cache.store("MESSAGE", content, failure_result)
    assert stored is False, "Degradation failures must NOT be cached!"


def test_url_cache_normalizes_scheme_port_and_trailing_slash():
    cache = Tier2CacheManager()
    council_result = {
        "routing_path": "TIER_2_FORENSIC_COUNCIL",
        "is_scam": True,
        "final_confidence": 0.94,
        "risk_level": "HIGH",
        "scam_type": "Phishing URL",
        "explanation": "Domain giả mạo ngân hàng.",
        "scan_id": "SC-URL-001",
    }

    assert cache.store("URL", "https://CPS.ONL:443/ymajtwftyg/", council_result) is True

    hit_no_scheme = cache.lookup("URL", "cps.onl/ymajtwftyg")
    assert hit_no_scheme is not None
    assert hit_no_scheme["decided_by"] == "CACHE"
    assert hit_no_scheme["is_scam"] is True

    hit_http = cache.lookup("URL", "http://cps.onl:80/ymajtwftyg#frag")
    assert hit_http is not None
    assert hit_http["hit_count"] == 2


def test_tier2_cache_preserves_unknown_verdict_with_24h_ttl():
    """Successful Tier-2 Council UNKNOWN verdict must be cached as UNKNOWN (not LOW_RISK) with 24h TTL."""
    cache = Tier2CacheManager(default_unknown_ttl_hours=24)
    content = 'Chao Nam Moi 2026 ! Tang Lop Hoc 2 Ngay, Hoc Qua Zoom "DONG TIEN HANH PHUC" Vao nhom Zalo https://zalo.me/g/wsqcpu908'
    council_unknown = {
        "routing_path": "TIER_2_FORENSIC_COUNCIL",
        "final_label": "UNKNOWN",
        "is_scam": False,
        "is_unknown": True,
        "final_confidence": 0.55,
        "risk_level": "UNKNOWN",
        "scam_type": "Chưa đủ cơ sở kết luận",
        "explanation": "Hội đồng chuyên gia nhận thấy chưa đủ bằng chứng kết luận lừa đảo.",
        "model_name": "ForensicCouncil-v1.1 (FullPanel)",
        "scan_id": "SC-UNK-001",
        "council_deliberation": {"summary": "Mixed signals"},
        "tier1_telemetry": {"label": "HAM", "confidence": 0.62},
        "tier2_telemetry": {
            "status": "EXECUTED",
            "consensus_score": 0.55,
            "specialist_votes": {
                "linguistic": {"display_name": "Linguistic", "vote": "UNKNOWN", "scam_prob": 0.55, "analysis": "Ambiguous"}
            },
        },
    }

    assert cache.store("MESSAGE", content, council_unknown) is True
    hit = cache.lookup("MESSAGE", content)
    assert hit is not None
    assert hit["final_label"] == "UNKNOWN"
    assert hit["is_scam"] is False
    assert hit["is_unknown"] is True
    assert hit["escalated"] is True
    assert hit["decided_by"] == "CACHE"
    assert hit["routing_path"] == "CACHE_HIT_TIER_2"
    assert hit["total_cost_usd"] == 0.0
    assert hit["model_name"] == "ForensicCouncil-v1.1 (FullPanel)"
    assert hit["council_deliberation"] == {"summary": "Mixed signals"}

    # Verify 24h TTL on memory entry
    key = cache.build_key("MESSAGE", content)
    entry = cache._memory_cache[key]
    ttl_hours = (entry["expires_at"] - entry["created_at"]).total_seconds() / 3600.0
    assert 23.9 <= ttl_hours <= 24.1


def test_single_flight_deduplicates_concurrent_identical_requests():
    import threading
    import time

    cache = Tier2CacheManager()
    content = "Tang khoa hoc Zoom mien phi https://zalo.me/g/test123"
    key1, is_leader1, ev1 = cache.acquire_inflight("MESSAGE", content)
    key2, is_leader2, ev2 = cache.acquire_inflight("MESSAGE", content)

    assert key1 == key2
    assert is_leader1 is True
    assert is_leader2 is False
    assert ev1 is ev2

    released = []

    def follower():
        ev2.wait(timeout=2.0)
        released.append(cache.lookup("MESSAGE", content))

    t = threading.Thread(target=follower)
    t.start()
    time.sleep(0.05)
    cache.store(
        "MESSAGE",
        content,
        {
            "routing_path": "TIER_2_FORENSIC_COUNCIL",
            "final_label": "UNKNOWN",
            "is_scam": False,
            "is_unknown": True,
            "final_confidence": 0.5,
            "risk_level": "UNKNOWN",
            "explanation": "Cached after leader finished.",
        },
    )
    cache.release_inflight(key1)
    t.join(timeout=2.0)

    assert len(released) == 1
    assert released[0] is not None
    assert released[0]["final_label"] == "UNKNOWN"
    assert released[0]["routing_path"] == "CACHE_HIT_TIER_2"


def test_memory_cache_enforces_lru_bound():
    cache = Tier2CacheManager(max_memory_entries=2)
    base_res = {
        "routing_path": "TIER_2_FORENSIC_COUNCIL",
        "final_label": "LOW-RISK",
        "is_scam": False,
        "final_confidence": 0.91,
        "risk_level": "LOW",
        "explanation": "Safe",
    }

    cache.store("MESSAGE", "msg-1", base_res)
    cache.store("MESSAGE", "msg-2", base_res)
    # Touch msg-1 so msg-2 becomes LRU
    assert cache.lookup_memory("MESSAGE", "msg-1") is not None
    cache.store("MESSAGE", "msg-3", base_res)

    assert len(cache._memory_cache) == 2
    assert cache.lookup_memory("MESSAGE", "msg-1") is not None
    assert cache.lookup_memory("MESSAGE", "msg-3") is not None
    assert cache.lookup_memory("MESSAGE", "msg-2") is None


def test_postgres_hit_backfills_l1_memory(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from unittest.mock import MagicMock

    cache = Tier2CacheManager()
    content = "Tin nhan kiem tra backfill L1"
    ind_h = compute_indicator_hash(content, input_type="MESSAGE")
    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=30)

    cur = MagicMock()
    cur.fetchone.return_value = (
        42, "SCAM_RISK", "HIGH", 0.95, "TIER_2_FORENSIC_COUNCIL",
        {"scam_type": "Phishing", "explanation": "Backfilled"},
        ind_h, 3, now, expires,
    )
    conn = MagicMock()
    conn.__enter__.return_value.cursor.return_value.__enter__.return_value = cur
    connect_mock = MagicMock(return_value=conn)
    monkeypatch.setattr("pipeline.tier2_cache.get_connection", connect_mock)

    hit1 = cache.lookup("MESSAGE", content)
    assert hit1 is not None
    assert hit1["hit_count"] == 4
    assert connect_mock.call_count == 1

    # Second lookup must be served from L1 memory without touching Postgres again
    hit2 = cache.lookup("MESSAGE", content)
    assert hit2 is not None
    assert hit2["hit_count"] == 5
    assert connect_mock.call_count == 1


def test_db_pool_reuses_single_pool_per_url_and_closes_cleanly(monkeypatch):
    from unittest.mock import MagicMock
    from pipeline import db_pool

    db_pool.close_all_pools()
    created = []

    class FakePool:
        check_connection = staticmethod(lambda conn: None)

        def __init__(self, conninfo, **kwargs):
            self.conninfo = conninfo
            self.kwargs = kwargs
            self.closed = False
            created.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(db_pool, "ConnectionPool", FakePool)
    p1 = db_pool.get_pool("postgresql://u:p@localhost:5432/db1")
    p2 = db_pool.get_pool("postgresql://u:p@localhost:5432/db1")
    assert p1 is p2
    assert len(created) == 1
    assert p1.kwargs["min_size"] == 0
    assert p1.kwargs["max_size"] >= 2

    db_pool.close_all_pools()
    assert p1.closed is True
    assert db_pool._POOLS == {}


def test_router_skips_cache_on_tier1_fastpath_and_caches_tier2_with_dynamic_versions():
    from unittest.mock import MagicMock, patch
    from pipeline.two_tier_router import TwoTierRouter, COUNCIL_PROMPT_VERSION

    cache = MagicMock(spec=Tier2CacheManager)
    cache.lookup.return_value = None
    cache.lookup_memory.return_value = None
    cache.acquire_inflight.return_value = ("k1", True, MagicMock())

    with patch("pipeline.two_tier_router.LocalPhoBERTClassifier") as mock_t1, \
         patch("pipeline.two_tier_router.ModelRegistry") as mock_reg:
        router = TwoTierRouter(use_council=True, cache_manager=cache)
        # Lazy init: ModelRegistry must not be instantiated at startup when council is active
        assert mock_reg.call_count == 0
        assert router._tier2_registry is None

    # 1. Tier-1 fast-path must NOT touch Tier-2 cache or single-flight at all
    mock_t1.return_value.predict.return_value = {
        "label": "HAM", "class_id": 0, "confidence": 0.98,
        "calibrated_scam_prob": 0.02, "latency_ms": 10.0, "matched_cues": [],
    }
    fast_res = router.classify("Ma OTP giao dich cua ban la 123456.")
    assert fast_res["routing_path"] == "TIER_1_DIRECT_FASTPATH"
    cache.lookup.assert_not_called()
    cache.acquire_inflight.assert_not_called()

    # 2. Tier-2 escalation calls lookup once (no double Postgres lookup), passes sanitize_pii=False,
    #    and stores with dynamic council_version + prompt_version + policy_version
    mock_t1.return_value.predict.return_value = {
        "label": "REVIEW", "class_id": 0, "confidence": 0.55,
        "calibrated_scam_prob": 0.45, "latency_ms": 12.0, "matched_cues": [],
    }
    council_reply = {
        "final_label": "SCAM-RISK",
        "consensus_scam_prob": 0.88,
        "risk_level": "HIGH",
        "scam_type": "Mạo danh ngân hàng",
        "unified_rationale": "Phát hiện giả mạo.",
        "early_exit_triggered": False,
        "defender_intervened": False,
        "total_latency_ms": 300.0,
        "estimated_council_cost_usd": 0.0004,
        "specialist_votes": {},
        "cited_chunk_ids": [],
        "council_deliberation": {},
    }
    with patch.object(router.council, "evaluate_sync", return_value=council_reply) as mock_eval:
        t2_res = router.classify("Tai khoan bi khoa, cap nhat sinh trac hoc.", scan_id="SC-1")

    assert t2_res["routing_path"] == "TIER_2_FORENSIC_COUNCIL"
    assert mock_eval.call_args.kwargs["sanitize_pii"] is False
    assert cache.lookup.call_count == 1
    assert cache.lookup_memory.call_count == 1
    assert cache.store.call_count == 1
    store_kwargs = cache.store.call_args.kwargs
    assert store_kwargs["model_version"] == router.council.council_version
    assert store_kwargs["prompt_version"] == COUNCIL_PROMPT_VERSION
    assert "tau=0.90" in store_kwargs["policy_version"]
    assert cache.release_inflight.call_count == 1
    assert cache.release_inflight.call_args.args == ("k1",)


def test_async_single_flight_and_background_l2_store(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock
    from fastapi import BackgroundTasks
    from pipeline.two_tier_router import TwoTierRouter

    cache = Tier2CacheManager()
    l2_writes = []
    monkeypatch.setattr(cache, "store_postgres_record", lambda rec: l2_writes.append(rec))
    # Prevent real Postgres lookup on cold miss
    monkeypatch.setattr(cache, "lookup", lambda *args, **kwargs: cache.lookup_memory(*args, **kwargs))

    router = TwoTierRouter.__new__(TwoTierRouter)
    router.tau = 0.90
    router.use_council = True
    router.cache_manager = cache
    router.rag_retriever = None
    router.council = MagicMock(
        council_version="ForensicCouncil-v2.0",
        consensus_rules={"scam_risk_threshold": 0.60, "low_risk_threshold": 0.40},
    )
    router.tier1_classifier = MagicMock()
    router.tier1_classifier.predict.return_value = {
        "label": "REVIEW", "class_id": 0, "confidence": 0.55,
        "calibrated_scam_prob": 0.45, "latency_ms": 4.0, "matched_cues": [],
    }
    router.url_signals = MagicMock()
    router.url_signals.analyze.return_value = {"known_threat_match": False, "signals": []}

    async def slow_tier2(**kwargs):
        await asyncio.sleep(0.08)
        return {
            "message": kwargs["message"],
            "final_label": "SCAM-RISK",
            "final_confidence": 0.91,
            "is_scam": True,
            "is_unknown": False,
            "scam_type": "Phishing",
            "risk_level": "HIGH",
            "explanation": "Lừa đảo chiếm đoạt tài khoản.",
            "routing_path": "TIER_2_FORENSIC_COUNCIL",
            "model_name": "ForensicCouncil-v2.0",
            "escalated": True,
            "tier1_telemetry": kwargs["tier1_summary"],
            "tier2_telemetry": {"status": "EXECUTED"},
        }

    router._execute_tier2_async = AsyncMock(side_effect=slow_tier2)
    bg1 = BackgroundTasks()
    bg2 = BackgroundTasks()
    msg = "Canh bao tai khoan cua ban bi khoa, truy cap https://vcb-check.xyz"

    async def run_concurrent():
        return await asyncio.gather(
            router.classify_async(msg, scan_id="SC-1", background_tasks=bg1),
            router.classify_async(msg, scan_id="SC-2", background_tasks=bg2),
        )

    res1, res2 = asyncio.run(run_concurrent())
    assert router._execute_tier2_async.await_count == 1
    assert {res1["routing_path"], res2["routing_path"]} == {"TIER_2_FORENSIC_COUNCIL", "CACHE_HIT_TIER_2"}
    # L1 RAM was populated synchronously, while L2 Postgres write is deferred to BackgroundTasks
    assert len(cache._memory_cache) == 1
    assert len(l2_writes) == 0
    assert len(bg1.tasks) + len(bg2.tasks) == 1

    asyncio.run(bg1())
    asyncio.run(bg2())
    assert len(l2_writes) == 1


def test_async_single_flight_prevents_thundering_herd_on_unknown_and_errors(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock
    from pipeline.two_tier_router import TwoTierRouter

    cache = Tier2CacheManager()
    monkeypatch.setattr(cache, "lookup_postgres", lambda *args, **kwargs: None)

    router = TwoTierRouter.__new__(TwoTierRouter)
    router.tau = 0.90
    router.use_council = True
    router.cache_manager = cache
    router.rag_retriever = None
    router.council = MagicMock(
        council_version="ForensicCouncil-v2.0",
        consensus_rules={"scam_risk_threshold": 0.60, "low_risk_threshold": 0.40},
    )
    router.tier1_classifier = MagicMock()
    router.tier1_classifier.predict.return_value = {
        "label": "REVIEW", "class_id": 0, "confidence": 0.50,
        "calibrated_scam_prob": 0.50, "latency_ms": 4.0, "matched_cues": [],
    }
    router.url_signals = MagicMock()
    router.url_signals.analyze.return_value = {"known_threat_match": False, "signals": []}

    # 1. UNKNOWN result (non-cacheable) must still be shared with all followers without re-running Tier 2
    async def unknown_tier2(**kwargs):
        await asyncio.sleep(0.05)
        return {
            "message": kwargs["message"],
            "final_label": "UNKNOWN",
            "final_confidence": 0.50,
            "is_scam": False,
            "is_unknown": True,
            "scam_type": "Chưa đủ bằng chứng",
            "risk_level": "MEDIUM",
            "explanation": "Cần xác minh thêm.",
            "routing_path": "TIER_2_FORENSIC_COUNCIL",
            "escalated": True,
            "tier1_telemetry": kwargs["tier1_summary"],
            "tier2_telemetry": {"status": "EXECUTED"},
        }

    router._execute_tier2_async = AsyncMock(side_effect=unknown_tier2)
    msg = "Tin nhan mo ho khong cache duoc"

    async def run_three():
        return await asyncio.gather(
            router.classify_async(msg),
            router.classify_async(msg),
            router.classify_async(msg),
        )

    results = asyncio.run(run_three())
    assert router._execute_tier2_async.await_count == 1
    assert all(r["final_label"] == "UNKNOWN" for r in results)
    assert len(cache._memory_cache) == 0

    # 2. Leader exception must propagate to followers without stampeding Tier 2 and must clear inflight slot
    async def failing_tier2(**kwargs):
        await asyncio.sleep(0.05)
        raise RuntimeError("Upstream 503")

    router._execute_tier2_async = AsyncMock(side_effect=failing_tier2)

    async def run_failing():
        return await asyncio.gather(
            router.classify_async(msg),
            router.classify_async(msg),
            return_exceptions=True,
        )

    errs = asyncio.run(run_failing())
    assert router._execute_tier2_async.await_count == 1
    assert all(isinstance(e, RuntimeError) for e in errs)
    assert cache._async_inflight == {}


def test_url_threat_match_bypasses_stale_low_risk_cache_and_uses_url_ttl(monkeypatch):
    from unittest.mock import MagicMock
    from pipeline.two_tier_router import TwoTierRouter

    cache = Tier2CacheManager(default_sms_ttl_days=30, default_url_ttl_days=3)
    monkeypatch.setattr(cache, "store_postgres_record", lambda rec: None)
    monkeypatch.setattr(cache, "lookup_postgres", lambda *args, **kwargs: None)

    router = TwoTierRouter.__new__(TwoTierRouter)
    router.tau = 0.90
    router.use_council = True
    router.cache_manager = cache
    router.rag_retriever = None
    router.council = MagicMock(
        council_version="ForensicCouncil-v2.0",
        consensus_rules={"scam_risk_threshold": 0.60, "low_risk_threshold": 0.40},
    )
    router.tier1_classifier = MagicMock()
    router.tier1_classifier.predict.return_value = {
        "label": "HAM", "class_id": 0, "confidence": 0.60,
        "calibrated_scam_prob": 0.40, "latency_ms": 4.0, "matched_cues": [],
    }
    router.url_signals = MagicMock()

    msg = "Xem hoa don tai https://short-link.example/abc"
    model_ver, prompt_ver, policy_ver = router._cache_versions()
    cache.store(
        "MESSAGE",
        msg,
        {
            "routing_path": "TIER_2_FORENSIC_COUNCIL",
            "final_label": "LOW-RISK",
            "is_scam": False,
            "final_confidence": 0.90,
            "risk_level": "LOW",
            "explanation": "Stale safe result",
        },
        model_version=model_ver,
        prompt_version=prompt_ver,
        policy_version=policy_ver,
    )
    # SMS containing URL must use 3-day URL TTL, not 30-day SMS TTL
    key = cache.build_key("MESSAGE", msg, model_ver, prompt_ver, policy_ver)
    entry = cache._memory_cache[key]
    ttl_days = (entry["expires_at"] - entry["created_at"]).total_seconds() / 86400.0
    assert 2.9 <= ttl_days <= 3.1

    # Fresh PhishTank/Safe Browsing match must bypass stale LOW-RISK cache and run live Tier 2
    router.url_signals.analyze.return_value = {"known_threat_match": True, "signals": [{"source": "phishtank", "status": "MATCH"}]}
    router._execute_tier2 = MagicMock(return_value={
        "message": msg,
        "final_label": "SCAM-RISK",
        "final_confidence": 0.96,
        "is_scam": True,
        "is_unknown": False,
        "scam_type": "Phishing URL",
        "risk_level": "CRITICAL",
        "explanation": "Fresh URL threat match.",
        "routing_path": "TIER_2_FORENSIC_COUNCIL",
        "escalated": True,
        "tier1_telemetry": {},
        "tier2_telemetry": {"status": "EXECUTED"},
    })

    res = router.classify(msg)
    assert res["final_label"] == "SCAM-RISK"
    assert res["routing_path"] == "TIER_2_FORENSIC_COUNCIL"
    assert router._execute_tier2.call_count == 1
