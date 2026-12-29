import asyncio
from unittest.mock import Mock

import pytest
from fastapi import BackgroundTasks
import api.app as api
from api.schemas import ScanRequest
from pipeline.verdict_contract import normalize_verdict


@pytest.mark.parametrize("label,expected", [
    ("SCAM", "SCAM_RISK"), ("SCAM-RISK", "SCAM_RISK"),
    ("SCAM_RISK", "SCAM_RISK"), ("HAM", "LOW_RISK"),
    ("LOW-RISK", "LOW_RISK"), ("LOW_RISK", "LOW_RISK"),
    ("UNKNOWN", "UNKNOWN"), ("REVIEW", "UNKNOWN"),
    ("SUSPICIOUS_REVIEW", "UNKNOWN"), ("SUSPICIOUS", "UNKNOWN"),
    ("", "UNKNOWN"), ("invalid", "UNKNOWN"),
])
def test_public_verdict_and_persistence_agree(monkeypatch, label, expected):
    router = Mock()
    router.classify.return_value = {
        "final_label": label, "is_scam": True, "final_confidence": 0.7,
        "explanation": "Chưa đủ bằng chứng hoặc kết quả phân tích tiếng Việt.",
        "escalated": True,
        "tier2_telemetry": {"specialist_votes": {"reviewer": {"vote": label}}},
    }
    monkeypatch.setattr(api, "router_instance", router)
    saved = Mock()
    monkeypatch.setattr(api, "save_scan", saved)
    response = asyncio.run(
        api.scan_message(ScanRequest(content="Bạn xem giúp thông báo này nhé", check_type="SMS"), BackgroundTasks())
    )
    assert normalize_verdict(label) == expected
    assert response.data.verdict.risk_level == expected
    assert response.data.verdict.summary.strip()
    assert response.data.council_breakdown.agents[0].verdict == expected
    assert saved.call_args.kwargs["verdict"] == expected
    if expected == "UNKNOWN":
        assert response.data.verdict.risk_score is None


def test_blank_explanation_gets_a_reason(monkeypatch):
    router = Mock()
    router.classify.return_value = {"final_label": "REVIEW", "explanation": ""}
    monkeypatch.setattr(api, "router_instance", router)
    response = asyncio.run(
        api.scan_message(ScanRequest(content="Thông báo", check_type="SMS"), BackgroundTasks())
    )
    assert response.data.verdict.summary.strip()


def test_tier2_low_risk_does_not_invert_risk_score_and_confidence(monkeypatch):
    """Tier-2 LOW_RISK with consensus_scam_prob=0.11 must return risk_score=11.0 and confidence=0.89 (live & cache hit)."""
    from unittest.mock import AsyncMock, patch
    from pipeline.tier2_cache import Tier2CacheManager
    from pipeline.two_tier_router import TwoTierRouter

    fresh_cache = Tier2CacheManager()
    router = TwoTierRouter(use_council=True, cache_manager=fresh_cache)
    council_payload = {
        "message": "Vietcombank thong bao giao dich 150,000 VND tai Coopmart",
        "final_label": "LOW-RISK",
        "consensus_scam_prob": 0.11,
        "risk_level": "LOW",
        "scam_type": "Thông báo dịch vụ & Không phát hiện lừa đảo",
        "total_latency_ms": 420.0,
        "early_exit_triggered": False,
        "defender_intervened": False,
        "total_api_calls": 3,
        "specialist_votes": {
            "cyber": {"role_id": "ROLE_CYBER_BANK", "vote": "LOW-RISK", "scam_prob": 0.10, "analysis": "An toàn"},
            "psycho": {"role_id": "ROLE_PSYCHO_TEENCODE", "vote": "LOW-RISK", "scam_prob": 0.12, "analysis": "An toàn"},
            "defender": {"role_id": "ROLE_DEFENDER", "vote": "LOW-RISK", "scam_prob": 0.11, "analysis": "An toàn"},
        },
        "unified_rationale": "Giao dịch hợp lệ, không phát hiện dấu hiệu lừa đảo.",
        "active_council_size": 3,
        "estimated_council_cost_usd": 0.0004,
    }
    monkeypatch.setattr(api, "router_instance", router)
    monkeypatch.setattr(api, "save_scan", Mock())
    monkeypatch.setattr(fresh_cache, "lookup_postgres", Mock(return_value=None))
    monkeypatch.setattr(fresh_cache, "store_postgres_record", Mock())

    req = ScanRequest(content="Vietcombank thong bao giao dich 150,000 VND tai Coopmart", check_type="SMS")
    with patch.object(router.tier1_classifier, "predict", return_value={
        "label": "REVIEW",
        "class_id": 0,
        "confidence": 0.55,
        "calibrated_scam_prob": 0.45,
        "latency_ms": 15.0,
        "matched_cues": [],
        "tau_low": 0.35,
        "tau_high": 0.85,
    }), patch.object(router.council, "evaluate_council", new=AsyncMock(return_value=council_payload)):
        live_res = asyncio.run(api.scan_message(req, BackgroundTasks()))
        assert live_res.data.verdict.risk_level == "LOW_RISK"
        assert live_res.data.verdict.risk_score == 11.0
        assert live_res.data.verdict.confidence == 0.89

        cached_res = asyncio.run(api.scan_message(req, BackgroundTasks()))
        assert cached_res.data.verdict.decided_by == "CACHE"
        assert cached_res.data.verdict.risk_level == "LOW_RISK"
        assert cached_res.data.verdict.risk_score == 11.0
        assert cached_res.data.verdict.confidence == 0.89
