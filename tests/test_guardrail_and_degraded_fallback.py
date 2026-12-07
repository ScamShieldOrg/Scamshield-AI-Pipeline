from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from api.app import app
from pipeline.deterministic_features import should_escalate_tier1_guardrail
from pipeline.forensic_council import ForensicCouncil


def test_guardrail_public_advisory_and_spoof_rejection():
    clean_adv = (
        "[CẢNH BÁO] Cục An ninh mạng cảnh báo thủ đoạn giả mạo VNeID. "
        "Người dân cần cảnh giác, không làm theo các yêu cầu qua điện thoại."
    )
    assert should_escalate_tier1_guardrail(clean_adv) == "GUARDRAIL_PUBLIC_ADVISORY"

    spoof_url = "[CẢNH BÁO] Cục An ninh mạng yêu cầu xác minh tại https://vneid-fake.xyz/login"
    assert should_escalate_tier1_guardrail(spoof_url) is None

    spoof_extort = "[CẢNH BÁO] Công an thông báo bạn sẽ bị khởi tố, gọi ngay 0912345678 để chuyển tiền."
    assert should_escalate_tier1_guardrail(spoof_extort) is None


def test_guardrail_android_otp_and_spoof_rejection():
    clean_otp = "<#> Ma OTP BE GROUP cua ban la 6598 Oye0OKTj+Xw"
    assert should_escalate_tier1_guardrail(clean_otp) == "GUARDRAIL_ANDROID_SMS_RETRIEVER_OTP"

    spoof_otp = "<#> Ma OTP cua ban la 6598. Huy tai https://evil.top/otp Oye0OKTj+Xw"
    assert should_escalate_tier1_guardrail(spoof_otp) is None


def test_degraded_fallback_blocks_early_exit_and_forces_unknown():
    council = ForensicCouncil()

    async def fake_execute(role_key, spec, message, **kwargs):
        return {
            "role_key": role_key,
            "role_id": spec.get("role_id"),
            "display_name": spec.get("display_name"),
            "model_used": "local-rule-fallback",
            "weight": spec.get("weight", 0.33),
            "vote": "LOW-RISK",
            "scam_prob": 0.10,
            "confidence": 0.70,
            "risk_level": "LOW",
            "key_cues": [],
            "analysis": "Fallback nội bộ",
            "latency_ms": 1.0,
            "api_calls_count": 0,
            "status": "DEGRADED_FALLBACK",
            "cited_chunk_ids": [],
        }

    with patch.object(council, "_execute_agent", side_effect=fake_execute):
        res = council.evaluate_sync("Bất động sản giá gốc chiết khấu 15%, liên hệ 0912345678.")

    assert res["early_exit_triggered"] is False
    assert res["degraded_fallback"] is True
    assert res["final_label"] == "UNKNOWN"


def test_api_does_not_cache_unknown_or_degraded_fallback():
    fake_router = MagicMock()
    fake_router.classify.return_value = {
        "final_label": "UNKNOWN",
        "final_confidence": 0.39,
        "scam_type": "Nội dung chưa đủ căn cứ đánh giá an toàn",
        "risk_level": "MEDIUM",
        "explanation": "Degraded fallback forced UNKNOWN",
        "routing_path": "TIER_2_FORENSIC_COUNCIL",
        "escalated": True,
        "tier1_telemetry": {"scam_prob": 0.50},
        "tier2_telemetry": {"degraded_fallback": True, "specialist_votes": {}},
    }

    with (
        patch("api.app.router_instance", fake_router),
        patch("api.app.save_scan"),
        patch("api.app.cache_manager.lookup", return_value=None),
        patch("api.app.cache_manager.acquire_inflight", return_value=("k", True, None)),
        patch("api.app.cache_manager.release_inflight"),
        patch("api.app.cache_manager.store") as mock_store,
    ):
        client = TestClient(app, headers={"Authorization": "Bearer test-service-token"})
        resp = client.post("/api/v1/scan", json={"content": "test degraded cache skip", "check_type": "SMS"})

    assert resp.status_code == 200
    verdict = resp.json()["data"]["verdict"]
    assert verdict["risk_level"] == "UNKNOWN"
    assert verdict["analysis_status"] == "TIER2_FAILED"
    assert verdict["warning_level"] == "UNVERIFIED"
    mock_store.assert_not_called()
