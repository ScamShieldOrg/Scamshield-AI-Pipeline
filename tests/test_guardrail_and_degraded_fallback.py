from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from api.app import app
from pipeline.deterministic_features import (
    extract_deterministic_features,
    should_escalate_tier1_guardrail,
    should_escalate_tier1_ham_url_guardrail,
)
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


def test_guardrail_plain_otp_and_spoof_rejection():
    plain_otp = (
        "Mã xác minh\n\n"
        "Mã này sẽ hết hạn sau 10 phút và chỉ có thể được sử dụng một lần. "
        "Đừng bao giờ chia sẻ mã này với bất kỳ ai.\n\n"
        "128253"
    )
    assert should_escalate_tier1_guardrail(plain_otp) == "GUARDRAIL_PLAIN_OTP"
    assert extract_deterministic_features(plain_otp)["otp_structure"]["has_otp_pattern"] is True

    wrapped_otp = (
        "<#>Mã xác minh Mã này sẽ hết hạn sau 10 phút và chỉ có thể được sử dụng một lần. "
        "Đừng bao giờ chia sẻ mã này với bất kỳ ai. 128253<#>"
    )
    assert should_escalate_tier1_guardrail(wrapped_otp) == "GUARDRAIL_PLAIN_OTP"

    spoof_url = (
        "Mã xác minh 128253. Mã này sẽ hết hạn sau 10 phút. "
        "Đừng chia sẻ mã này, xác nhận tại https://evil.top/verify"
    )
    assert should_escalate_tier1_guardrail(spoof_url) is None

    spoof_phone = (
        "Mã xác minh 128253 sẽ hết hạn sau 10 phút. "
        "Đừng chia sẻ mã này, gọi 0912345678 để hỗ trợ."
    )
    assert should_escalate_tier1_guardrail(spoof_phone) is None

    spoof_harvest = (
        "Mã xác minh 128253 sẽ hết hạn sau 10 phút. "
        "Đọc mã này cho nhân viên CSKH để hoàn tất nâng cấp bảo mật."
    )
    assert should_escalate_tier1_guardrail(spoof_harvest) is None

    spoof_transfer = (
        "Mã xác minh 128253. Đừng chia sẻ mã này với bất kỳ ai, "
        "vui lòng chuyển tiền vào tài khoản chỉ định."
    )
    assert should_escalate_tier1_guardrail(spoof_transfer) is None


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


def test_tier1_ham_url_guardrail_escalates_non_whitelisted_urls():
    assert should_escalate_tier1_ham_url_guardrail("Tối nay đi ăn lẩu nha mày") is None
    assert should_escalate_tier1_ham_url_guardrail("Xem chi tiet tai https://vietcombank.com.vn/info") is None
    assert (
        should_escalate_tier1_ham_url_guardrail(
            "Vietcom thong bao diem thuong sap het han, chi tiet: vietcomi.com"
        )
        == "GUARDRAIL_NON_WHITELISTED_URL"
    )
    assert (
        should_escalate_tier1_ham_url_guardrail(
            "Tai game bai nhan 88k tai bitly.com.vn"
        )
        == "GUARDRAIL_NON_WHITELISTED_URL"
    )

