"""
Unit & Algorithmic Tests for Tier-2 3-Agent Forensic Council (Maker-Checker Consensus)
"""

import sys
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch, MagicMock

ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pytest
from pipeline.forensic_council import ForensicCouncil, CircuitBreaker


def test_council_3agent_configuration_loading():
    """Verify that the 3-Agent consolidated roles are loaded with proper weights and personas."""
    council = ForensicCouncil()
    specialists = council.specialists

    # Must contain the 3 consolidated roles
    expected_roles = {
        "cyber_financial_analyst",
        "psycholinguistic_slang_profiler",
        "public_defender_advocate",
    }
    assert expected_roles.issubset(set(specialists.keys())), f"Missing roles in {specialists.keys()}"

    # Verify weights
    assert specialists["cyber_financial_analyst"]["weight"] == 0.35
    assert specialists["psycholinguistic_slang_profiler"]["weight"] == 0.35
    assert specialists["public_defender_advocate"]["weight"] == 0.30

    # Verify Primary + Fallback seat assignments
    assert specialists["cyber_financial_analyst"]["primary_model"] == "gpt-6.1-sol"
    assert "gemini-3.5-flash" in specialists["cyber_financial_analyst"]["fallback_models"]
    assert council.hedge_enabled is False
    assert council.provider_priority == ["openrouter", "gemini"]
    assert council.council_version == "ForensicCouncil-v2.0"


def test_strict_gemini_model_floor_enforcement():
    """Verify Rule 5: Reject any Gemini model lower than 3.5 and promote automatically."""
    council = ForensicCouncil()
    council.gemini_api_key = "dummy_key"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"vote": "LOW-RISK", "scam_prob": 0.1, "confidence": 0.9, "risk_level": "LOW", "key_cues": [], "analysis": "Safe"}'}]}}]
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp) as mock_post:
        # Call with forbidden gemini-1.5-flash -> Must be promoted to >= gemini-3.5-flash-lite
        res = asyncio.run(
            council._call_gemini_api(
                prompt="Test",
                system_prompt="Test",
                model="gemini-1.5-flash",
            )
        )
        assert res.get("vote") == "LOW-RISK"
        call_url = mock_post.call_args[0][0]
        assert "gemini-1.5" not in call_url
        assert "gemini-3.5" in call_url or "gemini-3.8" in call_url


def test_circuit_breaker_resilience():
    """Verify CircuitBreaker opens after consecutive failures and enters cooldown."""
    cb = CircuitBreaker(failure_threshold=3, cooldown_seconds=60)
    assert cb.is_available("gpt-6.1-sol") is True

    cb.record_failure("gpt-6.1-sol")
    cb.record_failure("gpt-6.1-sol")
    assert cb.is_available("gpt-6.1-sol") is True

    cb.record_failure("gpt-6.1-sol")
    assert cb.is_available("gpt-6.1-sol") is False

    cb.record_success("gpt-6.1-sol")
    assert cb.is_available("gpt-6.1-sol") is True


def test_borda_weighted_consensus_calculation():
    """Verify the weighted Borda consensus formula across 3 agents."""
    council = ForensicCouncil()

    mock_results = [
        {"role_key": "cyber_financial_analyst", "weight": 0.35, "scam_prob": 0.90, "vote": "SCAM-RISK", "confidence": 0.90, "display_name": "Cyber", "model_used": "gpt-6.1-sol", "analysis": "Phishing URL"},
        {"role_key": "psycholinguistic_slang_profiler", "weight": 0.35, "scam_prob": 0.80, "vote": "SCAM-RISK", "confidence": 0.85, "display_name": "Psycho", "model_used": "gpt-6.1-sol", "analysis": "Urgency cues"},
        {"role_key": "public_defender_advocate", "weight": 0.30, "scam_prob": 0.70, "vote": "SCAM-RISK", "confidence": 0.70, "display_name": "Defender", "model_used": "gpt-6.1-sol", "analysis": "Suspicious"},
    ]

    expected_prob = (0.35 * 0.90 + 0.35 * 0.80 + 0.30 * 0.70) / (0.35 + 0.35 + 0.30)
    assert abs(expected_prob - 0.805) < 1e-4

    decision = council._compute_consensus(mock_results, start_overall=0.0, early_exit_triggered=False)
    assert decision["final_label"] == "SCAM-RISK"
    assert decision["risk_level"] in ["HIGH", "CRITICAL"]
    assert abs(decision["consensus_scam_prob"] - 0.805) < 0.01
    assert decision["defender_intervened"] is False


def test_public_defender_veto_boost_prevents_false_positive():
    """Verify that Public Defender asserting LOW-RISK applies -0.25 penalty and triggers epistemic caution/veto."""
    council = ForensicCouncil()

    mock_results = [
        {"role_key": "cyber_financial_analyst", "weight": 0.35, "scam_prob": 0.65, "vote": "SCAM-RISK", "confidence": 0.65, "display_name": "Cyber", "model_used": "gpt-6.1-sol", "analysis": "Link looks slightly off"},
        {"role_key": "psycholinguistic_slang_profiler", "weight": 0.35, "scam_prob": 0.60, "vote": "SCAM-RISK", "confidence": 0.60, "display_name": "Psycho", "model_used": "gpt-6.1-sol", "analysis": "Mild urgency"},
        {"role_key": "public_defender_advocate", "weight": 0.30, "scam_prob": 0.10, "vote": "LOW-RISK", "confidence": 0.85, "display_name": "Defender", "model_used": "gpt-6.1-sol", "analysis": "Standard bank OTP notification"},
    ]

    decision = council._compute_consensus(mock_results, start_overall=0.0, early_exit_triggered=False)
    assert decision["defender_intervened"] is True
    assert decision["final_label"] in ["LOW-RISK", "UNKNOWN"]
    assert decision["consensus_scam_prob"] < 0.40


def test_vote_contradiction_triggers_unknown_label():
    """Verify that severe vote contradiction in boundary zone triggers UNKNOWN (Decree 13/2023 compliance)."""
    council = ForensicCouncil()

    mock_results = [
        {"role_key": "cyber_financial_analyst", "weight": 0.35, "scam_prob": 0.65, "vote": "SCAM-RISK", "confidence": 0.65, "display_name": "Cyber", "model_used": "gpt-6.1-sol", "analysis": "Odd domain"},
        {"role_key": "psycholinguistic_slang_profiler", "weight": 0.35, "scam_prob": 0.45, "vote": "LOW-RISK", "confidence": 0.65, "display_name": "Psycho", "model_used": "gpt-6.1-sol", "analysis": "Neutral language"},
        {"role_key": "public_defender_advocate", "weight": 0.30, "scam_prob": 0.50, "vote": "LOW-RISK", "confidence": 0.50, "display_name": "Defender", "model_used": "gpt-6.1-sol", "analysis": "Ambiguous message"},
    ]

    decision = council._compute_consensus(mock_results, start_overall=0.0, early_exit_triggered=False)
    assert decision["final_label"] == "UNKNOWN"
    assert decision["risk_level"] == "MEDIUM"


def test_defender_veto_cannot_flip_strong_scam():
    council = ForensicCouncil()
    
    # Simulate completed results: 2 investigators strongly confident in SCAM (0.80, 0.85),
    # 1 Defender voting LOW-RISK.
    completed_results = [
        {
            "role_key": "cyber_financial_analyst",
            "role_id": "ROLE_CYBER_BANK",
            "display_name": "Cyber-Financial Analyst",
            "model_used": "gpt-6.1-sol",
            "weight": 0.35,
            "vote": "SCAM-RISK",
            "scam_prob": 0.85,
            "confidence": 0.90,
            "risk_level": "CRITICAL",
            "key_cues": ["bank_impersonation", "fake_url"],
            "analysis": "Phát hiện tên miền giả mạo Vietcombank và đòi cập nhật sinh trắc học.",
            "latency_ms": 12.0,
            "api_calls_count": 1,
            "cost_usd": 0.0001,
        },
        {
            "role_key": "psycholinguistic_slang_profiler",
            "role_id": "ROLE_PSYCHO_TEENCODE",
            "display_name": "Psycholinguistic Profiler",
            "model_used": "gemini-3.8-flash",
            "weight": 0.35,
            "vote": "SCAM-RISK",
            "scam_prob": 0.80,
            "confidence": 0.85,
            "risk_level": "HIGH",
            "key_cues": ["urgency_pressure"],
            "analysis": "Tạo áp lực khóa tài khoản trong 24h.",
            "latency_ms": 11.0,
            "api_calls_count": 1,
            "cost_usd": 0.0001,
        },
        {
            "role_key": "public_defender_advocate",
            "role_id": "ROLE_DEFENDER",
            "display_name": "Public Defender",
            "model_used": "gpt-6.1-sol",
            "weight": 0.30,
            "vote": "LOW-RISK",
            "scam_prob": 0.20,
            "confidence": 0.85,
            "risk_level": "LOW",
            "key_cues": [],
            "analysis": "Không thấy yêu cầu OTP trực tiếp.",
            "latency_ms": 10.0,
            "api_calls_count": 1,
            "cost_usd": 0.0001,
        },
    ]

    msg = "Vietcombank: Tai khoan cua ban bi khoa, vui long vao https://vietcombank.vn-fake.top de xac thuc trong 24h."
    consensus = council._compute_consensus(completed_results, start_overall=0.0, message=msg)

    # In the old code: 0.25 flat deduction reduced weighted score to ~0.55 (UNKNOWN).
    # In the fixed code: overwhelming investigator consensus prevents defender veto from flipping to UNKNOWN.
    assert consensus["final_label"] == "SCAM-RISK", f"Expected SCAM-RISK, got {consensus['final_label']}"
    assert consensus["consensus_scam_prob"] >= 0.60, f"Score should remain >= 0.60, got {consensus['consensus_scam_prob']}"
    assert "council_deliberation" in consensus, "council_deliberation should be present in consensus"
    delib = consensus["council_deliberation"]
    assert "cyber_banking_specialist" in delib
    assert "psycho_teencode_specialist" in delib
    assert "public_defender" in delib
    assert consensus["scam_type"] != "", "scam_type should not be empty"


def test_defender_veto_applies_when_ambiguous():
    council = ForensicCouncil()
    
    # When evidence is genuinely ambiguous (investigators are not both confident > 0.75):
    completed_results = [
        {
            "role_key": "cyber_financial_analyst",
            "role_id": "ROLE_CYBER_BANK",
            "weight": 0.35,
            "vote": "SCAM-RISK",
            "scam_prob": 0.62,
            "confidence": 0.65,
            "risk_level": "HIGH",
            "analysis": "Có yếu tố đáng ngờ nhưng chưa rõ.",
        },
        {
            "role_key": "psycholinguistic_slang_profiler",
            "role_id": "ROLE_PSYCHO_TEENCODE",
            "weight": 0.35,
            "vote": "UNKNOWN",
            "scam_prob": 0.50,
            "confidence": 0.55,
            "risk_level": "MEDIUM",
            "analysis": "Ngữ cảnh thông thường.",
        },
        {
            "role_key": "public_defender_advocate",
            "role_id": "ROLE_DEFENDER",
            "weight": 0.30,
            "vote": "LOW-RISK",
            "scam_prob": 0.20,
            "confidence": 0.85,
            "risk_level": "LOW",
            "analysis": "Tin nhắn thông báo dịch vụ chuẩn.",
        },
    ]

    msg = "TB: Quy khach da dang ky goi cuoc 4G thanh cong."
    consensus = council._compute_consensus(completed_results, start_overall=0.0, message=msg)

    # Defender should intervene and reduce false positive alarm
    assert consensus["defender_intervened"] is True
    assert consensus["final_label"] in ["LOW-RISK", "UNKNOWN"]


def test_openrouter_model_mapping_and_gemini_floor():
    from pipeline.forensic_council import resolve_openrouter_model

    assert resolve_openrouter_model("gpt-6.1-sol") == ("openai/gpt-6.1-sol", None)
    assert resolve_openrouter_model("gemini-3.5-flash") == ("google/gemini-3.5-flash", {"effort": "low"})
    assert resolve_openrouter_model("gpt-5.6-sol-low") == ("openai/gpt-5.6-sol", {"effort": "low"})
    assert resolve_openrouter_model("gpt-5.4-mini") == ("openai/gpt-5.4-mini", None)
    assert resolve_openrouter_model("deepseek-v4.1-flash") == ("deepseek/deepseek-v4.1-flash", None)
    assert resolve_openrouter_model("gemini-3.5-flash-lite") == ("google/gemini-3.5-flash-lite", None)
    assert resolve_openrouter_model("gpt-6.2-sol") == ("openai/gpt-6.2-sol", None)
    assert resolve_openrouter_model("gemini-2.5-flash") == ("google/gemini-3.5-flash-lite", None)


def test_provider_priority_openrouter_then_gemini():
    import requests

    council = ForensicCouncil()
    council.openrouter_api_key = "or-test-key"
    council.gemini_api_key = "gem-test-key"

    assert council.provider_priority == ["openrouter", "gemini"]

    spec = council.specialists["cyber_financial_analyst"]
    chain = [spec["primary_model"], *spec["fallback_models"]]
    plan = council._build_dispatch_plan(chain)

    # OpenRouter gets the full model chain in exact order first
    assert plan[:len(chain)] == [("openrouter", m) for m in chain]
    # Gemini gets the Gemini models next in exact chain order
    gemini_start = len(chain)
    assert plan[gemini_start:] == [
        ("gemini", "gemini-3.5-flash"),
        ("gemini", "gemini-3.5-flash-lite"),
    ]

    # Verify runtime failover: OpenRouter 402 trips provider immediately -> Gemini succeeds
    calls = []

    async def fail_openrouter(model, prompt, system_prompt):
        calls.append(("openrouter", model))
        err_resp = MagicMock()
        err_resp.status_code = 402
        raise requests.HTTPError("402 Payment Required", response=err_resp)

    async def ok_gemini(model, prompt, system_prompt):
        calls.append(("gemini", model))
        return {
            "vote": "LOW-RISK",
            "scam_prob": 0.1,
            "confidence": 0.9,
            "risk_level": "LOW",
            "key_cues": [],
            "analysis": "Safe",
        }

    with (
        patch.object(council, "_call_openrouter_api", side_effect=fail_openrouter),
        patch.object(council, "_call_gemini_api", side_effect=ok_gemini),
    ):
        res = asyncio.run(council._execute_agent("cyber_financial_analyst", spec, "OTP cua ban la 123456"))

    assert res["status"] == "SUCCESS"
    assert res["provider_used"] == "gemini"
    assert res["model_used"] == "gemini-3.5-flash"
    # OpenRouter only called once before 402 tripped provider circuit breaker
    assert calls == [
        ("openrouter", "gpt-6.1-sol"),
        ("gemini", "gemini-3.5-flash"),
    ]


def test_background_health_probe_0_token_and_skips_down_provider():
    council = ForensicCouncil()
    council.openrouter_api_key = "or-test-key"
    council.gemini_api_key = "gem-test-key"

    assert council.timeout_per_agent_seconds == 15.0
    assert council.overall_timeout_seconds == 22.0
    assert council.overall_timeout_seconds <= 30.0
    assert council.hedge_enabled is False
    assert council.hedge_delay_seconds == 4.0

    def fake_get(url, **kwargs):
        resp = MagicMock()
        if "/auth/key" in url:
            resp.status_code = 200
            resp.json.return_value = {"data": {"limit_remaining": 0}}
        elif "generativelanguage.googleapis.com" in url:
            resp.status_code = 200
            resp.json.return_value = {"models": [{"name": "models/gemini-3.5-flash"}]}
        else:
            resp.status_code = 503
            resp.json.return_value = {}
        return resp

    with patch("requests.get", side_effect=fake_get):
        results = council.health_monitor.probe_all()

    assert set(results.keys()) == {"openrouter", "gemini"}
    assert results["openrouter"].status == "DOWN"
    assert results["openrouter"].detail == "budget_exhausted"
    assert results["gemini"].status == "UP"

    spec = council.specialists["cyber_financial_analyst"]
    chain = [spec["primary_model"], *spec["fallback_models"]]
    plan = council._build_dispatch_plan(chain)
    assert all(prov == "gemini" for prov, _ in plan)
    assert [m for _, m in plan] == ["gemini-3.5-flash", "gemini-3.5-flash-lite"]


def test_hedge_disabled_by_default_waits_for_primary_without_parallel_call():
    council = ForensicCouncil()
    council.openrouter_api_key = "or-test-key"
    council.gemini_api_key = "gem-test-key"
    council.hedge_delay_seconds = 0.05
    council.timeout_per_agent_seconds = 2.0

    spec = council.specialists["cyber_financial_analyst"]
    gemini_calls = []

    async def slightly_slow_openrouter(model, prompt, system_prompt):
        await asyncio.sleep(0.15)
        return {
            "vote": "LOW-RISK",
            "scam_prob": 0.1,
            "confidence": 0.9,
            "risk_level": "LOW",
            "key_cues": [],
            "analysis": "Primary succeeded without hedge",
        }

    async def fast_gemini(model, prompt, system_prompt):
        gemini_calls.append(model)
        return {"vote": "LOW-RISK", "scam_prob": 0.1, "confidence": 0.9}

    with (
        patch.object(council, "_call_openrouter_api", side_effect=slightly_slow_openrouter),
        patch.object(council, "_call_gemini_api", side_effect=fast_gemini),
    ):
        res = asyncio.run(council._execute_agent("cyber_financial_analyst", spec, "OTP cua ban la 123456"))

    assert res["status"] == "SUCCESS"
    assert res["provider_used"] == "openrouter"
    assert res["api_calls_count"] == 1
    assert gemini_calls == []


def test_hedged_fallback_fires_after_delay_when_enabled():
    import time

    council = ForensicCouncil()
    council.openrouter_api_key = "or-test-key"
    council.gemini_api_key = "gem-test-key"
    council.hedge_enabled = True
    council.hedge_delay_seconds = 0.15
    council.timeout_per_agent_seconds = 2.0

    spec = council.specialists["cyber_financial_analyst"]

    async def slow_openrouter(model, prompt, system_prompt):
        await asyncio.sleep(5.0)
        return {"vote": "SCAM-RISK", "scam_prob": 0.9, "confidence": 0.9}

    async def fast_gemini(model, prompt, system_prompt):
        await asyncio.sleep(0.05)
        return {
            "vote": "LOW-RISK",
            "scam_prob": 0.1,
            "confidence": 0.9,
            "risk_level": "LOW",
            "key_cues": [],
            "analysis": "Fast hedge winner",
        }

    t0 = time.perf_counter()
    with (
        patch.object(council, "_call_openrouter_api", side_effect=slow_openrouter),
        patch.object(council, "_call_gemini_api", side_effect=fast_gemini),
    ):
        res = asyncio.run(council._execute_agent("cyber_financial_analyst", spec, "OTP cua ban la 123456"))
    elapsed = time.perf_counter() - t0

    assert res["status"] == "SUCCESS"
    assert res["provider_used"] == "gemini"
    assert res["model_used"] == "gemini-3.5-flash"
    assert elapsed < 0.8, f"Expected hedged fallback < 0.8s, took {elapsed:.2f}s"


def test_hard_overall_timeout_caps_tier2_under_budget():
    import time

    council = ForensicCouncil()
    council.openrouter_api_key = "or-test-key"
    council.gemini_api_key = "gem-test-key"
    council.timeout_per_agent_seconds = 2.0
    council.overall_timeout_seconds = 0.5
    council.hedge_enabled = True
    council.hedge_delay_seconds = 0.15

    async def hang_forever(model, prompt, system_prompt):
        await asyncio.sleep(5.0)
        return {"vote": "LOW-RISK", "scam_prob": 0.1, "confidence": 0.9}

    t0 = time.perf_counter()
    with (
        patch.object(council, "_call_openrouter_api", side_effect=hang_forever),
        patch.object(council, "_call_gemini_api", side_effect=hang_forever),
    ):
        res = asyncio.run(council.evaluate_council("Tin nhan test timeout"))
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.2, f"Expected hard overall timeout ~0.5s, took {elapsed:.2f}s"
    assert res["degraded_fallback"] is True
    assert res["final_label"] == "UNKNOWN"
    assert res["scam_type"] == "Không kết nối được chuyên gia AI (Tier 2)"
    assert "Không kết nối được với chuyên gia AI (Tier 2)" in res["unified_rationale"]


def test_openrouter_probe_detects_zero_account_credits_and_rejects_truncated_json():
    council = ForensicCouncil()
    council.openrouter_api_key = "or-test-key"
    council.gemini_api_key = ""

    def fake_get(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        if "/auth/key" in url:
            resp.json.return_value = {"data": {"limit_remaining": 50}}
        elif "/credits" in url:
            resp.json.return_value = {"data": {"total_credits": 0, "total_usage": 0.001}}
        return resp

    with patch("requests.get", side_effect=fake_get):
        results = council.health_monitor.probe_all()

    assert results["openrouter"].status == "DOWN"
    assert results["openrouter"].detail == "insufficient_credits"

    # Truncated JSON from OpenRouter must raise ValueError instead of guessing LOW-RISK
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": '{\n  "role_id": "ROLE_PSYCHO_TEENCODE'}}]
    }
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp) as mock_post:
        with pytest.raises(ValueError, match="Invalid or truncated JSON"):
            asyncio.run(council._call_openrouter_api("gemini-3.5-flash", "msg", "sys"))

        sent_payload = mock_post.call_args.kwargs["json"]
        assert sent_payload["max_tokens"] == 2048
        assert sent_payload["response_format"] == {"type": "json_object"}
        assert sent_payload["reasoning"] == {"effort": "low"}


def test_all_providers_marked_down_by_probe_fails_open_and_heals():
    council = ForensicCouncil()
    council.openrouter_api_key = "or-test-key"
    council.gemini_api_key = "gem-test-key"

    assert council.health_probe_timeout_seconds >= 6.0

    for prov in ("openrouter", "gemini"):
        council.health_monitor.mark_down(prov, detail="ReadTimeout")

    spec = council.specialists["cyber_financial_analyst"]

    async def ok_openrouter(model, prompt, system_prompt):
        return {
            "vote": "LOW-RISK",
            "scam_prob": 0.1,
            "confidence": 0.9,
            "risk_level": "LOW",
            "key_cues": [],
            "analysis": "Recovered after network switch",
        }

    with patch.object(council, "_call_openrouter_api", side_effect=ok_openrouter):
        res = asyncio.run(council._execute_agent("cyber_financial_analyst", spec, "Your Discord code is 123456"))

    assert res["status"] == "SUCCESS"
    assert res["provider_used"] == "openrouter"
    assert res["api_calls_count"] == 1
    assert not council.health_monitor.is_down("openrouter")


def test_openrouter_403_geo_restriction_only_trips_model_and_preserves_error_body():
    import httpx

    council = ForensicCouncil()
    council.openrouter_api_key = "or-test-key"
    council.gemini_api_key = ""

    geo_body = (
        '{"error":{"message":"This model is not available in your region.","code":403,'
        '"metadata":{"failed_routing_step":"Gate Endpoints with Geo Restrictions"}}}'
    )

    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    mock_resp = httpx.Response(403, text=geo_body, request=req)
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        with pytest.raises(httpx.HTTPStatusError, match="not available in your region"):
            asyncio.run(council._call_openrouter_api("gpt-6.1-sol", "msg", "sys"))

    spec = council.specialists["cyber_financial_analyst"]
    called_models = []

    async def geo_blocked_except_deepseek(model, prompt, system_prompt):
        called_models.append(model)
        if "deepseek" not in model:
            raise httpx.HTTPStatusError(
                f"403 Client Error: Forbidden | {geo_body}",
                request=req,
                response=mock_resp,
            )
        return {
            "vote": "LOW-RISK",
            "scam_prob": 0.1,
            "confidence": 0.9,
            "risk_level": "LOW",
            "key_cues": [],
            "analysis": "DeepSeek succeeded on OpenRouter",
        }

    with patch.object(council, "_call_openrouter_api", side_effect=geo_blocked_except_deepseek):
        res = asyncio.run(council._execute_agent("cyber_financial_analyst", spec, "OTP cua ban la 123456"))

    assert res["status"] == "SUCCESS"
    assert res["provider_used"] == "openrouter"
    assert res["model_used"] == "deepseek-v4.1-flash"
    assert "deepseek-v4.1-flash" in called_models
    assert council.circuit_breaker.is_available("provider:openrouter")
    assert not council.circuit_breaker.is_available("openrouter:gpt-6.1-sol")


def test_max_tokens_split_between_standard_and_reasoning_models():
    council = ForensicCouncil()
    council.openrouter_api_key = "or-test-key"
    assert council.max_tokens_default == 1024
    assert council.max_tokens_reasoning == 2048

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": '{"vote": "LOW-RISK", "scam_prob": 0.1, "confidence": 0.9}'}}]
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp) as mock_post:
        asyncio.run(council._call_openrouter_api("gpt-6.1-sol", "msg", "sys"))
        assert mock_post.call_args.kwargs["json"]["max_tokens"] == 1024

        asyncio.run(council._call_openrouter_api("gpt-5.6-sol-low", "msg", "sys"))
        assert mock_post.call_args.kwargs["json"]["max_tokens"] == 2048


def test_early_exit_2_0_investigators_cancels_slow_defender():
    import time

    council = ForensicCouncil()
    council.openrouter_api_key = "or-test-key"
    council.gemini_api_key = ""
    defender_cancelled = False

    async def fake_execute(role_key, spec, message, **kwargs):
        nonlocal defender_cancelled
        if role_key == "public_defender_advocate":
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                defender_cancelled = True
                raise
            return {
                "role_key": role_key, "role_id": "ROLE_DEFENDER", "display_name": "Defender",
                "model_used": "gpt-5.6-sol-low", "weight": 0.30, "vote": "LOW-RISK",
                "scam_prob": 0.10, "confidence": 0.90, "risk_level": "LOW",
                "key_cues": [], "sensitive_phrases": [], "analysis": "Slow defender",
                "cited_chunk_ids": [], "latency_ms": 5000.0, "api_calls_count": 1, "status": "SUCCESS",
            }
        await asyncio.sleep(0.02)
        return {
            "role_key": role_key, "role_id": spec["role_id"], "display_name": spec["display_name"],
            "model_used": spec["primary_model"], "weight": spec["weight"], "vote": "SCAM-RISK",
            "scam_prob": 0.90, "confidence": 0.92, "risk_level": "HIGH",
            "key_cues": ["fake_url"], "sensitive_phrases": [], "analysis": "Strong phishing",
            "cited_chunk_ids": [], "latency_ms": 20.0, "api_calls_count": 1, "status": "SUCCESS",
        }

    t0 = time.perf_counter()
    with patch.object(council, "_execute_agent", side_effect=fake_execute):
        res = council.evaluate_sync("Vietcombank bi khoa truy cap https://vcb-fake.xyz")
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.8
    assert defender_cancelled is True
    assert res["early_exit_triggered"] is True
    assert res["active_council_size"] == 2
    assert res["final_label"] == "SCAM-RISK"
    assert res["total_api_calls"] == 3


def test_early_exit_2_0_does_not_skew_borderline_borda_or_fire_when_defender_finished():
    council = ForensicCouncil()
    council.openrouter_api_key = "or-test-key"
    council.gemini_api_key = ""

    # 1. Both investigators at 0.76 -> worst-case 3-agent Borda = 0.70*0.76 = 0.532 < 0.60 -> MUST wait for Defender
    async def borderline_execute(role_key, spec, message, **kwargs):
        if role_key == "public_defender_advocate":
            await asyncio.sleep(0.05)
            return {
                "role_key": role_key, "role_id": "ROLE_DEFENDER", "display_name": "Defender",
                "model_used": "gpt-5.6-sol-low", "weight": 0.30, "vote": "LOW-RISK",
                "scam_prob": 0.10, "confidence": 0.90, "risk_level": "LOW",
                "key_cues": [], "sensitive_phrases": [], "analysis": "Legit notice",
                "cited_chunk_ids": [], "latency_ms": 50.0, "api_calls_count": 1, "status": "SUCCESS",
            }
        return {
            "role_key": role_key, "role_id": spec["role_id"], "display_name": spec["display_name"],
            "model_used": spec["primary_model"], "weight": spec["weight"], "vote": "SCAM-RISK",
            "scam_prob": 0.76, "confidence": 0.80, "risk_level": "HIGH",
            "key_cues": [], "sensitive_phrases": [], "analysis": "Borderline scam",
            "cited_chunk_ids": [], "latency_ms": 10.0, "api_calls_count": 1, "status": "SUCCESS",
        }

    with patch.object(council, "_execute_agent", side_effect=borderline_execute):
        res = council.evaluate_sync("Tin nhan 0.76 borderline")
    assert res["early_exit_triggered"] is False
    assert res["active_council_size"] == 3
    assert res["final_label"] == "UNKNOWN"

    # 2. Defender finishes first -> pending_tasks empty when 2nd investigator arrives -> early_exit_triggered must be False
    async def fast_defender_execute(role_key, spec, message, **kwargs):
        if role_key != "public_defender_advocate":
            await asyncio.sleep(0.03)
        return {
            "role_key": role_key, "role_id": spec["role_id"], "display_name": spec["display_name"],
            "model_used": spec["primary_model"], "weight": spec["weight"], "vote": "SCAM-RISK",
            "scam_prob": 0.92, "confidence": 0.95, "risk_level": "CRITICAL",
            "key_cues": [], "sensitive_phrases": [], "analysis": "Scam",
            "cited_chunk_ids": [], "latency_ms": 10.0, "api_calls_count": 1, "status": "SUCCESS",
        }

    with patch.object(council, "_execute_agent", side_effect=fast_defender_execute):
        res2 = council.evaluate_sync("Tin nhan defender xong truoc")
    assert res2["active_council_size"] == 3
    assert res2["early_exit_triggered"] is False


def test_async_clients_isolated_per_event_loop_across_threads():
    import threading

    council = ForensicCouncil()
    seen_clients = []
    barrier = threading.Barrier(2)

    def worker():
        async def run():
            c = council._get_async_client()
            seen_clients.append(c)
            await asyncio.to_thread(barrier.wait, 2.0)
            assert not c.is_closed
            await council.aclose()
            assert c.is_closed

        asyncio.run(run())

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert len(seen_clients) == 2
    assert seen_clients[0] is not seen_clients[1]


def test_gemini_direct_uses_reasoning_budget_for_non_lite_models():
    council = ForensicCouncil()
    council.gemini_api_key = "gem-key"
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"vote": "LOW-RISK", "scam_prob": 0.1, "confidence": 0.9}'}]}}]
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp) as mock_post:
        asyncio.run(council._call_gemini_api("gemini-3.5-flash", "msg", "sys"))
        assert mock_post.call_args.kwargs["json"]["generationConfig"]["maxOutputTokens"] == council.max_tokens_reasoning

        asyncio.run(council._call_gemini_api("gemini-3.5-flash-lite", "msg", "sys"))
        assert mock_post.call_args.kwargs["json"]["generationConfig"]["maxOutputTokens"] == council.max_tokens_default


def test_early_exit_2_0_does_not_skip_defender_on_weak_scam():
    council = ForensicCouncil()
    council.openrouter_api_key = "or-test-key"
    council.gemini_api_key = ""

    async def fake_execute(role_key, spec, message, **kwargs):
        if role_key == "public_defender_advocate":
            await asyncio.sleep(0.05)
            return {
                "role_key": role_key, "role_id": "ROLE_DEFENDER", "display_name": "Defender",
                "model_used": "gpt-5.6-sol-low", "weight": 0.30, "vote": "LOW-RISK",
                "scam_prob": 0.10, "confidence": 0.90, "risk_level": "LOW",
                "key_cues": [], "sensitive_phrases": [], "analysis": "Valid OTP",
                "cited_chunk_ids": [], "latency_ms": 50.0, "api_calls_count": 1, "status": "SUCCESS",
            }
        return {
            "role_key": role_key, "role_id": spec["role_id"], "display_name": spec["display_name"],
            "model_used": spec["primary_model"], "weight": spec["weight"], "vote": "SCAM-RISK",
            "scam_prob": 0.62, "confidence": 0.65, "risk_level": "HIGH",
            "key_cues": [], "sensitive_phrases": [], "analysis": "Weakly suspicious",
            "cited_chunk_ids": [], "latency_ms": 10.0, "api_calls_count": 1, "status": "SUCCESS",
        }

    with patch.object(council, "_execute_agent", side_effect=fake_execute):
        res = council.evaluate_sync("Tin nhan hoi nghi ngo nhung co the hop le")

    assert res["early_exit_triggered"] is False
    assert res["active_council_size"] == 3
    assert res["defender_intervened"] is True

