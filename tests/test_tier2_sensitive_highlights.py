import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pytest
from fastapi.testclient import TestClient

import api.app as api
from pipeline.forensic_council import ForensicCouncil
from pipeline.sensitive_highlights import (
    DEFAULT_REASONS,
    extract_heuristic_sensitive_phrases,
    extract_verified_sensitive_highlights,
    recalibrate_highlights_severity,
    resolve_severity,
)
from pipeline.tier2_cache import DEFAULT_PROMPT_VERSION, Tier2CacheManager
from pipeline.two_tier_router import TwoTierRouter


@pytest.fixture(autouse=True)
def isolate_tier2_cache_from_live_postgres(monkeypatch):
    def _no_postgres(*args, **kwargs):
        raise ConnectionError("Isolated unit test: Postgres disabled")

    monkeypatch.setattr("psycopg.connect", _no_postgres)
    isolated_cache = Tier2CacheManager(database_url="postgresql://127.0.0.1:1/test")
    monkeypatch.setattr(api, "cache_manager", isolated_cache)
    yield
    isolated_cache._memory_cache.clear()


def test_verbatim_verification_casing_preservation_and_hallucination_drop():
    msg = "Vietcombank thông báo: Cung cấp Mã OTP và Chuyển Khoản ngay để mở khóa."
    specialists = [
        {
            "role_id": "ROLE_CYBER_BANK",
            "sensitive_phrases": [
                {"phrase": "mã otp", "category": "otp", "reason": "Không chia sẻ mã xác thực."},
                {"phrase": "chuyển khoản", "category": "transfer", "reason": ""},
                {"phrase": "chuyển 100 triệu ngay", "category": "financial", "reason": "Hallucinated"},
                {"phrase": "a", "category": "manipulation", "reason": "Too short"},
                {"phrase": "x" * 81, "category": "manipulation", "reason": "Too long"},
                12345,
            ],
        },
        {
            "role_id": "ROLE_PSYCHO_TEENCODE",
            "sensitive_phrases": ["mở khóa"],
        },
    ]

    highlights = extract_verified_sensitive_highlights(msg, specialists, final_label="SCAM-RISK")

    assert [h["phrase"] for h in highlights] == ["Mã OTP", "Chuyển Khoản", "mở khóa"]
    assert highlights[0]["category"] == "credential"
    assert highlights[0]["severity"] == "danger"
    assert highlights[0]["reason"] == "Không chia sẻ mã xác thực."
    assert highlights[0]["source_role"] == "ROLE_CYBER_BANK"

    assert highlights[1]["category"] == "financial"
    assert highlights[1]["severity"] == "danger"
    assert highlights[1]["reason"] == DEFAULT_REASONS[("danger", "financial")]

    assert highlights[2]["category"] == "manipulation"
    assert highlights[2]["severity"] == "warning"
    assert highlights[2]["source_role"] == "ROLE_PSYCHO_TEENCODE"


def test_rejects_redacted_placeholders_and_long_reason_truncation():
    msg = "Gửi mã OTP [OTP_REDACTED] tới [PHONE_REDACTED] và REDACTED_TOKEN ngay lập tức."
    long_reason = "Lý do rất dài " * 20
    specialists = [
        {
            "role_id": "ROLE_CYBER_BANK",
            "sensitive_phrases": [
                {"phrase": "[OTP_REDACTED]", "category": "credential", "reason": "Placeholder"},
                {"phrase": "[PHONE_REDACTED]", "category": "link_or_contact", "reason": "Placeholder"},
                {"phrase": "REDACTED_TOKEN", "category": "credential", "reason": "Contains redacted"},
                {"phrase": "mã OTP", "category": "credential", "reason": long_reason},
            ],
        }
    ]

    highlights = extract_verified_sensitive_highlights(msg, specialists, final_label="SCAM-RISK")

    assert [h["phrase"] for h in highlights] == ["mã OTP"]
    assert len(highlights[0]["reason"]) <= 160
    assert highlights[0]["reason"].endswith("...")


def test_key_cues_fallback_accepts_only_verbatim_substrings():
    msg = "Tài khoản sẽ bị khóa trong 24h nếu không xác nhận."
    specialists = [
        {
            "role_id": "ROLE_PSYCHO_TEENCODE",
            "key_cues": ["trong 24h", "Vi phạm quy định NHNN", "tạo áp lực tâm lý"],
        }
    ]

    highlights = extract_verified_sensitive_highlights(msg, specialists, final_label="SCAM-RISK")

    assert [h["phrase"] for h in highlights] == ["trong 24h"]
    assert highlights[0]["category"] == "manipulation"
    assert highlights[0]["severity"] == "warning"


def test_overlap_priority_dedup_reading_order_and_max_items_cap():
    msg = "Cảnh báo khẩn cấp: cung cấp mã OTP, mật khẩu, CCCD, chuyển khoản, chuyển tiền, rửa tiền, trúng thưởng, lệnh bắt, cài app ngay."
    specialists = [
        {
            "role_id": "ROLE_CYBER_BANK",
            "sensitive_phrases": [
                {"phrase": "cung cấp mã OTP", "category": "manipulation", "reason": "Low prio longer"},
                {"phrase": "mã OTP", "category": "credential", "reason": "High prio credential"},
                {"phrase": "mật khẩu", "category": "credential", "reason": "Cred"},
                {"phrase": "CCCD", "category": "credential", "reason": "Cred"},
                {"phrase": "chuyển khoản", "category": "financial", "reason": "Fin"},
                {"phrase": "chuyển tiền", "category": "financial", "reason": "Fin"},
            ],
        },
        {
            "role_id": "ROLE_PSYCHO_TEENCODE",
            "sensitive_phrases": [
                {"phrase": "MÃ OTP", "category": "credential", "reason": "Duplicate case-insensitive"},
                {"phrase": "Cảnh báo khẩn cấp", "category": "urgency", "reason": "Longer urgency"},
                {"phrase": "khẩn cấp", "category": "urgency", "reason": "Shorter overlapping urgency"},
                {"phrase": "rửa tiền", "category": "financial", "reason": "Fin"},
                {"phrase": "trúng thưởng", "category": "financial", "reason": "Fin"},
                {"phrase": "lệnh bắt", "category": "impersonation", "reason": "Imp"},
                {"phrase": "cài app", "category": "link_or_contact", "reason": "Link"},
            ],
        },
    ]

    all_highlights = extract_verified_sensitive_highlights(
        msg, specialists, final_label="SCAM-RISK", max_items=10
    )
    all_phrases = [h["phrase"] for h in all_highlights]
    assert "mã OTP" in all_phrases
    assert "cung cấp mã OTP" not in all_phrases
    assert "Cảnh báo khẩn cấp" in all_phrases
    assert "khẩn cấp" not in all_phrases

    highlights = extract_verified_sensitive_highlights(msg, specialists, final_label="SCAM-RISK")
    assert len(highlights) == 8
    phrases = [h["phrase"] for h in highlights]
    assert "mã OTP" in phrases
    assert "cung cấp mã OTP" not in phrases
    assert "lệnh bắt" in phrases
    assert "Cảnh báo khẩn cấp" not in phrases
    positions = [msg.index(p) for p in phrases]
    assert positions == sorted(positions)

    capped = extract_verified_sensitive_highlights(msg, specialists, final_label="SCAM-RISK", max_items=3)
    assert [h["phrase"] for h in capped] == ["mã OTP", "mật khẩu", "CCCD"]


@pytest.mark.parametrize("label", ["LOW-RISK", "LOW_RISK", "SAFE", "HAM", " low-risk "])
@pytest.mark.parametrize(
    "category",
    ["credential", "financial", "impersonation", "link_or_contact", "urgency", "manipulation"],
)
def test_resolve_severity_low_risk_always_info(label, category):
    assert resolve_severity(label, category) == "info"


@pytest.mark.parametrize("label", ["SCAM-RISK", "SCAM_RISK", "DANGEROUS", "UNKNOWN"])
@pytest.mark.parametrize(
    "category,expected",
    [
        ("credential", "danger"),
        ("financial", "danger"),
        ("impersonation", "danger"),
        ("link_or_contact", "danger"),
        ("urgency", "warning"),
        ("manipulation", "warning"),
    ],
)
def test_resolve_severity_scam_and_unknown(label, category, expected):
    assert resolve_severity(label, category) == expected


def test_empty_and_benign_messages_produce_no_highlights():
    assert extract_verified_sensitive_highlights("", [{"role_id": "ROLE_CYBER_BANK", "sensitive_phrases": ["OTP"]}], "SCAM-RISK") == []
    assert extract_verified_sensitive_highlights("   ", [{"role_id": "ROLE_CYBER_BANK", "sensitive_phrases": ["OTP"]}], "SCAM-RISK") == []
    assert extract_heuristic_sensitive_phrases("") == []
    assert extract_heuristic_sensitive_phrases("Alo 1 2 3 4") == []


def test_heuristic_matcher_covers_vietnamese_terms_and_teencode():
    msg = (
        "Công an và Viện kiểm sát ra lệnh bắt do rửa tiền. "
        "Chuyển tiền vào tài khoản tạm giữ, gửi mã OTP, mật khẩu, CCCD, sinh trắc học trong 24h "
        "hoặc cài app tại https://fake-bank.xyz. T4i kh04n n9an h4n9 cần x4c thuc khẩn cấp."
    )
    items = extract_heuristic_sensitive_phrases(msg)
    phrases = {item["phrase"] for item in items}

    for expected in [
        "Công an",
        "Viện kiểm sát",
        "lệnh bắt",
        "rửa tiền",
        "Chuyển tiền",
        "tài khoản tạm giữ",
        "mã OTP",
        "mật khẩu",
        "CCCD",
        "sinh trắc học",
        "trong 24h",
        "cài app",
        "https://fake-bank.xyz",
        "T4i kh04n",
        "n9an h4n9",
        "x4c thuc",
        "khẩn cấp",
    ]:
        assert expected in phrases
        assert expected in msg


def test_recalibrate_highlights_severity_on_rag_downgrade():
    original = [
        {
            "phrase": "Mã OTP",
            "category": "credential",
            "severity": "info",
            "reason": DEFAULT_REASONS[("info", "credential")],
            "source_role": "ROLE_CYBER_BANK",
        },
        {
            "phrase": "trong 24h",
            "category": "urgency",
            "severity": "info",
            "reason": "Lý do riêng từ chuyên gia.",
            "source_role": "ROLE_PSYCHO_TEENCODE",
        },
    ]

    recalibrated = recalibrate_highlights_severity(original, "UNKNOWN")

    assert original[0]["severity"] == "info"
    assert recalibrated[0]["severity"] == "danger"
    assert recalibrated[0]["reason"] == DEFAULT_REASONS[("danger", "credential")]
    assert recalibrated[1]["severity"] == "warning"
    assert recalibrated[1]["reason"] == "Lý do riêng từ chuyên gia."


def test_council_compute_consensus_exposes_highlights_across_verdicts():
    council = ForensicCouncil()
    msg = "Mã OTP giao dịch của bạn là 839201. Không chia sẻ mã này cho bất kỳ ai."
    completed = [
        {
            "role_key": "cyber_financial_analyst",
            "role_id": "ROLE_CYBER_BANK",
            "weight": 0.35,
            "vote": "LOW-RISK",
            "scam_prob": 0.08,
            "confidence": 0.92,
            "analysis": "Thông báo OTP chuẩn.",
            "sensitive_phrases": [
                {"phrase": "mã otp", "category": "credential", "reason": "Không chia sẻ OTP cho người khác."}
            ],
        },
        {
            "role_key": "psycholinguistic_slang_profiler",
            "role_id": "ROLE_PSYCHO_TEENCODE",
            "weight": 0.35,
            "vote": "LOW-RISK",
            "scam_prob": 0.10,
            "confidence": 0.90,
            "analysis": "Không có áp lực tâm lý.",
            "sensitive_phrases": [],
        },
        {
            "role_key": "public_defender_advocate",
            "role_id": "ROLE_DEFENDER",
            "weight": 0.30,
            "vote": "LOW-RISK",
            "scam_prob": 0.05,
            "confidence": 0.95,
            "analysis": "Giao dịch hợp lệ.",
            "sensitive_phrases": [],
        },
    ]

    consensus = council._compute_consensus(completed, start_overall=0.0, message=msg)

    assert consensus["final_label"] == "LOW-RISK"
    assert len(consensus["sensitive_highlights"]) == 1
    assert consensus["sensitive_highlights"] == consensus["council_deliberation"]["sensitive_highlights"]
    assert consensus["sensitive_highlights"][0]["phrase"] == "Mã OTP"
    assert consensus["sensitive_highlights"][0]["severity"] == "info"


def test_council_offline_eval_and_vibi_max_tokens():
    council = ForensicCouncil()
    for attr in ("openrouter_api_key", "gemini_api_key", "openai_api_key", "anthropic_api_key", "groq_api_key"):
        setattr(council, attr, "")

    benign_res = council.evaluate_sync("Alo 1 2 3 4")
    assert benign_res["council_deliberation"]["sensitive_highlights"] == []

    scam_res = council.evaluate_sync("Vietcombank: Khóa tài khoản trong 24h, gửi Mã OTP tại https://vcb-fake.xyz")
    phrases = [h["phrase"] for h in scam_res["council_deliberation"]["sensitive_highlights"]]
    assert "Mã OTP" in phrases
    assert "Khóa tài khoản" in phrases
    assert "https://vcb-fake.xyz" in phrases

    council.openai_api_key = "test-vibi-key"
    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": '{"vote": "LOW-RISK", "scam_prob": 0.1, "confidence": 0.9, "sensitive_phrases": []}'}}]
        }
        mock_post.return_value = mock_resp
        asyncio.run(council._call_vibi_api("gpt-6.1-sol", "msg", "sys"))
        assert mock_post.call_args.kwargs["json"]["max_tokens"] == 1024


def test_router_recalibrates_highlights_on_rag_downgrade_and_preserves_raw_url_casing():
    router = TwoTierRouter.__new__(TwoTierRouter)
    router.tau = 0.90
    router.use_council = True
    router.tier1_classifier = MagicMock()
    router.tier1_classifier.predict.return_value = {
        "label": "HAM",
        "class_id": 0,
        "confidence": 0.55,
        "calibrated_scam_prob": 0.45,
        "latency_ms": 5.0,
        "matched_cues": [],
    }
    router.url_signals = MagicMock()
    router.url_signals.analyze.return_value = {
        "known_threat_match": False,
        "hostname": "vcb-fake.xyz",
        "signals": [],
    }
    router.rag_retriever = MagicMock()
    router.rag_retriever.retrieve.return_value = (
        [{"chunk_id": 7, "title": "NHNN", "source_url": "https://sbv.gov.vn", "text": "Cảnh báo OTP"}],
        {"status": "USED", "sources": [{"chunk_id": 7}]},
    )

    original_delib = {
        "final_synthesis": "Safe",
        "consensus_ratio": "0/3",
        "sensitive_highlights": [
            {
                "phrase": "mã otp",
                "category": "credential",
                "severity": "info",
                "reason": DEFAULT_REASONS[("info", "credential")],
                "source_role": "ROLE_CYBER_BANK",
            },
            {
                "phrase": "https://vcb-fake.xyz",
                "category": "link_or_contact",
                "severity": "info",
                "reason": DEFAULT_REASONS[("info", "link_or_contact")],
                "source_role": "ROLE_CYBER_BANK",
            },
        ],
    }
    router.council = MagicMock()
    router.council.evaluate_sync.return_value = {
        "final_label": "LOW-RISK",
        "consensus_scam_prob": 0.12,
        "risk_level": "LOW",
        "unified_rationale": "An toàn.",
        "early_exit_triggered": False,
        "defender_intervened": False,
        "total_latency_ms": 15.0,
        "estimated_council_cost_usd": 0.0002,
        "cited_chunk_ids": [],
        "specialist_votes": {
            "cyber": {"role_id": "ROLE_CYBER_BANK", "vote": "LOW-RISK", "analysis": "Safe", "cited_chunk_ids": []}
        },
        "council_deliberation": original_delib,
    }

    raw_msg = "Nhập Mã OTP tại https://VCB-Fake.XYZ/login?token=secret để kiểm tra."
    res = router.classify(raw_msg)

    assert res["final_label"] == "UNKNOWN"
    highlights = res["council_deliberation"]["sensitive_highlights"]
    assert [h["phrase"] for h in highlights] == ["Mã OTP", "https://VCB-Fake.XYZ"]
    assert all(h["severity"] == "danger" for h in highlights)
    assert highlights[0]["reason"] == DEFAULT_REASONS[("danger", "credential")]
    assert original_delib["sensitive_highlights"][0]["severity"] == "info"


def test_router_single_llm_fallback_exposes_highlights_without_specialist_keys():
    router = TwoTierRouter.__new__(TwoTierRouter)
    router.tau = 0.90
    router.use_council = False
    router.council = None
    router.rag_retriever = None
    router.tier1_classifier = MagicMock()
    router.tier1_classifier.predict.return_value = {
        "label": "HAM",
        "class_id": 0,
        "confidence": 0.55,
        "calibrated_scam_prob": 0.45,
        "latency_ms": 3.0,
        "matched_cues": [],
    }
    router.url_signals = MagicMock()
    router.tier2_registry = MagicMock()
    router.tier2_registry.generate_content.return_value = {
        "success": True,
        "text": json.dumps(
            {
                "is_scam": True,
                "confidence": 0.94,
                "scam_type": "Mạo danh ngân hàng",
                "risk_level": "HIGH",
                "explanation": "Yêu cầu gửi OTP và chuyển khoản khẩn cấp.",
                "sensitive_phrases": [
                    {"phrase": "mã otp", "category": "credential", "reason": "Yêu cầu chiếm đoạt OTP."},
                    {"phrase": "[PHONE_REDACTED]", "category": "link_or_contact", "reason": "Should drop"},
                ],
                "cited_chunk_ids": [],
            },
            ensure_ascii=False,
        ),
        "tier": "lite",
        "model_used": "gemini-3.5-flash-lite",
        "latency_ms": 42.0,
    }

    res = router.classify("Vui lòng gửi Mã OTP gấp tới số 0912345678.")

    assert res["routing_path"] == "TIER_2_CLOUD_FALLBACK"
    assert set(res["council_deliberation"].keys()) == {"sensitive_highlights"}
    highlights = res["council_deliberation"]["sensitive_highlights"]
    assert len(highlights) == 1
    assert highlights[0]["phrase"] == "Mã OTP"
    assert highlights[0]["severity"] == "danger"
    assert highlights[0]["source_role"] == "TIER2_CLOUD"


def test_api_scan_evidence_and_cache_roundtrip_across_verdicts(monkeypatch):
    client = TestClient(api.app, headers={"Authorization": "Bearer test-service-token"})

    scam_msg = "Vietcombank: Khóa tài khoản trong 24h, gửi Mã OTP ngay!"
    scam_router = MagicMock()
    scam_router.classify.return_value = {
        "message": scam_msg,
        "final_label": "SCAM-RISK",
        "final_confidence": 0.93,
        "is_scam": True,
        "is_unknown": False,
        "scam_type": "Mạo danh ngân hàng",
        "risk_level": "HIGH",
        "explanation": "Phát hiện dấu hiệu mạo danh ngân hàng đòi OTP.",
        "routing_path": "TIER_2_FORENSIC_COUNCIL",
        "routing_reason": "Escalated",
        "model_name": "ForensicCouncil-v1.1 (FullPanel)",
        "escalated": True,
        "total_latency_ms": 120.0,
        "total_cost_usd": 0.0003,
        "tier1_telemetry": {"label": "SCAM", "confidence": 0.65, "matched_cues": ["Khóa tài khoản"]},
        "tier2_telemetry": {"status": "EXECUTED", "specialist_votes": {}},
        "council_deliberation": {
            "final_synthesis": "SCAM-RISK",
            "consensus_ratio": "3/3",
            "sensitive_highlights": [
                {
                    "phrase": "khóa tài khoản",
                    "category": "urgency",
                    "severity": "warning",
                    "reason": "Đe dọa khóa tài khoản.",
                    "source_role": "ROLE_PSYCHO_TEENCODE",
                },
                {
                    "phrase": "Mã OTP",
                    "category": "credential",
                    "severity": "danger",
                    "reason": "Yêu cầu mã OTP.",
                    "source_role": "ROLE_CYBER_BANK",
                },
                {
                    "phrase": "không tồn tại trong tin nhắn",
                    "category": "manipulation",
                    "severity": "warning",
                    "reason": "Should be filtered",
                    "source_role": "ROLE_DEFENDER",
                },
            ],
        },
    }
    monkeypatch.setattr(api, "router_instance", scam_router)

    first = client.post("/api/v1/scan", json={"content": scam_msg, "check_type": "SMS"})
    assert first.status_code == 200
    first_data = first.json()["data"]
    assert first_data["verdict"]["risk_level"] == "SCAM_RISK"
    assert first_data["verdict"]["evidence"] == ["Khóa tài khoản", "Mã OTP"]
    assert [h["phrase"] for h in first_data["council_deliberation"]["sensitive_highlights"]] == [
        "Khóa tài khoản",
        "Mã OTP",
    ]
    assert scam_router.classify.call_count == 1

    second = client.post("/api/v1/scan", json={"content": scam_msg, "check_type": "SMS"})
    assert second.status_code == 200
    second_data = second.json()["data"]
    assert second_data["verdict"]["decided_by"] == "CACHE"
    assert second_data["verdict"]["evidence"] == ["Khóa tài khoản", "Mã OTP"]
    assert second_data["council_deliberation"]["sensitive_highlights"] == first_data["council_deliberation"]["sensitive_highlights"]
    assert scam_router.classify.call_count == 1

    low_msg = "Mã OTP xác thực Shopee của bạn là 123456. Không chia sẻ cho ai."
    low_router = MagicMock()
    low_router.classify.return_value = {
        "message": low_msg,
        "final_label": "LOW-RISK",
        "final_confidence": 0.95,
        "is_scam": False,
        "is_unknown": False,
        "scam_type": "Thông báo dịch vụ",
        "risk_level": "LOW",
        "explanation": "OTP chuẩn.",
        "routing_path": "TIER_2_FORENSIC_COUNCIL",
        "model_name": "ForensicCouncil-v1.1 (FullPanel)",
        "escalated": True,
        "total_latency_ms": 80.0,
        "total_cost_usd": 0.0002,
        "tier1_telemetry": {"label": "HAM", "confidence": 0.60, "matched_cues": []},
        "tier2_telemetry": {"status": "EXECUTED", "specialist_votes": {}},
        "council_deliberation": {
            "final_synthesis": "LOW-RISK",
            "consensus_ratio": "0/3",
            "sensitive_highlights": [
                {
                    "phrase": "Mã OTP",
                    "category": "credential",
                    "severity": "info",
                    "reason": "Không chia sẻ OTP cho ai.",
                    "source_role": "ROLE_DEFENDER",
                }
            ],
        },
    }
    monkeypatch.setattr(api, "router_instance", low_router)

    low_resp = client.post("/api/v1/scan", json={"content": low_msg, "check_type": "SMS"})
    assert low_resp.status_code == 200
    low_data = low_resp.json()["data"]
    assert low_data["verdict"]["risk_level"] == "LOW_RISK"
    assert low_data["verdict"]["evidence"] == []
    assert low_data["council_deliberation"]["sensitive_highlights"][0]["phrase"] == "Mã OTP"
    assert low_data["council_deliberation"]["sensitive_highlights"][0]["severity"] == "info"


def test_tier2_cache_prompt_version_v2_and_highlights_roundtrip():
    assert DEFAULT_PROMPT_VERSION == "v2"
    cache = Tier2CacheManager()
    content = "Yêu cầu chuyển khoản và cung cấp Mã OTP ngay."
    key = cache.build_key("MESSAGE", content)
    assert ":v2:" in key

    expected_highlights = [
        {
            "phrase": "chuyển khoản",
            "category": "financial",
            "severity": "danger",
            "reason": "Liên quan giao dịch tài chính.",
            "source_role": "ROLE_CYBER_BANK",
        },
        {
            "phrase": "Mã OTP",
            "category": "credential",
            "severity": "danger",
            "reason": "Thông tin xác thực nhạy cảm.",
            "source_role": "ROLE_CYBER_BANK",
        },
    ]
    stored = cache.store(
        "MESSAGE",
        content,
        {
            "routing_path": "TIER_2_FORENSIC_COUNCIL",
            "final_label": "SCAM-RISK",
            "is_scam": True,
            "final_confidence": 0.91,
            "risk_level": "HIGH",
            "scam_type": "Mạo danh ngân hàng",
            "explanation": "Lừa đảo chiếm đoạt OTP.",
            "council_deliberation": {
                "final_synthesis": "SCAM-RISK",
                "consensus_ratio": "3/3",
                "sensitive_highlights": expected_highlights,
            },
        },
    )
    assert stored is True

    hit = cache.lookup("MESSAGE", content)
    assert hit is not None
    assert hit["decided_by"] == "CACHE"
    assert hit["council_deliberation"]["sensitive_highlights"] == expected_highlights


def test_end_to_end_scan_council_unknown_and_zero_extra_llm_calls(monkeypatch):
    with patch("pipeline.two_tier_router.LocalPhoBERTClassifier") as mock_t1_cls, patch(
        "pipeline.two_tier_router.ModelRegistry"
    ):
        router = TwoTierRouter(use_council=True, rag_retriever=None)

    mock_t1_cls.return_value.predict.return_value = {
        "label": "REVIEW",
        "class_id": 0,
        "confidence": 0.52,
        "calibrated_scam_prob": 0.48,
        "latency_ms": 4.0,
        "matched_cues": [],
    }
    for attr in ("openrouter_api_key", "openai_api_key", "anthropic_api_key", "groq_api_key"):
        setattr(router.council, attr, "")
    router.council.gemini_api_key = "test-gemini-key"
    monkeypatch.setattr(
        router.url_signals.phishtank,
        "lookup",
        MagicMock(return_value={"source": "phishtank", "status": "NO_MATCH"}),
    )
    monkeypatch.setattr(
        router.url_signals.safe_browsing,
        "lookup",
        MagicMock(return_value={"source": "safe_browsing", "status": "NO_MATCH"}),
    )

    provider = AsyncMock(
        side_effect=[
            {
                "vote": "SCAM-RISK",
                "scam_prob": 0.62,
                "confidence": 0.65,
                "risk_level": "MEDIUM",
                "key_cues": [],
                "sensitive_phrases": [
                    {
                        "phrase": "chuyển khoản",
                        "category": "financial",
                        "reason": "Đề cập chuyển khoản cần xác minh thêm.",
                    }
                ],
                "analysis": "Có nhắc chuyển khoản nhưng chưa đủ chứng cứ.",
                "cited_chunk_ids": [],
            },
            {
                "vote": "UNKNOWN",
                "scam_prob": 0.50,
                "confidence": 0.55,
                "risk_level": "MEDIUM",
                "key_cues": [],
                "sensitive_phrases": [
                    {
                        "phrase": "trong 24h",
                        "category": "urgency",
                        "reason": "Có mốc thời gian ngắn cần lưu ý.",
                    }
                ],
                "analysis": "Ngữ cảnh mơ hồ.",
                "cited_chunk_ids": [],
            },
            {
                "vote": "LOW-RISK",
                "scam_prob": 0.35,
                "confidence": 0.60,
                "risk_level": "LOW",
                "key_cues": [],
                "sensitive_phrases": [],
                "analysis": "Chưa có bằng chứng lừa đảo rõ ràng.",
                "cited_chunk_ids": [],
            },
        ]
    )
    monkeypatch.setattr(router.council, "_call_gemini_api", provider)
    monkeypatch.setattr(api, "router_instance", router)

    client = TestClient(api.app, headers={"Authorization": "Bearer test-service-token"})
    msg = "Nhắc bạn chuyển khoản học phí trong 24h nhé."
    resp = client.post("/api/v1/scan", json={"content": msg, "check_type": "SMS"})

    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    assert provider.await_count == 3
    assert data["verdict"]["risk_level"] == "UNKNOWN"
    assert data["verdict"]["evidence"] == ["chuyển khoản", "trong 24h"]
    highlights = data["council_deliberation"]["sensitive_highlights"]
    assert [(h["phrase"], h["severity"]) for h in highlights] == [
        ("chuyển khoản", "danger"),
        ("trong 24h", "warning"),
    ]


def test_max_items_retains_highest_priority_spans_before_reading_order_sort():
    msg = (
        "Cảnh báo khẩn cấp, vui lòng xử lý gấp để bảo mật hồ sơ, "
        "xác nhận mã OTP và gửi ảnh CCCD ngay lập tức."
    )
    specialists = [
        {
            "role_id": "ROLE_CYBER_BANK",
            "sensitive_phrases": [
                {"phrase": "Cảnh báo khẩn cấp", "category": "urgency", "reason": "Tạo áp lực."},
                {"phrase": "xử lý gấp", "category": "urgency", "reason": "Thúc ép."},
                {"phrase": "bảo mật hồ sơ", "category": "manipulation", "reason": "Cô lập nạn nhân."},
                {"phrase": "mã OTP", "category": "credential", "reason": "Thông tin xác thực."},
                {"phrase": "CCCD", "category": "credential", "reason": "Giấy tờ định danh."},
                {"phrase": "ngay lập tức", "category": "urgency", "reason": "Áp lực thời gian."},
            ],
        }
    ]

    highlights = extract_verified_sensitive_highlights(
        msg,
        specialists,
        final_label="SCAM-RISK",
        max_items=3,
    )

    assert len(highlights) == 3
    phrases = [h["phrase"] for h in highlights]
    assert "mã OTP" in phrases
    assert "CCCD" in phrases
    assert phrases == sorted(phrases, key=lambda p: msg.index(p))


def test_verbatim_matching_handles_nfd_unicode_and_multi_whitespace():
    import unicodedata

    nfd_msg = unicodedata.normalize(
        "NFD",
        "Vui lòng gửi  Mã   OTP\nvà chuyển   khoản ngay để mở khóa.",
    )
    specialists = [
        {
            "role_id": "ROLE_CYBER_BANK",
            "sensitive_phrases": [
                {"phrase": "mã otp", "category": "credential", "reason": "Không chia sẻ OTP."},
                {"phrase": "chuyển khoản", "category": "financial", "reason": "Không chuyển tiền."},
            ],
        }
    ]

    highlights = extract_verified_sensitive_highlights(
        nfd_msg,
        specialists,
        final_label="SCAM-RISK",
    )

    assert len(highlights) == 2
    assert highlights[0]["phrase"] == unicodedata.normalize("NFD", "Mã   OTP")
    assert highlights[0]["phrase"] in nfd_msg
    assert highlights[1]["phrase"] == unicodedata.normalize("NFD", "chuyển   khoản")
    assert highlights[1]["phrase"] in nfd_msg


def test_api_scan_cache_hit_projects_evidence_and_highlights_across_spacing_and_nfd(monkeypatch):
    import unicodedata

    monkeypatch.setenv("AI_SERVICE_TOKEN", "test-service-token")
    monkeypatch.setattr(api, "save_scan", lambda *args, **kwargs: None)

    cached_result = {
        "final_label": "SCAM-RISK",
        "risk_level": "CRITICAL",
        "confidence": 0.96,
        "scam_type": "Giả mạo ngân hàng",
        "explanation": "Yêu cầu gửi mã OTP bất thường.",
        "tier_executed": 2,
        "routing_path": "TIER_2_FORENSIC_COUNCIL",
        "escalated": True,
        "tier1_telemetry": {"matched_cues": []},
        "tier2_telemetry": {
            "consensus_ratio": "3/3",
            "model_used": "ForensicCouncil-v2.0",
            "early_exit": False,
            "defender_intervened": False,
            "specialist_votes": {},
        },
        "council_deliberation": {
            "final_synthesis": "Yêu cầu cung cấp OTP.",
            "consensus_ratio": "3/3",
            "sensitive_highlights": [
                {
                    "phrase": "MÃ OTP",
                    "category": "credential",
                    "severity": "danger",
                    "reason": "Không cung cấp mã OTP.",
                    "source_role": "ROLE_CYBER_BANK",
                }
            ],
        },
    }

    router = MagicMock()
    router.classify = MagicMock(return_value=cached_result)
    monkeypatch.setattr(api, "router_instance", router)

    client = TestClient(api.app, headers={"Authorization": "Bearer test-service-token"})
    first_resp = client.post("/api/v1/scan", json={"content": "Gửi MÃ OTP ngay!", "check_type": "SMS"})
    assert first_resp.status_code == 200, first_resp.text
    assert router.classify.call_count == 1

    spaced_nfd_msg = unicodedata.normalize("NFD", "gửi  mã   otp ngay!")
    second_resp = client.post("/api/v1/scan", json={"content": spaced_nfd_msg, "check_type": "SMS"})
    assert second_resp.status_code == 200, second_resp.text
    assert router.classify.call_count == 1
    data = second_resp.json()["data"]
    expected_verbatim = unicodedata.normalize("NFD", "mã   otp")
    assert data["verdict"]["evidence"] == [expected_verbatim]
    projected_highlights = data["council_deliberation"]["sensitive_highlights"]
    assert len(projected_highlights) == 1
    assert projected_highlights[0]["phrase"] == expected_verbatim
    assert projected_highlights[0]["phrase"] in spaced_nfd_msg


