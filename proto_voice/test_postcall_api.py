from fastapi.testclient import TestClient

from proto_voice import gateway
from proto_voice.audio_transcriber import TranscriptionResult


class StubTranscriber:
    def __init__(self, transcript: str):
        self.transcript = transcript
        self.gemini_api_key = "stub"
        self.openai_api_key = ""

    def transcribe(self, audio_bytes: bytes, filename: str = "recording.m4a") -> TranscriptionResult:
        return TranscriptionResult(
            transcript=self.transcript,
            provider="stub",
            model="stub-stt",
            mime_type="audio/wav",
            latency_ms=12.5,
        )


class StubRouter:
    def __init__(self, result: dict):
        self.result = result
        self.last_message = ""

    def classify(self, message: str, force_tier2: bool = False, check_type: str = "SMS") -> dict:
        self.last_message = message
        return self.result


def test_analyze_recording_rejects_empty_body():
    client = TestClient(gateway.app)
    resp = client.post("/api/voice/analyze-recording", content=b"")
    assert resp.status_code == 400


def test_analyze_recording_handles_silent_audio_without_calling_router(monkeypatch):
    monkeypatch.setattr(gateway, "get_transcriber", lambda: StubTranscriber(""))
    client = TestClient(gateway.app)
    resp = client.post(
        "/api/voice/analyze-recording",
        content=b"RIFF....WAVEfmt ",
        headers={"X-Filename": "silent.wav", "X-Call-Number": "0782513469", "X-Duration-Sec": "5"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["verdict"] == "UNKNOWN"
    assert body["tier_executed"] == 0
    assert body["transcript"] == ""


def test_analyze_recording_scam_transcript_returns_scam_risk(monkeypatch):
    scam_text = "Alo tôi gọi từ công an điều tra rửa tiền, yêu cầu chuyển tiền xác minh vào tài khoản tạm giữ và đọc mã OTP."
    stub_router = StubRouter(
        {
            "final_label": "SCAM-RISK",
            "final_confidence": 0.94,
            "escalated": True,
            "explanation": "Giả danh cơ quan công an yêu cầu chuyển tiền xác minh và mã OTP.",
            "scam_type": "Giả mạo cơ quan công an",
            "routing_path": "TIER2_COUNCIL",
        }
    )
    monkeypatch.setattr(gateway, "get_transcriber", lambda: StubTranscriber(scam_text))
    monkeypatch.setattr(gateway, "get_router", lambda: stub_router)

    client = TestClient(gateway.app)
    resp = client.post(
        "/api/voice/analyze-recording",
        content=b"FAKE_M4A_BYTES",
        headers={"X-Filename": "call_0782513469.m4a", "X-Call-Number": "0782513469", "X-Duration-Sec": "24"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["verdict"] == "SCAM_RISK"
    assert body["tier_executed"] == 2
    assert body["transcript"] == scam_text
    assert "công an" in body["evidence"]
    assert "mã otp" in body["evidence"]
    assert stub_router.last_message == scam_text


def test_analyze_recording_benign_call_avoids_tier1_sms_false_positive(monkeypatch):
    benign_text = "Alo anh ơi khoảng ba giờ chiều em giao đơn sách tới cổng chung cư nhé."
    stub_router = StubRouter(
        {
            "final_label": "SCAM-RISK",
            "final_confidence": 0.91,
            "escalated": False,
            "explanation": "SMS model false positive",
            "scam_type": "Unknown",
            "routing_path": "TIER1_DIRECT",
        }
    )
    monkeypatch.setattr(gateway, "get_transcriber", lambda: StubTranscriber(benign_text))
    monkeypatch.setattr(gateway, "get_router", lambda: stub_router)

    client = TestClient(gateway.app)
    resp = client.post(
        "/api/voice/analyze-recording",
        content=b"FAKE_M4A_BYTES",
        headers={"X-Filename": "delivery.m4a", "X-Call-Number": "0912345678", "X-Duration-Sec": "15"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["verdict"] == "LOW_RISK"
    assert body["evidence"] == []


def test_analyze_recording_preserves_ab_dialogue_and_strips_labels_for_classifier(monkeypatch):
    dialogue = (
        "A: Alo, anh có phải chủ tài khoản không? Tôi là cán bộ công an điều tra.\n"
        "B: Có chuyện gì vậy anh?\n"
        "A: Yêu cầu anh chuyển khoản xác minh và đọc mã OTP ngay."
    )
    stub_router = StubRouter(
        {
            "final_label": "SCAM-RISK",
            "final_confidence": 0.96,
            "escalated": True,
            "explanation": "Giả danh công an yêu cầu chuyển khoản và đọc OTP.",
            "scam_type": "Giả mạo công an",
            "routing_path": "TIER2_COUNCIL",
        }
    )
    monkeypatch.setattr(gateway, "get_transcriber", lambda: StubTranscriber(dialogue))
    monkeypatch.setattr(gateway, "get_router", lambda: stub_router)

    client = TestClient(gateway.app)
    resp = client.post(
        "/api/voice/analyze-recording",
        content=b"FAKE_M4A_BYTES",
        headers={"X-Filename": "ab_call.m4a", "X-Call-Number": "0947979716", "X-Duration-Sec": "19"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["transcript"] == dialogue
    assert "A:" not in stub_router.last_message
    assert "B:" not in stub_router.last_message
    assert body["verdict"] == "SCAM_RISK"
    assert "công an" in body["evidence"]
    assert "mã otp" in body["evidence"]
