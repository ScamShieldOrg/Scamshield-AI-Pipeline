from proto_voice.rolling_analyzer import RollingVoiceAnalyzer


class StubTier1:
    def __init__(self, prob: float = 0.1, label: str = "HAM"):
        self.prob = prob
        self.label = label

    def predict(self, text: str) -> dict:
        return {
            "label": self.label,
            "calibrated_scam_prob": self.prob,
            "matched_cues": [],
        }


def test_rolling_window_evicts_segments_older_than_60s():
    analyzer = RollingVoiceAnalyzer(tier1_classifier=StubTier1(0.05, "HAM"), window_seconds=60.0)
    analyzer.add_segment("Cau noi luc 0 giay", timestamp_s=0.0)
    analyzer.add_segment("Cau noi luc 70 giay", timestamp_s=70.0)
    window = analyzer.current_window_text(now_s=70.0)
    assert "luc 0 giay" not in window
    assert "luc 70 giay" in window


def test_tier2_not_called_repeatedly_after_scam_alert():
    calls = {"n": 0}

    def fake_tier2(_text: str) -> dict:
        calls["n"] += 1
        return {"is_scam": True, "confidence": 0.95, "explanation": "Xac nhan lua dao"}

    analyzer = RollingVoiceAnalyzer(
        tier1_classifier=StubTier1(0.50, "HAM"),
        tier2_verifier=fake_tier2,
        poll_interval_seconds=3.0,
    )
    analyzer.add_segment("Anh vui long doc ma OTP de xac minh", timestamp_s=1.0)
    first = analyzer.evaluate_window(now_s=1.0)
    assert first is not None
    assert first.verdict == "SCAM_RISK"
    assert first.tier_executed == 2
    assert calls["n"] == 1

    analyzer.add_segment("Them mot cau tiep theo", timestamp_s=5.0)
    _second = analyzer.evaluate_window(now_s=5.0)
    assert calls["n"] == 1


def test_benign_dialogue_stays_low_risk():
    analyzer = RollingVoiceAnalyzer(tier1_classifier=StubTier1(0.08, "HAM"))
    analyzer.add_segment("Chieu nay 3h em giao hang toi cong chung cu nhe", timestamp_s=2.0)
    decision = analyzer.evaluate_window(now_s=2.0)
    assert decision is not None
    assert decision.verdict == "LOW_RISK"
    assert decision.tier_executed == 1
