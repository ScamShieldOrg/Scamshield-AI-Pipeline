"""
Prototype P3: Rolling 60s transcript window analyzer backed by Tier-1 ViSoBERT ONNX
and optional Tier-2 escalation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, List, Literal, Optional, Sequence

from pipeline.local_classifier import LocalPhoBERTClassifier


@dataclass(frozen=True)
class TranscriptSegment:
    timestamp_s: float
    text: str


@dataclass(frozen=True)
class RollingDecision:
    verdict: Literal["LOW_RISK", "CAUTION", "SCAM_RISK"]
    scam_prob: float
    tier_executed: int
    reason: str
    evidence: List[str] = field(default_factory=list)
    tier1_latency_ms: float = 0.0
    escalated: bool = False
    transcript_window: str = ""


VOICE_SCAM_PHRASES: Sequence[str] = (
    "công an",
    "viện kiểm sát",
    "tòa án",
    "rửa tiền",
    "lệnh bắt",
    "tài khoản tạm giữ",
    "chuyển tiền xác minh",
    "chuyển khoản ngay",
    "đọc mã otp",
    "mã otp",
    "khóa tài khoản",
    "cài app",
    "trúng thưởng",
    "đường link",
)


def extract_voice_evidence(text: str) -> List[str]:
    lower = text.lower()
    return [phrase for phrase in VOICE_SCAM_PHRASES if phrase in lower]


class RollingVoiceAnalyzer:
    """Maintains a 60-second rolling transcript window and polls Tier-1 every 3-5s."""

    def __init__(
        self,
        tier1_classifier: Optional[LocalPhoBERTClassifier] = None,
        tier2_verifier: Optional[Callable[[str], dict]] = None,
        window_seconds: float = 60.0,
        poll_interval_seconds: float = 3.0,
        tier1_scam_threshold: float = 0.72,
        tier1_caution_threshold: float = 0.42,
    ) -> None:
        self.tier1 = tier1_classifier or LocalPhoBERTClassifier()
        self.tier2_verifier = tier2_verifier
        self.window_seconds = window_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.tier1_scam_threshold = tier1_scam_threshold
        self.tier1_caution_threshold = tier1_caution_threshold

        self._segments: List[TranscriptSegment] = []
        self._last_poll_s: Optional[float] = None
        self._dirty: bool = False
        self._alerted: bool = False
        self._tier2_calls: int = 0

    @property
    def tier2_calls(self) -> int:
        return self._tier2_calls

    @property
    def alerted(self) -> bool:
        return self._alerted

    def add_segment(self, text: str, timestamp_s: float) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self._segments.append(TranscriptSegment(timestamp_s=timestamp_s, text=cleaned))
        self._evict_expired(timestamp_s)
        self._dirty = True

    def current_window_text(self, now_s: float) -> str:
        self._evict_expired(now_s)
        return " ".join(seg.text for seg in self._segments)

    def _evict_expired(self, now_s: float) -> None:
        cutoff = now_s - self.window_seconds
        self._segments = [seg for seg in self._segments if seg.timestamp_s >= cutoff]

    def should_poll(self, now_s: float, force: bool = False) -> bool:
        if not self._dirty or not self._segments:
            return False
        if force or self._last_poll_s is None:
            return True
        return (now_s - self._last_poll_s) >= self.poll_interval_seconds

    def evaluate_window(self, now_s: float, force: bool = False) -> Optional[RollingDecision]:
        if not self.should_poll(now_s, force=force):
            return None

        window_text = self.current_window_text(now_s)
        self._last_poll_s = now_s
        self._dirty = False

        t0 = time.perf_counter()
        t1 = self.tier1.predict(window_text)
        t1_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        scam_prob = float(t1.get("calibrated_scam_prob", 0.0))
        t1_label = str(t1.get("label", "HAM")).upper()
        evidence = extract_voice_evidence(window_text)

        # Voice domain calibration: SMS-trained ViSoBERT can over-trigger on benign
        # conversational delivery/confirmation phrases without scam cues.
        high_conf_tier1 = (
            len(evidence) >= 2
            or (len(evidence) >= 1 and (t1_label in {"SCAM", "SCAM-RISK"} or scam_prob >= self.tier1_scam_threshold))
        )
        if high_conf_tier1:
            self._alerted = True
            return RollingDecision(
                verdict="SCAM_RISK",
                scam_prob=round(max(scam_prob, 0.85 if len(evidence) >= 2 else scam_prob), 4),
                tier_executed=1,
                reason="Phát hiện kịch bản lừa đảo trong hội thoại (Tier-1 ViSoBERT + dấu hiệu thoại).",
                evidence=evidence or list(t1.get("matched_cues", [])),
                tier1_latency_ms=t1_ms,
                escalated=False,
                transcript_window=window_text,
            )

        # Ambiguous zone -> escalate to Tier-2 at most once per call
        ambiguous_voice = (len(evidence) == 1) or (scam_prob >= self.tier1_caution_threshold and self.tier2_verifier is not None)
        if ambiguous_voice and not self._alerted:
            if self.tier2_verifier is not None and self._tier2_calls == 0:
                self._tier2_calls += 1
                t2 = self.tier2_verifier(window_text)
                t2_is_scam = bool(t2.get("is_scam", False))
                t2_verdict: Literal["LOW_RISK", "CAUTION", "SCAM_RISK"] = (
                    "SCAM_RISK" if t2_is_scam else "LOW_RISK"
                )
                if t2_is_scam:
                    self._alerted = True
                return RollingDecision(
                    verdict=t2_verdict,
                    scam_prob=round(float(t2.get("confidence", scam_prob)), 4),
                    tier_executed=2,
                    reason=str(t2.get("explanation", "Đã xác minh qua Tier-2 Council.")),
                    evidence=evidence,
                    tier1_latency_ms=t1_ms,
                    escalated=True,
                    transcript_window=window_text,
                )
            return RollingDecision(
                verdict="CAUTION",
                scam_prob=round(scam_prob, 4),
                tier_executed=1,
                reason="Xuất hiện tín hiệu nghi ngờ, tiếp tục theo dõi hội thoại.",
                evidence=evidence,
                tier1_latency_ms=t1_ms,
                escalated=False,
                transcript_window=window_text,
            )

        return RollingDecision(
            verdict="LOW_RISK",
            scam_prob=round(scam_prob, 4),
            tier_executed=1,
            reason="Hội thoại hiện chưa có dấu hiệu lừa đảo.",
            evidence=[],
            tier1_latency_ms=t1_ms,
            escalated=False,
            transcript_window=window_text,
        )
