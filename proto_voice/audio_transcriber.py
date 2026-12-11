"""
Post-call audio transcription adapter for Prototype R1.
Normalizes phone call recordings (.amr/.3gp/.m4a/.aac/.wav/.mp3/.ogg) and transcribes
Vietnamese speech via Gemini multimodal REST API (with optional OpenAI Whisper fallback).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Optional, Sequence

from dotenv import load_dotenv
import httpx

load_dotenv()

MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB

MIME_BY_EXT = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}

NEEDS_TRANSCODE_EXT = {".amr", ".3gp", ".3gpp", ".awb", ".qcp", ".wma"}

DEFAULT_GEMINI_STT_MODELS: Sequence[str] = (
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
)

TRANSCRIBE_PROMPT = (
    "Chuyển chính xác toàn bộ lời nói trong đoạn ghi âm cuộc gọi này thành văn bản tiếng Việt có dấu. "
    "Trình bày hội thoại theo từng lượt nói với định dạng chính xác ở đầu mỗi dòng là 'A: ...' và 'B: ...', "
    "trong đó A là người nói trước và B là người đối thoại còn lại. "
    "Mỗi lượt nói viết trên một dòng riêng. "
    "Nếu đoạn ghi âm chỉ nghe rõ một người nói thì chỉ dùng nhãn 'A:', tuyệt đối không tự bịa lời của 'B:'. "
    "Không giải thích, không nhận xét, không thêm tiêu đề, dấu ngoặc kép bao ngoài hay markdown. "
    "Nếu đoạn ghi âm hoàn toàn im lặng hoặc không có lời nói rõ ràng, trả về đúng chuỗi rỗng."
)


@dataclass(frozen=True)
class TranscriptionResult:
    transcript: str
    provider: str
    model: str
    mime_type: str
    latency_ms: float


class AudioTranscriber:
    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        gemini_models: Optional[Sequence[str]] = None,
        timeout_seconds: float = 45.0,
    ) -> None:
        self.gemini_api_key = (gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.openai_api_key = (openai_api_key if openai_api_key is not None else os.getenv("OPENAI_API_KEY", "")).strip()
        self.gemini_models = tuple(gemini_models or DEFAULT_GEMINI_STT_MODELS)
        self.timeout_seconds = timeout_seconds

    def normalize_audio(self, audio_bytes: bytes, filename: str) -> tuple[bytes, str, str]:
        ext = Path(filename or "recording.m4a").suffix.lower()
        if ext in MIME_BY_EXT:
            return audio_bytes, MIME_BY_EXT[ext], filename or f"recording{ext}"

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin and (ext in NEEDS_TRANSCODE_EXT or ext == ""):
            with tempfile.TemporaryDirectory() as tmp:
                in_path = Path(tmp) / f"input{ext or '.bin'}"
                out_path = Path(tmp) / "normalized.wav"
                in_path.write_bytes(audio_bytes)
                proc = subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-i",
                        str(in_path),
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        str(out_path),
                    ],
                    capture_output=True,
                    timeout=20,
                    check=False,
                )
                if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 44:
                    return out_path.read_bytes(), "audio/wav", "normalized.wav"

        return audio_bytes, "audio/mp4", filename or "recording.m4a"

    def transcribe(self, audio_bytes: bytes, filename: str = "recording.m4a") -> TranscriptionResult:
        if not audio_bytes:
            raise ValueError("Audio payload is empty")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise ValueError(f"Audio payload exceeds limit ({MAX_AUDIO_BYTES} bytes)")

        t0 = time.perf_counter()
        normalized_bytes, mime_type, normalized_name = self.normalize_audio(audio_bytes, filename)
        errors: list[str] = []

        if self.gemini_api_key:
            for model in self.gemini_models:
                try:
                    text = self._transcribe_gemini(normalized_bytes, mime_type, model)
                    return TranscriptionResult(
                        transcript=text,
                        provider="gemini",
                        model=model,
                        mime_type=mime_type,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                except Exception as exc:
                    errors.append(f"gemini({model}): {exc}")

        if self.openai_api_key:
            try:
                text = self._transcribe_openai(normalized_bytes, mime_type, normalized_name)
                return TranscriptionResult(
                    transcript=text,
                    provider="openai",
                    model="whisper-1",
                    mime_type=mime_type,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            except Exception as exc:
                errors.append(f"openai(whisper-1): {exc}")

        raise RuntimeError("All STT providers failed: " + "; ".join(errors or ["no API key configured"]))

    def _transcribe_gemini(self, audio_bytes: bytes, mime_type: str, model: str) -> str:
        encoded = base64.b64encode(audio_bytes).decode("ascii")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": TRANSCRIBE_PROMPT},
                        {"inline_data": {"mime_type": mime_type, "data": encoded}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
            },
        }
        resp = httpx.post(
            url,
            params={"key": self.gemini_api_key},
            json=payload,
            timeout=self.timeout_seconds,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "\n".join(str(p.get("text", "")).strip() for p in parts if p.get("text")).strip()
        if text.startswith("```"):
            lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
            text = "\n".join(lines).strip()
        return text

    def _transcribe_openai(self, audio_bytes: bytes, mime_type: str, filename: str) -> str:
        url = "https://api.openai.com/v1/audio/transcriptions"
        resp = httpx.post(
            url,
            headers={"Authorization": f"Bearer {self.openai_api_key}"},
            data={"model": "whisper-1", "language": "vi"},
            files={"file": (filename, audio_bytes, mime_type)},
            timeout=self.timeout_seconds,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
        return str(resp.json().get("text", "")).strip()
