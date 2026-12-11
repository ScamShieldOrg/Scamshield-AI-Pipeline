"""
Prototype P3: FastAPI WebSocket Voice Gateway.
Receives 20ms PCM16 audio frames (or streaming transcript events), maintains a 60s
rolling transcript window, runs Tier-1 ViSoBERT every 3s, and pushes JSON alerts.
"""

from __future__ import annotations

import json
import math
import re
import struct
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect

from pipeline.local_classifier import LocalPhoBERTClassifier
from pipeline.two_tier_router import TwoTierRouter
from proto_voice.audio_transcriber import AudioTranscriber, MAX_AUDIO_BYTES
from proto_voice.rolling_analyzer import RollingVoiceAnalyzer, extract_voice_evidence

app = FastAPI(title="ScamShield Voice Gateway (Proto P3 + R1 Post-Call)")

_SHARED_TIER1: Optional[LocalPhoBERTClassifier] = None
_SHARED_ROUTER: Optional[TwoTierRouter] = None
_SHARED_TRANSCRIBER: Optional[AudioTranscriber] = None


def get_tier1() -> LocalPhoBERTClassifier:
    global _SHARED_TIER1
    if _SHARED_TIER1 is None:
        _SHARED_TIER1 = LocalPhoBERTClassifier()
    return _SHARED_TIER1


def get_router() -> TwoTierRouter:
    global _SHARED_ROUTER
    if _SHARED_ROUTER is None:
        _SHARED_ROUTER = TwoTierRouter(use_council=True)
    return _SHARED_ROUTER


def get_transcriber() -> AudioTranscriber:
    global _SHARED_TRANSCRIBER
    if _SHARED_TRANSCRIBER is None:
        _SHARED_TRANSCRIBER = AudioTranscriber()
    return _SHARED_TRANSCRIBER


def _pcm16_rms(chunk: bytes) -> float:
    count = len(chunk) // 2
    if count == 0:
        return 0.0
    samples = struct.unpack(f"<{count}h", chunk[: count * 2])
    return math.sqrt(sum(s * s for s in samples) / count)


@app.get("/health")
def health() -> Dict[str, Any]:
    clf = get_tier1()
    transcriber = get_transcriber()
    return {
        "status": "ok",
        "service": "voice-gateway-proto-p3-r1",
        "tier1_ready": getattr(clf, "onnx_session", None) is not None,
        "stt_ready": bool(transcriber.gemini_api_key or transcriber.openai_api_key),
        "engine": "LocalPhoBERTClassifier (ViSoBERT ONNX INT8) + TwoTierRouter",
    }


_SPEAKER_PREFIX_RE = re.compile(r"(?m)^\s*(?:Người\s+)?[AB]\s*:\s*")


def _strip_speaker_labels(transcript: str) -> str:
    cleaned_lines = [
        _SPEAKER_PREFIX_RE.sub("", line).strip()
        for line in transcript.splitlines()
        if line.strip()
    ]
    return "\n".join(line for line in cleaned_lines if line)


def _map_router_verdict(router_result: Dict[str, Any], transcript: str) -> Dict[str, Any]:
    raw_label = str(router_result.get("final_label", "UNKNOWN")).upper()
    escalated = bool(router_result.get("escalated", False))
    confidence = float(router_result.get("final_confidence", 0.0) or 0.0)
    evidence = extract_voice_evidence(transcript)

    if raw_label in {"SCAM", "SCAM-RISK", "SCAM_RISK"}:
        # Guard against SMS-trained Tier-1 false positives on benign phone calls when Tier-2 did not run
        if not escalated and len(evidence) == 0:
            verdict = "LOW_RISK"
            summary = "Hội thoại không chứa dấu hiệu lừa đảo đặc trưng qua điện thoại."
            risk_score = round(min(35.0, confidence * 35.0), 1)
        else:
            verdict = "SCAM_RISK"
            summary = str(router_result.get("explanation") or "Phát hiện dấu hiệu lừa đảo trong cuộc gọi.")
            risk_score = round(max(confidence * 100.0, 80.0), 1)
    elif raw_label in {"HAM", "SAFE", "LOW_RISK", "LEGIT"}:
        if len(evidence) >= 2:
            verdict = "SCAM_RISK"
            summary = "Phát hiện nhiều dấu hiệu kịch bản lừa đảo trong lời thoại cuộc gọi."
            risk_score = 86.0
        else:
            verdict = "LOW_RISK"
            summary = str(router_result.get("explanation") or "Chưa phát hiện dấu hiệu lừa đảo trong cuộc gọi.")
            risk_score = round((1.0 - confidence) * 30.0, 1)
    else:
        verdict = "UNKNOWN"
        summary = str(router_result.get("explanation") or "Chưa đủ bằng chứng để kết luận cuộc gọi.")
        risk_score = 50.0

    tier_executed = 2 if escalated else 1
    scam_type = (
        "Không phải lừa đảo"
        if verdict == "LOW_RISK"
        else str(router_result.get("scam_type") or ("Lừa đảo qua điện thoại" if verdict == "SCAM_RISK" else "Chưa phân loại"))
    )
    return {
        "verdict": verdict,
        "risk_score": risk_score,
        "tier_executed": tier_executed,
        "scam_type": scam_type,
        "summary": summary,
        "evidence": evidence,
        "routing_path": str(router_result.get("routing_path") or ""),
    }


@app.post("/api/voice/analyze-recording")
async def analyze_recording(request: Request) -> Dict[str, Any]:
    audio_bytes = await request.body()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio recording payload")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio recording exceeds 15 MB limit")

    filename = request.headers.get("X-Filename", "recording.m4a").strip() or "recording.m4a"
    call_number = request.headers.get("X-Call-Number", "Unknown").strip() or "Unknown"
    try:
        duration_sec = int(float(request.headers.get("X-Duration-Sec", "0")))
    except ValueError:
        duration_sec = 0
    force_tier2 = request.headers.get("X-Force-Tier2", "false").strip().lower() == "true"

    transcriber = get_transcriber()
    try:
        stt = transcriber.transcribe(audio_bytes, filename=filename)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"STT failed: {exc}") from exc

    transcript = stt.transcript.strip()
    if not transcript:
        return {
            "status": "ok",
            "call_number": call_number,
            "filename": filename,
            "duration_sec": duration_sec,
            "transcript": "",
            "stt_provider": stt.provider,
            "stt_model": stt.model,
            "verdict": "UNKNOWN",
            "risk_score": 0.0,
            "tier_executed": 0,
            "scam_type": "Không có lời thoại",
            "summary": "Không nhận diện được lời nói tiếng Việt trong file ghi âm.",
            "evidence": [],
            "stt_latency_ms": stt.latency_ms,
            "ai_latency_ms": 0.0,
        }

    t_ai = time.perf_counter()
    router = get_router()
    classifier_text = _strip_speaker_labels(transcript) or transcript
    try:
        router_result = router.classify(classifier_text, force_tier2=force_tier2, check_type="SMS")
    except Exception as exc:
        # Graceful degradation to Tier-1 local ViSoBERT if Tier-2 fails
        t1 = get_tier1().predict(classifier_text)
        router_result = {
            "final_label": t1.get("label", "UNKNOWN"),
            "final_confidence": t1.get("confidence", 0.5),
            "escalated": False,
            "explanation": f"Phân tích dự phòng Tầng 1 (Tầng 2 tạm lỗi: {exc}).",
            "scam_type": "Chưa phân loại",
            "routing_path": "TIER1_FALLBACK",
        }
    ai_latency_ms = round((time.perf_counter() - t_ai) * 1000.0, 2)
    mapped = _map_router_verdict(router_result, transcript)

    return {
        "status": "ok",
        "call_number": call_number,
        "filename": filename,
        "duration_sec": duration_sec,
        "transcript": transcript,
        "stt_provider": stt.provider,
        "stt_model": stt.model,
        **mapped,
        "stt_latency_ms": stt.latency_ms,
        "ai_latency_ms": ai_latency_ms,
    }


@app.websocket("/ws/voice-stream")
async def voice_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    call_id = f"call-{int(time.time() * 1000)}"
    poll_interval_s = 3.0
    analyzer = RollingVoiceAnalyzer(
        tier1_classifier=get_tier1(),
        window_seconds=60.0,
        poll_interval_seconds=poll_interval_s,
    )
    frame_count = 0
    stream_seconds = 0.0
    speech_frames = 0

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                chunk: bytes = message["bytes"]
                frame_count += 1
                # 16kHz * 2 bytes/sample = 32,000 bytes/sec -> 640 bytes = 20ms
                chunk_duration_s = max(0.02, len(chunk) / 32000.0)
                stream_seconds += chunk_duration_s
                rms = _pcm16_rms(chunk)
                if rms > 250:
                    speech_frames += 1

                decision = analyzer.evaluate_window(stream_seconds)
                if decision is not None:
                    await websocket.send_json(
                        {
                            "type": "verdict",
                            "call_id": call_id,
                            "stream_s": round(stream_seconds, 2),
                            "frames_received": frame_count,
                            "speech_frames": speech_frames,
                            "verdict": decision.verdict,
                            "scam_prob": decision.scam_prob,
                            "tier_executed": decision.tier_executed,
                            "tier1_latency_ms": decision.tier1_latency_ms,
                            "reason": decision.reason,
                            "evidence": decision.evidence,
                            "transcript_window": decision.transcript_window,
                            "server_ts_ms": int(time.time() * 1000),
                        }
                    )
                continue

            text_payload = message.get("text")
            if not text_payload:
                continue
            event = json.loads(text_payload)
            event_type = event.get("type")

            if event_type == "start":
                call_id = str(event.get("call_id") or call_id)
                poll_interval_s = float(event.get("poll_interval_s", 3.0))
                analyzer = RollingVoiceAnalyzer(
                    tier1_classifier=get_tier1(),
                    window_seconds=60.0,
                    poll_interval_seconds=poll_interval_s,
                )
                frame_count = 0
                stream_seconds = 0.0
                speech_frames = 0
                await websocket.send_json(
                    {
                        "type": "ready",
                        "call_id": call_id,
                        "poll_interval_s": poll_interval_s,
                        "server_ts_ms": int(time.time() * 1000),
                    }
                )
            elif event_type == "transcript":
                seg_text = str(event.get("text", "")).strip()
                ts_s = float(event.get("ts_s", stream_seconds))
                force_eval = bool(event.get("force_eval", False))
                analyzer.add_segment(seg_text, ts_s)
                decision = analyzer.evaluate_window(ts_s, force=force_eval)
                if decision is not None:
                    await websocket.send_json(
                        {
                            "type": "verdict",
                            "call_id": call_id,
                            "stream_s": round(ts_s, 2),
                            "frames_received": frame_count,
                            "speech_frames": speech_frames,
                            "verdict": decision.verdict,
                            "scam_prob": decision.scam_prob,
                            "tier_executed": decision.tier_executed,
                            "tier1_latency_ms": decision.tier1_latency_ms,
                            "reason": decision.reason,
                            "evidence": decision.evidence,
                            "transcript_window": decision.transcript_window,
                            "server_ts_ms": int(time.time() * 1000),
                        }
                    )
            elif event_type == "stop":
                decision = analyzer.evaluate_window(stream_seconds, force=True)
                if decision is not None:
                    await websocket.send_json(
                        {
                            "type": "verdict",
                            "call_id": call_id,
                            "stream_s": round(stream_seconds, 2),
                            "frames_received": frame_count,
                            "speech_frames": speech_frames,
                            "verdict": decision.verdict,
                            "scam_prob": decision.scam_prob,
                            "tier_executed": decision.tier_executed,
                            "tier1_latency_ms": decision.tier1_latency_ms,
                            "reason": decision.reason,
                            "evidence": decision.evidence,
                            "transcript_window": decision.transcript_window,
                            "server_ts_ms": int(time.time() * 1000),
                        }
                    )
                await websocket.send_json({"type": "ended", "call_id": call_id})
                break
    except WebSocketDisconnect:
        return
