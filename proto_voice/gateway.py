"""
Prototype P3: FastAPI WebSocket Voice Gateway.
Receives 20ms PCM16 audio frames (or streaming transcript events), maintains a 60s
rolling transcript window, runs Tier-1 ViSoBERT every 3s, and pushes JSON alerts.
"""

from __future__ import annotations

import json
import math
import struct
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from pipeline.local_classifier import LocalPhoBERTClassifier
from proto_voice.rolling_analyzer import RollingVoiceAnalyzer

app = FastAPI(title="ScamShield Voice Real-Time Gateway (Proto P3)")

_SHARED_TIER1: Optional[LocalPhoBERTClassifier] = None


def get_tier1() -> LocalPhoBERTClassifier:
    global _SHARED_TIER1
    if _SHARED_TIER1 is None:
        _SHARED_TIER1 = LocalPhoBERTClassifier()
    return _SHARED_TIER1


def _pcm16_rms(chunk: bytes) -> float:
    count = len(chunk) // 2
    if count == 0:
        return 0.0
    samples = struct.unpack(f"<{count}h", chunk[: count * 2])
    return math.sqrt(sum(s * s for s in samples) / count)


@app.get("/health")
def health() -> Dict[str, Any]:
    clf = get_tier1()
    return {
        "status": "ok",
        "service": "voice-realtime-gateway-proto-p3",
        "tier1_ready": getattr(clf, "onnx_session", None) is not None,
        "engine": "LocalPhoBERTClassifier (ViSoBERT ONNX INT8)",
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
