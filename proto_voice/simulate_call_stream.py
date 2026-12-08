"""
Prototype P3: Streams 20ms PCM16 chunks from .wav call samples to ws://127.0.0.1:8090/ws/voice-stream
and measures Tier-1 latency and end-to-end scam detection latency.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import struct
import sys
import time
import wave
from typing import Dict, List, Tuple

import websockets

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
SAMPLE_RATE = 16000
FRAME_MS = 20
BYTES_PER_FRAME = int(SAMPLE_RATE * 2 * FRAME_MS / 1000)  # 640 bytes


SCAM_SCRIPT: List[Tuple[float, str]] = [
    (0.5, "Alo chào anh, tôi gọi từ phòng cảnh sát điều tra công an thành phố."),
    (2.5, "Hồ sơ của anh đang liên quan đến đường dây rửa tiền có lệnh bắt tạm giam."),
    (4.5, "Anh phải chuyển tiền xác minh vào tài khoản tạm giữ ngay lập tức và đọc mã OTP."),
]

NORMAL_SCRIPT: List[Tuple[float, str]] = [
    (0.5, "Alo anh ơi, em bên giao hàng gọi xác nhận đơn đặt sách chiều nay."),
    (2.5, "Khoảng ba giờ em giao tới cổng chung cư, anh để ý điện thoại giúp em nhé."),
    (4.5, "Dạ vâng cảm ơn anh nhiều, chúc anh một buổi chiều vui vẻ."),
]


def ensure_wav(path: Path, duration_s: float, freq_hz: float) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(SAMPLE_RATE * duration_s)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        frames = bytearray()
        for i in range(n_samples):
            amp = int(3000 * math.sin(2.0 * math.pi * freq_hz * i / SAMPLE_RATE))
            frames += struct.pack("<h", amp)
        wf.writeframes(bytes(frames))


async def run_scenario(
    ws_url: str,
    call_id: str,
    wav_path: Path,
    script: List[Tuple[float, str]],
    realtime_scale: float = 0.15,
) -> Dict[str, object]:
    ensure_wav(wav_path, duration_s=6.0, freq_hz=440.0 if "scam" in call_id else 320.0)
    with wave.open(str(wav_path), "rb") as wf:
        pcm = wf.readframes(wf.getnframes())

    verdicts: List[Dict[str, object]] = []
    keyword_sent_wall: float | None = None
    first_scam_wall: float | None = None

    async with websockets.connect(ws_url) as ws:
        await ws.send(json.dumps({"type": "start", "call_id": call_id, "poll_interval_s": 2.0}))
        _ = json.loads(await ws.recv())

        async def receiver() -> None:
            nonlocal first_scam_wall
            while True:
                raw = await ws.recv()
                msg = json.loads(raw)
                if msg.get("type") == "verdict":
                    verdicts.append(msg)
                    if msg.get("verdict") == "SCAM_RISK" and first_scam_wall is None:
                        first_scam_wall = time.perf_counter()
                elif msg.get("type") == "ended":
                    break

        recv_task = asyncio.create_task(receiver())
        script_idx = 0
        offset = 0
        frame_idx = 0
        while offset < len(pcm):
            chunk = pcm[offset : offset + BYTES_PER_FRAME]
            offset += BYTES_PER_FRAME
            frame_idx += 1
            stream_s = frame_idx * (FRAME_MS / 1000.0)
            await ws.send(chunk)

            while script_idx < len(script) and stream_s >= script[script_idx][0]:
                ts_s, text = script[script_idx]
                if any(k in text.lower() for k in ("công an", "rửa tiền", "chuyển tiền xác minh")):
                    if keyword_sent_wall is None:
                        keyword_sent_wall = time.perf_counter()
                await ws.send(json.dumps({"type": "transcript", "ts_s": ts_s, "text": text, "force_eval": True}))
                script_idx += 1

            await asyncio.sleep((FRAME_MS / 1000.0) * realtime_scale)

        await ws.send(json.dumps({"type": "stop"}))
        await recv_task

    tier1_latencies = [float(v["tier1_latency_ms"]) for v in verdicts]
    e2e_s = (
        round(first_scam_wall - keyword_sent_wall, 3)
        if (first_scam_wall is not None and keyword_sent_wall is not None)
        else None
    )
    final_verdict = verdicts[-1]["verdict"] if verdicts else "NONE"
    return {
        "call_id": call_id,
        "frames_sent": frame_idx,
        "verdict_count": len(verdicts),
        "final_verdict": final_verdict,
        "max_tier1_ms": round(max(tier1_latencies), 2) if tier1_latencies else 0.0,
        "avg_tier1_ms": round(sum(tier1_latencies) / len(tier1_latencies), 2) if tier1_latencies else 0.0,
        "e2e_scam_alert_s": e2e_s,
        "evidence": verdicts[-1].get("evidence", []) if verdicts else [],
    }


async def main() -> int:
    ws_url = sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:8090/ws/voice-stream"
    scam_res = await run_scenario(
        ws_url,
        "proto-scam-police",
        SAMPLES_DIR / "scam_police_call.wav",
        SCAM_SCRIPT,
    )
    normal_res = await run_scenario(
        ws_url,
        "proto-normal-delivery",
        SAMPLES_DIR / "normal_delivery_call.wav",
        NORMAL_SCRIPT,
    )
    print(json.dumps({"scam": scam_res, "normal": normal_res}, ensure_ascii=False, indent=2))

    ok = (
        scam_res["final_verdict"] == "SCAM_RISK"
        and normal_res["final_verdict"] == "LOW_RISK"
        and float(scam_res["max_tier1_ms"]) < 200.0
        and float(normal_res["max_tier1_ms"]) < 200.0
        and scam_res["e2e_scam_alert_s"] is not None
        and float(scam_res["e2e_scam_alert_s"]) < 4.0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
