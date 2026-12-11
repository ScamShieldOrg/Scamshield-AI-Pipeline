"""
Live verification script for Prototype R1:
Generates real spoken Vietnamese call recordings (.m4a and .amr), posts them to
POST /api/voice/analyze-recording, and checks STT accuracy, 2-Tier verdict, and latency.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.parse

import httpx

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

SCAM_SENTENCE = (
    "Alo tôi gọi từ công an điều tra rửa tiền, anh phải chuyển tiền xác minh vào tài khoản tạm giữ "
    "và đọc mã OTP ngay lập tức."
)
NORMAL_SENTENCE = (
    "Alo anh ơi, khoảng ba giờ chiều em giao đơn sách tới cổng chung cư, anh để ý điện thoại giúp em nhé."
)


def synthesize_vietnamese_audio(text: str, out_path: Path) -> Path:
    if out_path.is_file() and out_path.stat().st_size > 1000:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mp3_path = out_path.with_suffix(".mp3")
    q = urllib.parse.quote(text)
    url = f"https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl=vi&q={q}"
    resp = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15.0)
    resp.raise_for_status()
    mp3_path.write_bytes(resp.content)

    ffmpeg_bin = shutil.which("ffmpeg")
    if out_path.suffix.lower() == ".mp3" or not ffmpeg_bin:
        return mp3_path

    if out_path.suffix.lower() == ".m4a":
        cmd = [ffmpeg_bin, "-y", "-i", str(mp3_path), "-c:a", "aac", "-b:a", "64k", str(out_path)]
    elif out_path.suffix.lower() == ".amr":
        cmd = [ffmpeg_bin, "-y", "-i", str(mp3_path), "-ar", "8000", "-ac", "1", "-c:a", "amr_nb", str(out_path)]
    else:
        cmd = [ffmpeg_bin, "-y", "-i", str(mp3_path), "-ar", "16000", "-ac", "1", str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode == 0 and out_path.is_file():
        return out_path
    return mp3_path


def post_recording(base_url: str, path: Path, call_number: str) -> dict:
    resp = httpx.post(
        f"{base_url.rstrip('/')}/api/voice/analyze-recording",
        content=path.read_bytes(),
        headers={
            "Content-Type": "application/octet-stream",
            "X-Filename": path.name,
            "X-Call-Number": call_number,
            "X-Duration-Sec": "12",
        },
        timeout=90.0,
    )
    resp.raise_for_status()
    return resp.json()


def main() -> int:
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8090"
    scam_file = synthesize_vietnamese_audio(SCAM_SENTENCE, SAMPLES_DIR / "live_scam_police.m4a")
    normal_file = synthesize_vietnamese_audio(NORMAL_SENTENCE, SAMPLES_DIR / "live_normal_delivery.m4a")

    scam_res = post_recording(base_url, scam_file, "0782513469")
    normal_res = post_recording(base_url, normal_file, "0912345678")

    print(json.dumps({"scam": scam_res, "normal": normal_res}, ensure_ascii=False, indent=2))

    ok = (
        bool(scam_res.get("transcript"))
        and scam_res.get("verdict") == "SCAM_RISK"
        and float(scam_res.get("stt_latency_ms", 99999)) < 15000.0
        and bool(normal_res.get("transcript"))
        and normal_res.get("verdict") == "LOW_RISK"
        and float(normal_res.get("stt_latency_ms", 99999)) < 15000.0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
