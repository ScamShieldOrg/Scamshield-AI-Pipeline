# Prototype P3 Audio Samples

- Format: WAV, PCM 16-bit signed little-endian, 16 kHz, mono (640 bytes per 20 ms frame).
- `simulate_call_stream.py` automatically generates synthetic 16 kHz mono `.wav` fixtures (`scam_police_call.wav`, `normal_delivery_call.wav`) if not present.
- Run:
  1. `uvicorn proto_voice.gateway:app --host 0.0.0.0 --port 8090`
  2. `python proto_voice/simulate_call_stream.py`
