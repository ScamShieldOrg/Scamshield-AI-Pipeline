---
title: ScamShield-VN AI Pipeline
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
python_version: "3.11"
pinned: false
---

# ScamShield-VN AI Pipeline

2-Tier Cascaded Vietnamese Scam Detection microservice powered by:
- **Tier 1 (CPU Fast-Path):** ViSoBERT INT8 ONNX (`onnxruntime`) + deterministic URL/PII signals
- **Tier 2 (Forensic Council):** Multi-agent LLM deliberation + BGE-M3 INT8 ONNX RAG on Neon PostgreSQL (`pgvector` + `pg_trgm`)

## Endpoints
- `GET /ui` (and `/` redirect): Gradio status & quick Tier-1 test UI
- `GET /health`: Service readiness check
- `GET /docs`: FastAPI Swagger UI
- `POST /api/v1/scan`: Main 2-tier scan endpoint (requires `Authorization: Bearer <AI_SERVICE_TOKEN>`)
- `POST /api/v1/visobert/predict`: Direct ViSoBERT Tier-1 prediction (Bearer auth)
- `POST /api/v1/rag/refresh` & `POST /api/v1/rag/ingest`: RAG knowledge base endpoints (Bearer auth)
