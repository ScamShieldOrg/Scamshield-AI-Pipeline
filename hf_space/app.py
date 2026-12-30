"""Hugging Face Spaces (Gradio SDK + ZeroGPU Free) entrypoint for ScamShield-VN AI Pipeline."""

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# Disable Gradio's Node SSR server so it does not bind port 7860 before Uvicorn.
os.environ["GRADIO_SSR_MODE"] = "false"

import gradio as gr
import uvicorn
from fastapi.responses import RedirectResponse

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

logger = logging.getLogger("ScamShield.HFSpace")


def _resolve_models_repo_id() -> Optional[str]:
    explicit = os.getenv("HF_MODELS_REPO_ID", "").strip()
    if explicit:
        return explicit
    author = os.getenv("SPACE_AUTHOR_NAME", "").strip()
    if not author:
        space_id = os.getenv("SPACE_ID", "").strip()
        if "/" in space_id:
            author = space_id.split("/", 1)[0].strip()
    return f"{author}/scamshield-models" if author else None


def _ensure_models_downloaded() -> None:
    """Download ONNX model assets from a HF Model repo into the Space's 50 GB local disk."""
    bge_path = ROOT_DIR / "models" / "bge_m3_onnx_int8" / "bge_m3_int8.onnx"
    v4_path = ROOT_DIR / "models" / "tier1_v4" / "visobert_tier1_int8.onnx"
    if bge_path.is_file() and v4_path.is_file():
        return

    models_repo_id = _resolve_models_repo_id()
    if not models_repo_id:
        logger.warning("HF_MODELS_REPO_ID is not set and local ONNX models are missing.")
        return

    from huggingface_hub import snapshot_download

    token = os.getenv("HF_TOKEN") or None
    logger.info("Downloading ONNX model assets from HF Model repo: %s", models_repo_id)
    snapshot_download(
        repo_id=models_repo_id,
        repo_type="model",
        local_dir=str(ROOT_DIR),
        token=token,
    )
    logger.info("ONNX model assets downloaded into %s", ROOT_DIR)


_ensure_models_downloaded()

try:
    import spaces
except ImportError:
    class _SpacesFallback:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            if fn is None:
                return lambda f: f
            return fn

    spaces = _SpacesFallback()

import api.app as api_module
from api.app import app as fastapi_app, health_check


@spaces.GPU(duration=15)
def _zerogpu_probe() -> str:
    """Minimal ZeroGPU hook so HF Spaces recognizes the hardware tier without using GPU on ONNX CPU API calls."""
    return "ZeroGPU hook registered (API inference runs on ONNX CPU)."


def _get_health_status() -> Dict[str, Any]:
    res = health_check()
    return res.model_dump() if hasattr(res, "model_dump") else dict(res)


MAX_QUICK_TEST_CHARS = 10_000


def _quick_tier1_test(text: str) -> Dict[str, Any]:
    cleaned = (text or "").strip()
    if not cleaned:
        return {"error": "Please enter a Vietnamese SMS or URL to test."}
    if len(cleaned) > MAX_QUICK_TEST_CHARS:
        return {
            "error": f"Input exceeds maximum length of {MAX_QUICK_TEST_CHARS} characters (got {len(cleaned)}).",
        }
    router = api_module.router_instance
    if router is None or getattr(router, "tier1_classifier", None) is None:
        return {
            "status": "initializing",
            "message": "AI Pipeline Engine is still starting up. Refresh status or retry in a few seconds.",
        }
    return router.tier1_classifier.predict(cleaned)


def _build_gradio_ui() -> gr.Blocks:
    with gr.Blocks(title="ScamShield-VN AI Pipeline") as demo:
        gr.Markdown(
            "# ScamShield-VN AI Pipeline\n"
            "2-Tier Cascaded Scam Detection API (Tier-1 ViSoBERT ONNX INT8 + Tier-2 Forensic Council + pgvector RAG).\n\n"
            "- **Health:** `GET /health`\n"
            "- **API Docs:** `GET /docs`\n"
            "- **Full Scan (Bearer auth):** `POST /api/v1/scan`\n"
            "- **Direct ViSoBERT (Bearer auth):** `POST /api/v1/visobert/predict`"
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Service Health")
                health_btn = gr.Button("Check /health", variant="secondary")
                health_out = gr.JSON(label="Health Status")
                health_btn.click(fn=_get_health_status, inputs=[], outputs=health_out)

            with gr.Column(scale=2):
                gr.Markdown("### Quick Tier-1 ONNX Test (CPU)")
                sample_input = gr.Textbox(
                    label="Message or URL",
                    placeholder="Ví dụ: Tai khoan ngan hang cua ban sap bi khoa, truy cap http://vcb-verify.xyz de xac minh OTP ngay.",
                    lines=3,
                )
                test_btn = gr.Button("Run Tier-1 ViSoBERT Test", variant="primary")
                test_out = gr.JSON(label="Tier-1 ONNX Output")
                test_btn.click(fn=_quick_tier1_test, inputs=[sample_input], outputs=test_out)

    return demo


def _ensure_root_redirect() -> None:
    existing_paths = {getattr(route, "path", None) for route in fastapi_app.routes}
    if "/" not in existing_paths:
        @fastapi_app.get("/", include_in_schema=False)
        def _redirect_root_to_ui():
            return RedirectResponse(url="/ui")


_ensure_root_redirect()
demo = _build_gradio_ui()
mounted_app = gr.mount_gradio_app(fastapi_app, demo, path="/ui")


if __name__ == "__main__":
    port = int(os.getenv("GRADIO_SERVER_PORT") or os.getenv("PORT") or "7860")
    logger.info("Starting ScamShield Uvicorn server on 0.0.0.0:%d", port)
    uvicorn.run(mounted_app, host="0.0.0.0", port=port)
