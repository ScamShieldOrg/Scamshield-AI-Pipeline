#!/usr/bin/env python3
"""Stage and upload ScamShield-VN AI Pipeline to Hugging Face Spaces + Model Hub.

Separates heavy ONNX weights into a HF Model repo (no 1 GB Space cap) and keeps
the Space repo lightweight (~1 MB of Python code + configs).
"""

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

CODE_DIRS = [
    "api",
    "pipeline",
    "config",
    "db/migrations",
    "data/rag/approved_cases",
]

CODE_FILES = [
    "scripts/update_phishtank.py",
    "scripts/__init__.py",
    "models/config.json",
    "models/scamshield_config.json",
]

CODE_GLOBS = [
    "models/tokenizer*.json",
]

MODEL_DIRS = [
    "models/tier1_v4",
    "models/bge_m3_onnx_int8",
]

SPACE_ROOT_OVERRIDES = {
    "hf_space/app.py": "app.py",
    "hf_space/requirements.txt": "requirements.txt",
    "hf_space/README.md": "README.md",
}

EXCLUDED_DIR_NAMES = {
    ".git",
    ".venv",
    "tests",
    "results",
    "tools",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".neon",
}

EXCLUDED_FILE_NAMES = {
    ".env",
    ".DS_Store",
}

EXCLUDED_REL_PATHS = {
    "config/.gemini_models_cache.json",
}

EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
}

EXCLUDED_PATH_PREFIXES = (
    "data/raw/",
    "models/visobert_finetuned/",
)


def _is_env_secret_file(filename: str) -> bool:
    return filename == ".env" or (filename.startswith(".env.") and filename != ".env.example")


def _is_excluded(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    if any(part in EXCLUDED_DIR_NAMES for part in parts):
        return True
    if rel_posix in EXCLUDED_REL_PATHS:
        return True
    filename = parts[-1]
    if filename in EXCLUDED_FILE_NAMES or _is_env_secret_file(filename):
        return True
    if any(rel_posix.endswith(suffix) for suffix in EXCLUDED_SUFFIXES):
        return True
    if any(rel_posix.startswith(prefix) for prefix in EXCLUDED_PATH_PREFIXES):
        return True
    return False


def _collect_dirs(repo_root: Path, rel_dirs: List[str]) -> dict[str, Path]:
    staged: dict[str, Path] = {}
    for rel_dir in rel_dirs:
        src_dir = repo_root / rel_dir
        if not src_dir.is_dir():
            continue
        for src_file in src_dir.rglob("*"):
            if not src_file.is_file():
                continue
            rel_posix = src_file.relative_to(repo_root).as_posix()
            if _is_excluded(rel_posix):
                continue
            staged[rel_posix] = src_file
    return staged


def collect_code_manifest(repo_root: Path = REPO_ROOT) -> List[Tuple[Path, str]]:
    """Lightweight code/config manifest for the HF Space repo (stays well under 1 GB cap)."""
    staged = _collect_dirs(repo_root, CODE_DIRS)

    for rel_file in CODE_FILES:
        src_file = repo_root / rel_file
        if src_file.is_file() and not _is_excluded(rel_file):
            staged[rel_file] = src_file

    for pattern in CODE_GLOBS:
        for src_file in repo_root.glob(pattern):
            if not src_file.is_file():
                continue
            rel_posix = src_file.relative_to(repo_root).as_posix()
            if not _is_excluded(rel_posix):
                staged[rel_posix] = src_file

    for src_rel, dest_rel in SPACE_ROOT_OVERRIDES.items():
        src_file = repo_root / src_rel
        if not src_file.is_file():
            raise FileNotFoundError(f"Required Space file missing: {src_file}")
        staged[dest_rel] = src_file

    return [(staged[dest], dest) for dest in sorted(staged.keys())]


def collect_model_manifest(repo_root: Path = REPO_ROOT) -> List[Tuple[Path, str]]:
    """ONNX model asset manifest for the HF Model repo (no 1 GB Space cap)."""
    staged = _collect_dirs(repo_root, MODEL_DIRS)
    return [(staged[dest], dest) for dest in sorted(staged.keys())]


def verify_manifests(
    code_manifest: List[Tuple[Path, str]],
    model_manifest: List[Tuple[Path, str]],
    *,
    skip_models: bool = False,
) -> dict:
    code_paths = {dest for _, dest in code_manifest}
    model_paths = {dest for _, dest in model_manifest}
    all_paths = code_paths | model_paths
    all_basenames = {Path(dest).name for dest in all_paths}

    code_bytes = sum(src.stat().st_size for src, _ in code_manifest)
    model_bytes = sum(src.stat().st_size for src, _ in model_manifest)

    has_space_root = {"app.py", "requirements.txt", "README.md"}.issubset(code_paths)
    space_has_onnx = any(dest.endswith(".onnx") for dest in code_paths)
    has_bge_int8 = True if skip_models else ("models/bge_m3_onnx_int8/bge_m3_int8.onnx" in model_paths)
    has_visobert_v4_int8 = True if skip_models else ("models/tier1_v4/visobert_tier1_int8.onnx" in model_paths)
    has_legacy_visobert = any(dest.startswith("visobert_5runs_release/") for dest in all_paths)
    has_fp32_weights = any(
        dest.startswith("models/visobert_finetuned/")
        or Path(dest).name in {"visobert_classifier.onnx", "model.safetensors"}
        for dest in all_paths
    )
    has_env = any(_is_env_secret_file(name) for name in all_basenames)

    return {
        "code_count": len(code_manifest),
        "code_bytes": code_bytes,
        "code_mb": code_bytes / (1024 * 1024),
        "model_count": len(model_manifest),
        "model_bytes": model_bytes,
        "model_mb": model_bytes / (1024 * 1024),
        "skip_models": skip_models,
        "has_space_root": has_space_root,
        "space_has_onnx": space_has_onnx,
        "has_bge_int8": has_bge_int8,
        "has_visobert_v4_int8": has_visobert_v4_int8,
        "has_legacy_visobert": has_legacy_visobert,
        "has_fp32_weights": has_fp32_weights,
        "has_env": has_env,
    }


def _default_models_repo_id(space_repo_id: str) -> str:
    owner = space_repo_id.split("/", 1)[0] if "/" in space_repo_id else space_repo_id
    return f"{owner}/scamshield-models"


def print_summary(
    space_repo_id: str,
    models_repo_id: str,
    code_manifest: List[Tuple[Path, str]],
    model_manifest: List[Tuple[Path, str]],
    checks: dict,
    dry_run: bool,
) -> None:
    mode = "DRY RUN" if dry_run else "DEPLOY"
    skip_models = bool(checks.get("skip_models"))
    print(f"=== Hugging Face Space + Model Hub Staging ({mode}) ===")
    print(f"Target Space      : {space_repo_id} ({checks['code_count']} files, {checks['code_mb']:.2f} MB)")
    if skip_models:
        print(f"Target Model Repo : {models_repo_id} (skipped via --skip-models)")
    else:
        print(f"Target Model Repo : {models_repo_id} ({checks['model_count']} files, {checks['model_mb']:.2f} MB)")
    print("")
    print("Asset & Exclusion Checks:")
    print(f"  [{'OK' if checks['has_space_root'] else 'FAIL'}] Space root files (app.py, requirements.txt, README.md) present")
    print(f"  [{'OK' if not checks['space_has_onnx'] else 'FAIL'}] Space repo has no heavy .onnx files (stays under 1 GB Space cap)")
    if skip_models:
        print("  [SKIP] models/bge_m3_onnx_int8/bge_m3_int8.onnx check skipped (--skip-models)")
        print("  [SKIP] models/tier1_v4/visobert_tier1_int8.onnx check skipped (--skip-models)")
    else:
        print(f"  [{'OK' if checks['has_bge_int8'] else 'FAIL'}] models/bge_m3_onnx_int8/bge_m3_int8.onnx staged for Model repo")
        print(f"  [{'OK' if checks['has_visobert_v4_int8'] else 'FAIL'}] models/tier1_v4/visobert_tier1_int8.onnx staged for Model repo")
    print(f"  [{'OK' if not checks['has_legacy_visobert'] else 'FAIL'}] legacy visobert_5runs_release/ excluded")
    print(f"  [{'OK' if not checks['has_fp32_weights'] else 'FAIL'}] FP32 weights (visobert_finetuned/*.onnx, *.safetensors) excluded")
    print(f"  [{'OK' if not checks['has_env'] else 'FAIL'}] .env / .env.* excluded")


def stage_to_directory(manifest: List[Tuple[Path, str]], target_dir: Path) -> None:
    for src, dest_rel in manifest:
        dest_path = target_dir / dest_rel
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage and upload ScamShield-VN AI Pipeline code (HF Space) and ONNX weights (HF Model Hub)."
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target Hugging Face Space repo ID (e.g. wangonhugface/scamshield-pipeline).",
    )
    parser.add_argument(
        "--models-repo-id",
        default=None,
        help="Target HF Model repo ID for ONNX weights (defaults to <owner>/scamshield-models).",
    )
    parser.add_argument(
        "--skip-models",
        action="store_true",
        help="Skip uploading ONNX assets to the Model repo (fast code-only redeploy).",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Hugging Face write token (defaults to HF_TOKEN environment variable).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build staging manifests and print sizes/checks without uploading.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create repos as private if they do not already exist.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    models_repo_id = args.models_repo_id or _default_models_repo_id(args.repo_id)

    code_manifest = collect_code_manifest(REPO_ROOT)
    model_manifest = [] if args.skip_models else collect_model_manifest(REPO_ROOT)
    checks = verify_manifests(code_manifest, model_manifest, skip_models=args.skip_models)
    print_summary(args.repo_id, models_repo_id, code_manifest, model_manifest, checks, dry_run=args.dry_run)

    failed = (
        not checks["has_space_root"]
        or checks["space_has_onnx"]
        or (not args.skip_models and not checks["has_bge_int8"])
        or (not args.skip_models and not checks["has_visobert_v4_int8"])
        or checks["has_legacy_visobert"]
        or checks["has_fp32_weights"]
        or checks["has_env"]
    )
    if failed:
        print("\nERROR: Staging verification failed. Aborting.", file=sys.stderr)
        return 1

    if args.dry_run:
        print("\nDry run complete. No files were uploaded.")
        return 0

    token = args.token or os.getenv("HF_TOKEN")
    if not token:
        print("\nERROR: Missing Hugging Face token. Pass --token or set HF_TOKEN.", file=sys.stderr)
        return 1

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("\nERROR: huggingface_hub is not installed. Run: pip install huggingface_hub", file=sys.stderr)
        return 1

    api = HfApi(token=token)

    if not args.skip_models:
        print(f"\n[1/2] Ensuring Model repo exists: {models_repo_id}")
        api.create_repo(
            repo_id=models_repo_id,
            repo_type="model",
            exist_ok=True,
            private=args.private,
        )
        with tempfile.TemporaryDirectory(prefix="scamshield_hf_models_") as tmp_dir:
            stage_dir = Path(tmp_dir)
            stage_to_directory(model_manifest, stage_dir)
            print(f"Uploading {checks['model_count']} model files ({checks['model_mb']:.2f} MB) to https://huggingface.co/{models_repo_id} ...")
            api.upload_folder(
                folder_path=str(stage_dir),
                repo_id=models_repo_id,
                repo_type="model",
                commit_message="Upload ScamShield-VN ONNX INT8 models",
            )

    print(f"\n[2/2] Checking Space: {args.repo_id}")
    if not api.repo_exists(repo_id=args.repo_id, repo_type="space"):
        print(
            f"Space {args.repo_id} does not exist yet. Creating with ZeroGPU hardware "
            "(if HF returns 402, create the Gradio + ZeroGPU Free Space in the web UI first)..."
        )
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="space",
            space_sdk="gradio",
            space_hardware="zero-a10g",
            exist_ok=True,
            private=args.private,
        )
    with tempfile.TemporaryDirectory(prefix="scamshield_hf_space_") as tmp_dir:
        stage_dir = Path(tmp_dir)
        stage_to_directory(code_manifest, stage_dir)
        print(f"Uploading {checks['code_count']} code files ({checks['code_mb']:.2f} MB) to https://huggingface.co/spaces/{args.repo_id} ...")
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=args.repo_id,
            repo_type="space",
            commit_message="Deploy ScamShield-VN AI Pipeline code (models loaded from HF Model Hub)",
        )

    print(f"\nUpload complete:")
    print(f"  Models : https://huggingface.co/{models_repo_id}")
    print(f"  Space  : https://huggingface.co/spaces/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
