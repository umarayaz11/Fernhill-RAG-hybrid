"""Download both models, check them, and shrink them to int8.

    python -m scripts.download_models

Every file must match a known SHA-256 hash, so a changed or damaged download stops here.
int8 cuts memory by more than half, which lets the app fit on a 512 MB server.
The evals run on these same int8 files.
"""

import contextlib
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

from app.config import get_settings

HOST = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
TOKENIZER_HASH = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
MODELS = {
    "embedder": {
        "repo": "Xenova/bge-small-en-v1.5",
        "revision": "ea104dacec62c0de699686887e3f920caeb4f3e3",
        "files": {
            "onnx/model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
            "tokenizer.json": TOKENIZER_HASH,
        },
    },
    "reranker": {
        "repo": "Xenova/ms-marco-MiniLM-L-6-v2",
        "revision": "main",
        "files": {
            "onnx/model.onnx": "c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870",
            "tokenizer.json": TOKENIZER_HASH,
        },
    },
}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(url: str, target: Path, expected: str) -> None:
    if target.exists() and sha256(target) == expected:
        return
    print(f"Downloading {url}", flush=True)
    partial = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file)
    actual = sha256(partial)
    if actual != expected:
        partial.unlink()
        sys.exit(f"Hash mismatch for {url}\n  expected {expected}\n  received {actual}")
    partial.replace(target)


def main() -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    for name, model in MODELS.items():
        directory = get_settings().models_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        small = directory / "model.int8.onnx"
        if small.exists() and (directory / "tokenizer.json").exists():
            print(f"{name}: ready")
            continue
        for remote, expected in model["files"].items():
            url = f"{HOST}/{model['repo']}/resolve/{model['revision']}/{remote}"
            fetch(url, directory / Path(remote).name, expected)
        full = directory / "model.onnx"
        partial = directory / "model.int8.part"
        quantize_dynamic(full, partial, weight_type=QuantType.QInt8)
        partial.replace(small)
        with contextlib.suppress(PermissionError):  # Windows may still hold the file
            full.unlink()
        print(f"{name}: ready ({small.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
