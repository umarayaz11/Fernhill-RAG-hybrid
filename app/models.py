"""The two local models. Both run on a CPU through ONNX Runtime, with no API key."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MAX_TOKENS = 512


class Embedder(Protocol):
    name: str
    dimensions: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class OnnxModel:
    def __init__(self, directory: Path, threads: int):
        path = directory / "model.int8.onnx"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python -m scripts.download_models")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.enable_cpu_mem_arena = False  # returns memory after each request
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)

    def run(self, *texts: str) -> np.ndarray:
        """Run one text, or one pair of texts.

        One at a time is deliberate. An int8 model picks its number range from the whole
        batch, so in a batch the score of a section would depend on its neighbours. Single
        runs give repeatable scores and were also faster here, as nothing needs padding.
        """
        encoded = self.tokenizer.encode(*texts)
        feed = {
            "input_ids": [encoded.ids],
            "attention_mask": [encoded.attention_mask],
            "token_type_ids": [encoded.type_ids],
        }
        arrays = {k: np.array(v, dtype=np.int64) for k, v in feed.items() if k in self.inputs}
        return self.session.run(None, arrays)[0]


class BgeEmbedder(OnnxModel):
    """BAAI/bge-small-en-v1.5: one 384-number vector per text."""

    name = "bge-small-en-v1.5-int8"  # change this with the model, so old vectors are replaced
    dimensions = 384
    # The model was trained with this instruction on the query side only.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def _embed(self, text: str) -> np.ndarray:
        vector = self.run(text)[0, 0].astype(np.float32)  # BGE uses the first token
        return vector / np.linalg.norm(vector)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._embed(text) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(self.QUERY_PREFIX + text)


class MiniLmReranker(OnnxModel):
    """cross-encoder/ms-marco-MiniLM-L-6-v2: reads the question and a section together."""

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(self.run(query, text)[0, 0]) for text in texts]
