"""Text encoders used for header and label similarity features.

Two implementations behind one tiny interface:
  - HashingEncoder: deterministic, dependency-free, fixed-dim. Used by unit tests
    and any time we only care about graph STRUCTURE, not learned features.
  - SentenceTransformerEncoder: the real text encoder (lazy import), used for runs.

Both expose `.dim` and `.encode(list[str]) -> Tensor[len, dim]`.
"""
from __future__ import annotations

import hashlib
from typing import Protocol

import torch


class TextEncoder(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> torch.Tensor: ...


class HashingEncoder:
    """Deterministic hashing-based text embedding (no learning, no network).

    Maps each token to buckets via blake2b and L2-normalises. Stable across runs
    and processes, so permutation/structure tests are exactly reproducible.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _vec(self, text: str) -> torch.Tensor:
        v = torch.zeros(self.dim)
        for tok in (text or "").lower().split():
            h = hashlib.blake2b(tok.encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "big") % self.dim
            sign = 1.0 if h[4] & 1 else -1.0
            v[idx] += sign
        n = v.norm()
        return v / n if n > 0 else v

    def encode(self, texts: list[str]) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, self.dim))
        return torch.stack([self._vec(t) for t in texts])


ENCODER_THREADS = 4


class SentenceTransformerEncoder:
    """Real Sentence-Transformer encoder (matches GRAMS+'s use of SBERT).

    Lazy: the model loads on first encode so importing this module is cheap.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self.dim = 384  # all-MiniLM-L6-v2

    def _ensure(self) -> None:
        if self._model is None:
            self._fix_hf_home()
            from sentence_transformers import SentenceTransformer

            if self._cached():  # cached model: load without contacting the model hub
                import os

                import huggingface_hub.constants as hc
                os.environ["HF_HUB_OFFLINE"] = "1"
                hc.HF_HUB_OFFLINE = True
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            else:  # first use: download once
                self._model = SentenceTransformer(self.model_name)
            self.dim = self._model.get_sentence_embedding_dimension()

    def _cached(self) -> bool:
        try:
            from huggingface_hub import try_to_load_from_cache
            return isinstance(try_to_load_from_cache(self.model_name, "config.json"), str)
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _fix_hf_home() -> None:
        """Default HF_HOME to a writable repo cache if unset or the user default
        (~/.cache/huggingface) is missing/broken. Avoids the broken-symlink crash
        and keeps the model cache reproducible under data/cache/."""
        import os

        if os.environ.get("HF_HOME"):
            return
        default = os.path.expanduser("~/.cache/huggingface")
        if os.path.isdir(default) and os.path.exists(default):
            return
        from flint.utils.paths import cache_dir

        hf = cache_dir() / "hf"
        hf.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(hf)

    def encode(self, texts: list[str]) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, self.dim))
        self._ensure()
        # CPU embeddings depend (in the last bits) on the torch thread count; pinned so that runs on
        # any machine setting produce identical feature matrices
        prev = torch.get_num_threads()
        torch.set_num_threads(ENCODER_THREADS)
        try:
            emb = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        finally:
            torch.set_num_threads(prev)
        return torch.from_numpy(emb).float()
