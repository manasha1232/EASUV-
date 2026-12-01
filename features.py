"""
features.py
-----------
Hybrid Feature Vector construction: HFV = [E_sem || S_style]  (paper Eq. 8)

E_sem  : 384-D semantic embedding from all-MiniLM-L12-v2
S_style: 4-D stylometric vector exactly matching Table I in the paper:
         - uppercase character ratio
         - punctuation density
         - lexical diversity (unique/total words)
         - average word length / 15
"""

import re
import string
import warnings
from typing import List

import numpy as np

EMBEDDING_DIM = 384


def _stylometric_features(text: str) -> np.ndarray:
    """Table I, reproduced exactly."""
    text = text.strip()
    if len(text) == 0:
        return np.zeros(4, dtype=np.float32)

    chars = list(text)
    n_chars = len(chars)

    uppercase_ratio = sum(1 for c in chars if c.isupper()) / n_chars

    punct_set = set(string.punctuation)
    punctuation_density = sum(1 for c in chars if c in punct_set) / n_chars

    words = re.findall(r"\b\w+\b", text.lower())
    if len(words) == 0:
        lexical_diversity = 0.0
        avg_word_len = 0.0
    else:
        lexical_diversity = len(set(words)) / len(words)
        avg_word_len = (sum(len(w) for w in words) / len(words)) / 15.0  # paper's /15 normalization

    return np.array(
        [uppercase_ratio, punctuation_density, lexical_diversity, avg_word_len],
        dtype=np.float32,
    )


class SemanticEncoder:
    """
    Wraps all-MiniLM-L12-v2 (sentence-transformers). Falls back to a
    deterministic hashing embedding ONLY when sentence-transformers / model
    weights are unavailable (e.g. no internet access), so the pipeline is
    still runnable end-to-end for testing. Replace with the real encoder
    for any result you intend to report in the paper -- the fallback is
    NOT semantically meaningful, it only preserves shape/interface.
    """

    def __init__(self, model_name: str = "all-MiniLM-L12-v2", use_real_model: bool = True):
        self.model_name = model_name
        self.model = None
        self._use_fallback = True

        if use_real_model:
            try:
                from sentence_transformers import SentenceTransformer  # noqa: F401

                self.model = SentenceTransformer(model_name)
                self._use_fallback = False
            except Exception as e:  # noqa: BLE001
                warnings.warn(
                    f"[SemanticEncoder] Could not load '{model_name}' "
                    f"({type(e).__name__}: {e}). Falling back to a deterministic "
                    f"hashing embedding for pipeline testing. DO NOT use fallback "
                    f"embeddings for reported paper results.",
                    RuntimeWarning,
                )

    def encode(self, texts: List[str]) -> np.ndarray:
        if not self._use_fallback:
            emb = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(emb, dtype=np.float32)
        return np.stack([self._fallback_embed(t) for t in texts])

    @staticmethod
    def _fallback_embed(text: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
        """Deterministic bag-of-hashed-tokens embedding, L2-normalized."""
        vec = np.zeros(dim, dtype=np.float32)
        for tok in re.findall(r"\b\w+\b", text.lower()):
            idx = hash(tok) % dim
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


def build_hybrid_features(texts: List[str], encoder: SemanticEncoder) -> np.ndarray:
    """Returns an (N, 388) array: [semantic(384) || stylometric(4)] per message."""
    sem = encoder.encode(texts)
    sty = np.stack([_stylometric_features(t) for t in texts])
    return np.concatenate([sem, sty], axis=1)
