"""Retrievers (owner: David). All share `retrieve(query, k, question=None) -> List[Hit]`.

  bm25    sparse, rank_bm25
  dense   sentence-transformers embeddings + NumPy cosine similarity
  hybrid  reciprocal rank fusion of any retrievers
  oracle  restricted to the question's gold lesson; separates retrieval failures from generation failures
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

if TYPE_CHECKING:
    import numpy as np

from . import config
from .chunking import Chunk
from .data import Question

# Query/passage prefixes from the model cards. Wrong prefixes quietly hurt recall.
PREFIXES: Dict[str, tuple] = {
    "BAAI/bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "BAAI/bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "intfloat/e5-base-v2": ("query: ", "passage: "),
    "intfloat/e5-small-v2": ("query: ", "passage: "),
}

_STOP = set("a an the of to in on and or is are was were be by for with as at that this it its from "
            "which what who whom how why when where do does did not no".split())
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def question_to_query(q: Question, include_choices: bool = True) -> str:
    if not include_choices or q.kind == "tf":
        return q.stem
    return q.stem + " " + " ".join(q.choices[c] for c in q.letters)


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    name = "base"

    def retrieve(self, query: str, k: int, question: Optional[Question] = None) -> List[Hit]:
        raise NotImplementedError


class NoRetriever(Retriever):
    name = "none"

    def retrieve(self, query, k, question=None):
        return []


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, chunks: List[Chunk]):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.as_passage()) for c in chunks])

    def scores(self, query: str) -> np.ndarray:
        import numpy as np
        return np.asarray(self.bm25.get_scores(tokenize(query)))

    def retrieve(self, query, k, question=None):
        import numpy as np
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [Hit(self.chunks[i], float(s[i])) for i in top]


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, chunks: List[Chunk], model_name: Optional[str] = None,
                 batch_size: int = 64, cache_dir: Path = config.CACHE_DIR, device: Optional[str] = None,
                 offline: bool = config.OFFLINE, prefix_model: str = config.EMBED_PREFIX_MODEL):
        requested = model_name or config.LOCAL_EMBED_PATH or config.EMBED_MODEL
        source = config.resolve_resource(requested, "embedding", offline)
        prefix_id = requested if requested in PREFIXES else prefix_model
        if prefix_id not in PREFIXES:
            raise ValueError(f"No prefixes registered for {prefix_id}; configure prefix_model explicitly")
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.model = SentenceTransformer(source, device=device, local_files_only=offline,
                                         trust_remote_code=False)
        # Local directory names must not silently remove the model's query prefix.
        self.q_prefix, self.p_prefix = PREFIXES.get(prefix_id, ("", ""))
        self.emb = self._load_or_embed(source, batch_size, Path(cache_dir))

    def _load_or_embed(self, model_name, batch_size, cache_dir: Path) -> np.ndarray:
        import numpy as np
        # Include passage contents and prefixes, not only IDs.
        payload = [model_name, self.q_prefix, self.p_prefix,
                   [(c.chunk_id, c.as_passage()) for c in self.chunks]]
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]
        path = cache_dir / f"emb_{key}.npy"
        if path.exists():
            return np.load(path)
        emb = self.model.encode([self.p_prefix + c.as_passage() for c in self.chunks],
                                batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
        return emb

    def scores(self, query: str) -> np.ndarray:
        q = self.model.encode([self.q_prefix + query], normalize_embeddings=True)[0]
        return self.emb @ q

    def retrieve(self, query, k, question=None):
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [Hit(self.chunks[i], float(s[i])) for i in top]


class HybridRetriever(Retriever):
    """Reciprocal rank fusion: score(d) = sum_r 1 / (rrf_k + rank_r(d))."""

    name = "hybrid"

    def __init__(self, retrievers: Sequence[Retriever], rrf_k: int = 60, depth: int = 50):
        self.retrievers, self.rrf_k, self.depth = list(retrievers), rrf_k, depth

    def retrieve(self, query, k, question=None):
        fused: Dict[str, float] = {}
        by_id: Dict[str, Chunk] = {}
        for r in self.retrievers:
            for rank, h in enumerate(r.retrieve(query, self.depth, question)):
                fused[h.chunk.chunk_id] = fused.get(h.chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                by_id[h.chunk.chunk_id] = h.chunk
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(by_id[c], fused[c]) for c in top]


class OracleRetriever(Retriever):
    """Upper bound: the base retriever's ranking restricted to the gold lesson's chunks."""

    name = "oracle"

    def __init__(self, base: BM25Retriever):
        self.base = base

    def retrieve(self, query, k, question=None):
        if question is None:
            raise ValueError("OracleRetriever needs the question to know the gold lesson")
        s = self.base.scores(query)
        idx = [i for i, c in enumerate(self.base.chunks) if c.lesson_id == question.lesson_id]
        idx.sort(key=lambda i: -s[i])
        return [Hit(self.base.chunks[i], float(s[i])) for i in idx[:k]]


def build_retriever(name: str, chunks: List[Chunk], **kw) -> Retriever:
    if name == "none":
        return NoRetriever()
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "dense":
        return DenseRetriever(chunks, **kw)
    if name == "hybrid":
        return HybridRetriever([BM25Retriever(chunks), DenseRetriever(chunks, **kw)])
    if name == "oracle":
        return OracleRetriever(BM25Retriever(chunks))
    raise ValueError(f"unknown retriever {name!r}")


def format_context(hits: List[Hit]) -> str:
    return "\n\n".join(f"[{i + 1}] {h.chunk.as_passage()}" for i, h in enumerate(hits))
