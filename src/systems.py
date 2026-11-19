"""Retrieval systems. Every system has:  system.search({query_id: text}, k=100) -> run
so the attack files and fixes can be run on any system with the same line of code."""
import json
import subprocess
import sys

import numpy as np

from .common import CACHE, get_device

BGE_Q = "Represent this sentence for searching relevant passages: "

# Dense models. q / d are the prefixes each model expects.
# norm=True: cosine similarity on normalized embeddings. Contriever was trained with a plain
# dot product on unnormalized embeddings, so it keeps that (norm=False), as in the original paper.
DENSE_MODELS = {
    "contriever": dict(name="facebook/contriever", q="", d="", norm=False),
    "e5-base-v2": dict(name="intfloat/e5-base-v2", q="query: ", d="passage: "),
    "bge-small": dict(name="BAAI/bge-small-en-v1.5", q=BGE_Q, d=""),
    "bge-base": dict(name="BAAI/bge-base-en-v1.5", q=BGE_Q, d=""),
    "bge-large": dict(name="BAAI/bge-large-en-v1.5", q=BGE_Q, d=""),
}
ALL_SYSTEMS = ["bm25"] + list(DENSE_MODELS)


def doc_text(doc):
    return (doc["title"] + " " + doc["text"]).strip()


class DenseSystem:
    def __init__(self, key, corpus):
        self.key = key
        self.cfg = DENSE_MODELS[key]
        self.corpus = corpus
        self.doc_ids = sorted(corpus)
        self.norm = self.cfg.get("norm", True)
        self._model = None
        self._doc_emb = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.cfg["name"], device=get_device())
            self._model.max_seq_length = 512
        return self._model

    def doc_embeddings(self):
        if self._doc_emb is None:
            CACHE.mkdir(parents=True, exist_ok=True)
            tag = self.key if self.norm else f"{self.key}_raw"
            npy, ids = CACHE / f"{tag}_docs.npy", CACHE / f"{tag}_docs.json"
            if npy.exists() and ids.exists() and json.loads(ids.read_text()) == self.doc_ids:
                self._doc_emb = np.load(npy)
            else:
                texts = [self.cfg["d"] + doc_text(self.corpus[i]) for i in self.doc_ids]
                emb = self.model.encode(texts, batch_size=32, normalize_embeddings=self.norm,
                                        show_progress_bar=True, convert_to_numpy=True)
                self._doc_emb = emb.astype(np.float32)
                np.save(npy, self._doc_emb)
                ids.write_text(json.dumps(self.doc_ids))
        return self._doc_emb

    def encode_queries(self, texts):
        return self.model.encode([self.cfg["q"] + t for t in texts], batch_size=64,
                                 normalize_embeddings=self.norm, convert_to_numpy=True)

    def score_matrix(self, queries):
        """Returns (query_ids, scores) with scores shape (num_queries, num_docs). Hybrid reuses this."""
        qids = list(queries)
        return qids, self.encode_queries([queries[q] for q in qids]) @ self.doc_embeddings().T

    def search(self, queries, k=100):
        qids, scores = self.score_matrix(queries)
        kk = min(k, scores.shape[1])
        run = {}
        for i, qid in enumerate(qids):
            top = np.argpartition(-scores[i], kk - 1)[:kk]
            top = top[np.argsort(-scores[i][top])]
            run[qid] = [(self.doc_ids[j], float(scores[i][j])) for j in top]
        return run


def _pyserini_ok():
    try:
        import pyserini.search.lucene  # noqa: F401  (fails if Java is missing or too old)
        return True
    except Exception:
        return False


class BM25System:
    """BM25 with k1=0.9, b=0.4 (the Pyserini/BEIR defaults). Uses Pyserini when it works,
    otherwise bm25s (same formula, slightly different tokenizer). Check .backend in your results."""
    key = "bm25"

    def __init__(self, corpus, backend="auto"):
        self.corpus = corpus
        self.doc_ids = sorted(corpus)
        self.backend = ("pyserini" if _pyserini_ok() else "bm25s") if backend == "auto" else backend
        getattr(self, f"_build_{self.backend}")()

    # ---- Pyserini ----
    def _build_pyserini(self):
        from pyserini.search.lucene import LuceneSearcher
        idx = CACHE / "bm25_pyserini_index"
        if not idx.exists():
            coll = CACHE / "bm25_collection"
            coll.mkdir(parents=True, exist_ok=True)
            with open(coll / "docs.jsonl", "w", encoding="utf-8") as f:
                for i in self.doc_ids:
                    f.write(json.dumps({"id": i, "contents": doc_text(self.corpus[i])}) + "\n")
            subprocess.run([sys.executable, "-m", "pyserini.index.lucene", "--collection", "JsonCollection",
                            "--input", str(coll), "--index", str(idx), "--generator",
                            "DefaultLuceneDocumentGenerator", "--threads", "4"], check=True)
        self.searcher = LuceneSearcher(str(idx))
        self.searcher.set_bm25(0.9, 0.4)

    # ---- bm25s ----
    def _build_bm25s(self):
        import bm25s
        try:
            import Stemmer
            self.stemmer = Stemmer.Stemmer("english")
        except ImportError:
            self.stemmer = None
        texts = [doc_text(self.corpus[i]) for i in self.doc_ids]
        tokens = bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)
        self.retriever = bm25s.BM25(k1=0.9, b=0.4)
        self.retriever.index(tokens, show_progress=False)

    def search(self, queries, k=100):
        qids = list(queries)
        texts = [queries[q] for q in qids]
        if self.backend == "pyserini":
            hits = self.searcher.batch_search(texts, qids, k=k, threads=4)
            return {q: [(h.docid, float(h.score)) for h in hits[q]] for q in qids}
        import bm25s
        kk = min(k, len(self.doc_ids))
        qtok = bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)
        res, sc = self.retriever.retrieve(qtok, k=kk, show_progress=False)
        return {q: [(self.doc_ids[int(res[i][j])], float(sc[i][j])) for j in range(kk)]
                for i, q in enumerate(qids)}


def get_system(name, corpus, bm25_backend="auto"):
    if name == "bm25":
        return BM25System(corpus, bm25_backend)
    return DenseSystem(name, corpus)
