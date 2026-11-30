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

class SpladeSystem:
    key = "splade++"
    checkpoint = "naver/splade-cocondenser-ensembledistil"

    def __init__(self, corpus):
        self.corpus = corpus
        self.doc_ids = sorted(corpus)
        self._model = None
        self._doc_vectors = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SparseEncoder

            device = get_device()
            if str(device) == "mps":
                device = "cpu"
            self._model = SparseEncoder(self.checkpoint, device=device)
            self._model.max_seq_length = 256
        return self._model

    @staticmethod
    def _to_csr(vectors):
        from scipy.sparse import csr_matrix

        vectors = vectors.cpu().coalesce()
        rows, cols = vectors.indices().numpy()
        return csr_matrix(
            (vectors.values().float().numpy(), (rows, cols)),
            shape=tuple(vectors.shape),
        )

    def doc_vectors(self):
        if self._doc_vectors is None:
            texts = [doc_text(self.corpus[doc_id]) for doc_id in self.doc_ids]
            vectors = self.model.encode_document(
                texts, batch_size=8, show_progress_bar=True
            )
            self._doc_vectors = self._to_csr(vectors)
        return self._doc_vectors

    def search(self, queries, k=100):
        qids = list(queries)
        kk = min(k, len(self.doc_ids))
        if not qids or kk <= 0:
            return {qid: [] for qid in qids}

        vectors = self.model.encode_query(
            [queries[qid] for qid in qids], batch_size=8
        )
        scores = self._to_csr(vectors) @ self.doc_vectors().T

        run = {}
        for i, qid in enumerate(qids):
            row = scores.getrow(i).toarray().ravel()
            top = np.argsort(-row, kind="stable")[:kk]
            run[qid] = [(self.doc_ids[j], float(row[j])) for j in top]
        return run
class ColBERTSystem:
    key = "colbertv2"
    backend = "pylate-exhaustive"
    checkpoint = "colbert-ir/colbertv2.0"

    def __init__(self, corpus):
        self.corpus = corpus
        self.doc_ids = sorted(corpus)
        self._model = None
        self._doc_embeddings = None

    @property
    def model(self):
        if self._model is None:
            from pylate import models

            self._model = models.ColBERT(
                model_name_or_path=self.checkpoint,
                device=get_device(),
                document_length=512,
                query_prefix="[unused0]",
                document_prefix="[unused1]",
            )
        return self._model

    def doc_embeddings(self):
        import hashlib
        import importlib.metadata

        if self._doc_embeddings is None:
            CACHE.mkdir(parents=True, exist_ok=True)

            # Separate caches for different corpora and encoding settings.
            fingerprint = hashlib.sha256()
            settings = [
                self.checkpoint,
                512,
                "[unused0]",
                "[unused1]",
                importlib.metadata.version("pylate"),
            ]
            fingerprint.update(json.dumps(settings).encode("utf-8"))

            texts = []
            for doc_id in self.doc_ids:
                text = doc_text(self.corpus[doc_id])
                texts.append(text)
                fingerprint.update(
                    json.dumps([doc_id, text]).encode("utf-8")
                )

            cache_path = CACHE / f"colbertv2_{fingerprint.hexdigest()}.npz"

            if cache_path.exists():
                print("Loading cached ColBERTv2 document embeddings.", flush=True)
                with np.load(cache_path, allow_pickle=False) as saved:
                    self._doc_embeddings = [
                        saved[f"arr_{i}"] for i in range(len(self.doc_ids))
                    ]
            else:
                self._doc_embeddings = self.model.encode(
                    texts,
                    is_query=False,
                    batch_size=8,
                    convert_to_numpy=True,
                    show_progress_bar=True,
                )

                # Publish the cache only after the entire file is written.
                temporary_path = cache_path.with_suffix(".tmp")
                with temporary_path.open("wb") as file:
                    np.savez(file, *self._doc_embeddings)
                temporary_path.replace(cache_path)
                print("Saved ColBERTv2 document embeddings.", flush=True)

        return self._doc_embeddings

    def search(self, queries, k=100):
        from pylate import rank
        from tqdm.auto import tqdm

        kk = min(k, len(self.doc_ids))
        if not queries or kk <= 0:
            return {qid: [] for qid in queries}

        document_embeddings = self.doc_embeddings()
        qids = list(queries)
        query_embeddings = self.model.encode(
            [queries[qid] for qid in qids],
            is_query=True,
            batch_size=8,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        run = {}
        for qid, query_embedding in tqdm(
            zip(qids, query_embeddings),
            total=len(qids),
            desc="Ranking ColBERTv2 queries",
        ):
            hits = []
            for start in range(0, len(self.doc_ids), 64):
                end = start + 64
                results = rank.rerank(
                    documents_ids=[self.doc_ids[start:end]],
                    queries_embeddings=[query_embedding],
                    documents_embeddings=[document_embeddings[start:end]],
                )
                hits.extend(
                    (hit["id"], float(hit["score"])) for hit in results[0]
                )

            hits.sort(key=lambda hit: hit[1], reverse=True)
            run[qid] = hits[:kk]

        return run
def get_system(name, corpus, bm25_backend="auto"):
    if name == "bm25":
        return BM25System(corpus, bm25_backend)
    if name == "splade++":
        return SpladeSystem(corpus)
    if name == "colbertv2":
        return ColBERTSystem(corpus)
    if name in ("hybrid", "rrf"):
        from .hybrid import HybridSystem
        mode = "weighted" if name == "hybrid" else "rrf"
        return HybridSystem(corpus, mode=mode)
    return DenseSystem(name, corpus)
