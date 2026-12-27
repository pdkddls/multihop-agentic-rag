from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import AppConfig
from .contracts import Evidence, SearchFilters, SearchHit, Window

_WORD_SPAN_RE = re.compile(r"\S+")
_FTS_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WS_RUN_RE = re.compile(r"\s+")


def normalize_source_id(source: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (source or "unknown").strip().lower()).strip("_") or "unknown"


def extract_published_day(published_at: str) -> str:
    m = re.match(r"^(\d{4}-\d{2}-\d{2})", (published_at or "").strip())
    return m.group(1) if m else ""


def chunk_article_body(
    body: str,
    target_words: int = 180,
    overlap_words: int = 30,
    max_chars: int = 1600,
) -> list[tuple[int, int]]:
    """Chunk body into exact Python Unicode character spans (start, end) preserving full coverage."""
    text = body or ""
    if not text.strip():
        return []

    raw_segments: list[tuple[int, int]] = []
    pos = 0
    for m in _SENTENCE_BREAK_RE.finditer(text):
        seg_end = m.start()
        if seg_end > pos and text[pos:seg_end].strip():
            raw_segments.append((pos, seg_end))
        pos = m.end()
    if pos < len(text) and text[pos:].strip():
        raw_segments.append((pos, len(text)))

    segments: list[tuple[int, int, int]] = []
    for s_start, s_end in raw_segments:
        sub = text[s_start:s_end]
        words = list(_WORD_SPAN_RE.finditer(sub))
        if not words:
            continue
        if len(sub) <= max_chars and len(words) <= target_words:
            segments.append((s_start + words[0].start(), s_start + words[-1].end(), len(words)))
            continue
        i = 0
        while i < len(words):
            w_start = s_start + words[i].start()
            w_end = s_start + words[i].end()
            # Handle single unbroken token longer than max_chars without dropping tail
            if (w_end - w_start) > max_chars:
                cur = w_start
                step = max(1, max_chars - min(120, max_chars // 4))
                while cur < w_end:
                    nxt = min(w_end, cur + max_chars)
                    segments.append((cur, nxt, 1))
                    if nxt >= w_end:
                        break
                    cur += step
                i += 1
                continue

            j = i
            while j < len(words):
                p_end = s_start + words[j].end()
                if (j - i + 1) > target_words or (p_end - w_start) > max_chars:
                    if j == i:
                        j += 1
                    break
                j += 1
            p_end = s_start + words[j - 1].end()
            segments.append((w_start, p_end, max(1, j - i)))
            i = j

    if not segments:
        return []

    spans: list[tuple[int, int]] = []
    idx = 0
    n = len(segments)
    while idx < n:
        c_start = segments[idx][0]
        c_end = segments[idx][1]
        c_words = segments[idx][2]
        end_idx = idx
        while end_idx + 1 < n:
            _, nxt_end, nxt_words = segments[end_idx + 1]
            if (c_words + nxt_words) <= target_words and (nxt_end - c_start) <= max_chars:
                c_end = nxt_end
                c_words += nxt_words
                end_idx += 1
            else:
                break
        spans.append((c_start, c_end))
        if end_idx + 1 >= n:
            break
        next_idx = end_idx + 1
        acc_overlap = 0
        back = end_idx
        while back > idx and acc_overlap < overlap_words:
            acc_overlap += segments[back][2]
            next_idx = back
            back -= 1
        idx = max(idx + 1, next_idx)

    seen: set[tuple[int, int]] = set()
    unique_spans: list[tuple[int, int]] = []
    for sp in spans:
        if sp not in seen and sp[1] > sp[0]:
            seen.add(sp)
            unique_spans.append(sp)
    return unique_spans


def compile_fts_query(query: str) -> str:
    """Compile arbitrary query into safe Unicode-aware SQLite FTS5 MATCH expression."""
    tokens = _FTS_TOKEN_RE.findall(query or "")
    reserved = {"and", "or", "not", "near"}
    cleaned: list[str] = []
    seen: set[str] = set()
    for t in tokens:
        low = t.lower()
        if low in reserved:
            continue
        # Preserve single-letter uppercase entities like "X" (Twitter/X) and digits, drop lowercase 'a'/'i'
        if len(t) == 1 and not t.isdigit() and not t.isupper():
            continue
        if low not in seen:
            seen.add(low)
            cleaned.append(t)
        if len(cleaned) >= 24:
            break
    if not cleaned:
        return ""
    return " OR ".join(f'"{t}"' for t in cleaned)


@dataclass
class KBStats:
    build_id: str
    articles: int
    chunks: int
    sources: int
    embedding_dim: int
    corpus_sha256: str


class LocalHybridStore:
    """Local SQLite FTS5 (BM25) + Local Dense Embedding (RRF) + Cross-Encoder Rerank KB."""

    def __init__(
        self,
        cfg: AppConfig,
        load_models: bool = True,
        require_hybrid: bool = False,
        load_existing: bool = True,
    ):
        self.cfg = cfg
        self.db_path = cfg.resolve_path(cfg.paths.kb_sqlite)
        self.manifest_path = cfg.resolve_path(cfg.paths.kb_manifest)
        self.emb_path = cfg.resolve_path(cfg.paths.embeddings_npy)
        self.chunk_ids_path = cfg.resolve_path(cfg.paths.chunk_ids_json)

        self._local = threading.local()
        self._conns_lock = threading.Lock()
        self._all_conns: list[sqlite3.Connection] = []
        self._article_body_cache: dict[str, str] = {}

        self.build_id: str = ""
        self._embeddings: np.ndarray | None = None
        self._chunk_ids: list[str] = []
        self._chunk_source_arr: np.ndarray | None = None
        self._chunk_day_arr: np.ndarray | None = None

        self._embedder: Any = None
        self._reranker: Any = None
        self._embed_lock = threading.Lock()
        self._rerank_lock = threading.Lock()
        self._conn_epoch: int = 0
        self._device: str = self._resolve_device(cfg.retrieval.device)

        if load_existing:
            if self.db_path.exists():
                self._load_and_verify_index(require_hybrid=require_hybrid)
                if load_models:
                    self._ensure_models_loaded()
                    if require_hybrid and (self._embeddings is None or self._reranker is None):
                        raise RuntimeError("Hybrid retrieval required, but dense embeddings or reranker failed to load.")
            elif require_hybrid:
                raise RuntimeError(f"KB database not found at {self.db_path}. Run `python -m multihop_rag build-kb`.")

    @staticmethod
    def _resolve_device(device_cfg: str) -> str:
        if device_cfg != "auto":
            return device_cfg
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _get_conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        epoch: int = getattr(self._local, "epoch", -1)
        if conn is None or epoch != self._conn_epoch:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
            self._local.epoch = self._conn_epoch
            with self._conns_lock:
                self._all_conns.append(conn)
        return conn

    def _ensure_models_loaded(self) -> None:
        with self._embed_lock:
            if self._embedder is None:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(
                    self.cfg.retrieval.embedding_model,
                    device=self._device,
                )
        with self._rerank_lock:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder

                self._reranker = CrossEncoder(
                    self.cfg.retrieval.reranker_model,
                    device=self._device,
                )

    def _load_and_verify_index(self, require_hybrid: bool = False) -> None:
        conn = self._get_conn()
        meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta").fetchall()}
        self.build_id = meta.get("build_id", "")

        has_dense_files = self.emb_path.exists() and self.chunk_ids_path.exists() and self.manifest_path.exists()
        if not has_dense_files:
            # Clear any stale dense arrays from a previous generation
            self._embeddings = None
            self._chunk_ids = []
            self._chunk_source_arr = None
            self._chunk_day_arr = None
            if require_hybrid:
                raise RuntimeError("Dense index files or kb_manifest.json missing. Run `python -m multihop_rag build-kb`.")
            return

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("build_id") != self.build_id or manifest.get("corpus_sha256") != meta.get("corpus_sha256"):
            raise RuntimeError("KB manifest mismatch against SQLite meta! Rebuild KB cleanly.")
        if manifest.get("embedding_model") != self.cfg.retrieval.embedding_model:
            raise RuntimeError(
                f"KB embedding_model mismatch: index={manifest.get('embedding_model')} vs config={self.cfg.retrieval.embedding_model}"
            )
        if manifest.get("embeddings_sha256"):
            actual_emb_sha = hashlib.sha256(self.emb_path.read_bytes()).hexdigest()
            if actual_emb_sha != manifest["embeddings_sha256"]:
                raise RuntimeError("Dense embeddings.npy checksum mismatch against kb_manifest.json!")
        if manifest.get("chunk_ids_sha256"):
            actual_cids_sha = hashlib.sha256(self.chunk_ids_path.read_bytes()).hexdigest()
            if actual_cids_sha != manifest["chunk_ids_sha256"]:
                raise RuntimeError("chunk_ids.json checksum mismatch against kb_manifest.json!")

        embs = np.load(self.emb_path).astype(np.float32, copy=False)
        with open(self.chunk_ids_path, "r", encoding="utf-8") as f:
            cids: list[str] = json.load(f)

        db_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        if len(cids) != db_count or len(set(cids)) != len(cids) or embs.ndim != 2 or embs.shape[0] != len(cids):
            raise RuntimeError(
                f"Dense index row/uniqueness mismatch: embeddings={embs.shape}, chunk_ids={len(cids)}, sqlite_chunks={db_count}"
            )
        if int(manifest.get("embedding_dim", 0)) != int(embs.shape[1]):
            raise RuntimeError("Dense embedding dim mismatch against kb_manifest.json")
        if not np.isfinite(embs).all():
            raise RuntimeError("Dense embeddings contain NaN/Inf values!")

        self._embeddings = embs
        self._chunk_ids = cids

        rows = conn.execute(
            """
            SELECT c.chunk_id, a.source_id, a.published_day
            FROM chunks c
            JOIN articles a ON c.doc_id = a.doc_id
            """
        ).fetchall()
        meta_by_cid = {r["chunk_id"]: (r["source_id"], r["published_day"]) for r in rows}
        self._chunk_source_arr = np.array([meta_by_cid[c][0] for c in cids], dtype=object)
        self._chunk_day_arr = np.array([meta_by_cid[c][1] for c in cids], dtype=object)

    def build_from_corpus(self, corpus_path: Path | None = None, encode_dense: bool = True) -> KBStats:
        src_path = corpus_path or self.cfg.resolve_path(self.cfg.paths.raw_corpus)
        raw_bytes = src_path.read_bytes()
        corpus_sha = hashlib.sha256(raw_bytes).hexdigest()
        articles_raw = json.loads(raw_bytes.decode("utf-8"))
        build_id = uuid.uuid4().hex[:12]

        kb_dir = self.db_path.parent
        kb_dir.mkdir(parents=True, exist_ok=True)
        # Stage artifacts to temp files first so an interrupted build leaves existing KB intact
        tmp_db = kb_dir / f".{self.db_path.name}.{build_id}.tmp"
        tmp_emb = kb_dir / f".{self.emb_path.name}.{build_id}.tmp.npy"
        tmp_cids = kb_dir / f".{self.chunk_ids_path.name}.{build_id}.tmp"
        tmp_manifest = kb_dir / f".{self.manifest_path.name}.{build_id}.tmp"

        conn = sqlite3.connect(str(tmp_db))
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        cur.executescript(
            """
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE articles (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                author TEXT NOT NULL,
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                published_at TEXT NOT NULL,
                published_day TEXT NOT NULL,
                category TEXT NOT NULL,
                url TEXT NOT NULL,
                body TEXT NOT NULL,
                body_sha256 TEXT NOT NULL
            );

            CREATE TABLE chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                start INTEGER NOT NULL,
                end INTEGER NOT NULL,
                text TEXT NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES articles(doc_id)
            );

            CREATE INDEX idx_articles_source_id ON articles(source_id);
            CREATE INDEX idx_articles_published_day ON articles(published_day);
            CREATE INDEX idx_articles_url ON articles(url);
            CREATE INDEX idx_chunks_doc_id ON chunks(doc_id);

            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                chunk_id UNINDEXED,
                title,
                source,
                body,
                tokenize='porter unicode61'
            );
            """
        )

        chunk_ids: list[str] = []
        chunk_embed_texts: list[str] = []
        sources_seen: set[str] = set()

        for i, item in enumerate(articles_raw):
            doc_id = f"doc_{i:04d}"
            title = (item.get("title") or "").strip()
            author = (item.get("author") or "").strip()
            source = (item.get("source") or "").strip()
            source_id = normalize_source_id(source)
            sources_seen.add(source_id)
            published_at = (item.get("published_at") or "").strip()
            published_day = extract_published_day(published_at)
            category = (item.get("category") or "").strip()
            url = (item.get("url") or "").strip()
            body = item.get("body") or ""
            body_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()

            cur.execute(
                """
                INSERT INTO articles
                (doc_id, title, author, source, source_id, published_at, published_day, category, url, body, body_sha256)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, title, author, source, source_id, published_at, published_day, category, url, body, body_sha),
            )

            spans = chunk_article_body(
                body,
                target_words=self.cfg.retrieval.chunk_target_words,
                overlap_words=self.cfg.retrieval.chunk_overlap_words,
                max_chars=self.cfg.retrieval.chunk_max_chars,
            )
            for j, (st, ed) in enumerate(spans):
                chunk_id = f"{doc_id}_c{j:03d}"
                chunk_text = body[st:ed]
                cur.execute(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, chunk_index, start, end, text)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (chunk_id, doc_id, j, st, ed, chunk_text),
                )
                cur.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, title, source, body)
                    VALUES (?, ?, ?, ?)
                    """,
                    (chunk_id, title, source, chunk_text),
                )
                chunk_ids.append(chunk_id)
                header = f"{title} | {source} | {published_day}\n{chunk_text}"
                chunk_embed_texts.append(header)

        emb_dim = 0
        emb_sha = ""
        cids_sha = ""
        try:
            if encode_dense and chunk_embed_texts:
                self._ensure_models_loaded()
                with self._embed_lock:
                    embs = self._embedder.encode(
                        chunk_embed_texts,
                        batch_size=self.cfg.retrieval.batch_size,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    ).astype(np.float32)
                emb_dim = int(embs.shape[1])
                np.save(tmp_emb, embs)
                with open(tmp_cids, "w", encoding="utf-8") as f:
                    json.dump(chunk_ids, f)
                emb_sha = hashlib.sha256(tmp_emb.read_bytes()).hexdigest()
                cids_sha = hashlib.sha256(tmp_cids.read_bytes()).hexdigest()

            meta_items = {
                "build_id": build_id,
                "corpus_sha256": corpus_sha,
                "articles": str(len(articles_raw)),
                "chunks": str(len(chunk_ids)),
                "embedding_model": self.cfg.retrieval.embedding_model,
                "reranker_model": self.cfg.retrieval.reranker_model,
                "embedding_dim": str(emb_dim),
                "embeddings_sha256": emb_sha,
                "chunk_ids_sha256": cids_sha,
                "chunk_target_words": str(self.cfg.retrieval.chunk_target_words),
                "chunk_overlap_words": str(self.cfg.retrieval.chunk_overlap_words),
                "chunk_max_chars": str(self.cfg.retrieval.chunk_max_chars),
            }
            for k, v in meta_items.items():
                cur.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (k, v))

            conn.commit()
            conn.close()
            if encode_dense:
                tmp_manifest.write_text(json.dumps(meta_items, indent=2), encoding="utf-8")

            self.close()
            self._article_body_cache.clear()
            tmp_db.replace(self.db_path)
            if encode_dense and tmp_emb.exists() and tmp_cids.exists():
                tmp_emb.replace(self.emb_path)
                tmp_cids.replace(self.chunk_ids_path)
                tmp_manifest.replace(self.manifest_path)
            else:
                for stale in (self.emb_path, self.chunk_ids_path, self.manifest_path):
                    if stale.exists():
                        stale.unlink()
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            for tmp_f in (tmp_db, tmp_emb, tmp_cids, tmp_manifest):
                if tmp_f.exists():
                    try:
                        tmp_f.unlink()
                    except Exception:
                        pass
            raise

        self._load_and_verify_index(require_hybrid=(encode_dense and bool(chunk_embed_texts)))
        return KBStats(
            build_id=build_id,
            articles=len(articles_raw),
            chunks=len(chunk_ids),
            sources=len(sources_seen),
            embedding_dim=emb_dim,
            corpus_sha256=corpus_sha,
        )

    def list_sources(self) -> list[dict[str, str]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT DISTINCT source_id, source FROM articles ORDER BY source_id"
        ).fetchall()
        return [{"source_id": r["source_id"], "source": r["source"]} for r in rows]

    def resolve_source_ids(self, raw_sources: list[str]) -> list[str]:
        """Unambiguous source resolution: exact match first, else unique substring match."""
        if not raw_sources:
            return []
        known = [s["source_id"] for s in self.list_sources()]
        known_set = set(known)
        resolved: list[str] = []
        for s in raw_sources:
            norm = normalize_source_id(s)
            if not norm:
                continue
            if norm in known_set:
                resolved.append(norm)
            else:
                matches = [k for k in known if norm in k or k in norm]
                if len(matches) == 1:
                    resolved.append(matches[0])
        return list(dict.fromkeys(resolved))

    def _bm25_search(
        self, query: str, limit: int, filters: SearchFilters | None
    ) -> list[tuple[str, float]]:
        fts_expr = compile_fts_query(query)
        if not fts_expr:
            return []
        w_title, w_source, w_body = self.cfg.retrieval.bm25_weights
        where_clauses = ["chunks_fts MATCH ?"]
        params: list[Any] = [fts_expr]

        if filters:
            src_ids = self.resolve_source_ids(filters.source_ids)
            if filters.source_ids and not src_ids:
                return []
            if src_ids:
                placeholders = ",".join("?" for _ in src_ids)
                where_clauses.append(f"a.source_id IN ({placeholders})")
                params.extend(src_ids)
            if filters.published_from:
                where_clauses.append("a.published_day != '' AND a.published_day >= ?")
                params.append(filters.published_from)
            if filters.published_to:
                where_clauses.append("a.published_day != '' AND a.published_day < ?")
                params.append(filters.published_to)

        # FTS5 columns are (chunk_id UNINDEXED, title, source, body), so pass leading 0.0
        sql = f"""
            SELECT c.chunk_id, bm25(chunks_fts, 0.0, ?, ?, ?) AS score
            FROM chunks_fts
            JOIN chunks c ON chunks_fts.chunk_id = c.chunk_id
            JOIN articles a ON c.doc_id = a.doc_id
            WHERE {' AND '.join(where_clauses)}
            ORDER BY score ASC, c.chunk_id ASC
            LIMIT ?
        """
        full_params = [w_title, w_source, w_body, *params, limit]
        conn = self._get_conn()
        try:
            rows = conn.execute(sql, full_params).fetchall()
        except sqlite3.OperationalError as e:
            if "fts5: syntax error" in str(e).lower():
                return []
            raise
        return [(r["chunk_id"], float(r["score"])) for r in rows]

    def _dense_search(
        self, query: str, limit: int, filters: SearchFilters | None
    ) -> list[tuple[str, float]]:
        if self._embeddings is None or len(self._chunk_ids) == 0:
            return []
        self._ensure_models_loaded()
        q_text = f"{self.cfg.retrieval.bge_query_instruction}{query}"
        with self._embed_lock:
            q_vec = self._embedder.encode(
                [q_text],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )[0].astype(np.float32)

        valid_mask = np.ones(len(self._chunk_ids), dtype=bool)
        if filters and self._chunk_source_arr is not None and self._chunk_day_arr is not None:
            src_ids = set(self.resolve_source_ids(filters.source_ids))
            if filters.source_ids and not src_ids:
                return []
            if src_ids:
                valid_mask &= np.isin(self._chunk_source_arr, list(src_ids))
            if filters.published_from:
                valid_mask &= (self._chunk_day_arr != "") & (self._chunk_day_arr >= filters.published_from)
            if filters.published_to:
                valid_mask &= (self._chunk_day_arr != "") & (self._chunk_day_arr < filters.published_to)
            if not np.any(valid_mask):
                return []

        valid_indices = np.flatnonzero(valid_mask)
        sub_scores = self._embeddings[valid_indices] @ q_vec
        # Full deterministic sort (fast for ~8.5k chunks: <0.5ms) with chunk_id tie-break
        order = np.argsort(-sub_scores, kind="stable")[: min(limit, len(valid_indices))]
        results: list[tuple[str, float]] = []
        for pos in order:
            orig_idx = int(valid_indices[int(pos)])
            results.append((self._chunk_ids[orig_idx], float(sub_scores[int(pos)])))
        return results

    def _fetch_chunk_windows(self, chunk_ids: list[str]) -> dict[str, Window]:
        if not chunk_ids:
            return {}
        conn = self._get_conn()
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = conn.execute(
            f"""
            SELECT c.chunk_id, c.doc_id, c.start, c.end, c.text,
                   a.title, a.source, a.published_at, a.url
            FROM chunks c
            JOIN articles a ON c.doc_id = a.doc_id
            WHERE c.chunk_id IN ({placeholders})
            """,
            chunk_ids,
        ).fetchall()
        out: dict[str, Window] = {}
        for r in rows:
            out[r["chunk_id"]] = Window(
                window_id=r["chunk_id"],
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                start=int(r["start"]),
                end=int(r["end"]),
                text=r["text"],
                title=r["title"],
                source=r["source"],
                published_at=r["published_at"],
                url=r["url"],
                is_expanded=False,
            )
        return out

    def search_chunks(
        self,
        query: str,
        top_k: int = 4,
        filters: SearchFilters | None = None,
        use_rerank: bool = True,
    ) -> list[SearchHit]:
        """Hybrid retrieval: SQLite FTS5 BM25 + Local BGE Dense -> RRF -> Cross-Encoder Rerank + per-doc diversity."""
        top_k = max(1, min(12, top_k))
        bm25_hits = self._bm25_search(query, self.cfg.retrieval.bm25_candidates, filters)
        dense_hits = self._dense_search(query, self.cfg.retrieval.dense_candidates, filters)

        bm25_rank: dict[str, int] = {cid: r for r, (cid, _) in enumerate(bm25_hits, start=1)}
        bm25_score: dict[str, float] = {cid: sc for cid, sc in bm25_hits}
        dense_rank: dict[str, int] = {cid: r for r, (cid, _) in enumerate(dense_hits, start=1)}
        dense_score: dict[str, float] = {cid: sc for cid, sc in dense_hits}

        all_cids = list(dict.fromkeys([cid for cid, _ in bm25_hits] + [cid for cid, _ in dense_hits]))
        if not all_cids:
            return []

        rrf_k = self.cfg.retrieval.rrf_k
        fused: list[tuple[str, float]] = []
        for cid in all_cids:
            s = 0.0
            if cid in bm25_rank:
                s += 1.0 / (rrf_k + bm25_rank[cid])
            if cid in dense_rank:
                s += 1.0 / (rrf_k + dense_rank[cid])
            fused.append((cid, s))

        fused.sort(key=lambda x: (-x[1], x[0]))
        rrf_map = dict(fused)

        # Ensure top single-channel BM25/Dense hits are not crowded out of the CE pool by low-rank overlaps
        pool_size = max(top_k, self.cfg.retrieval.rerank_candidates)
        protected = [cid for cid, _ in bm25_hits[:4]] + [cid for cid, _ in dense_hits[:4]]
        pool_cids = list(dict.fromkeys(protected + [cid for cid, _ in fused]))[:pool_size]
        windows = self._fetch_chunk_windows(pool_cids)
        valid_cids = [cid for cid in pool_cids if cid in windows]

        rerank_scores: dict[str, float] = {}
        if use_rerank and self._reranker is not None and len(valid_cids) > 1:
            pairs = [
                (
                    query,
                    f"{windows[cid].title} | {windows[cid].source} | {windows[cid].published_at}\n{windows[cid].text}",
                )
                for cid in valid_cids
            ]
            with self._rerank_lock:
                ce_scores = self._reranker.predict(pairs, show_progress_bar=False)
            for cid, sc in zip(valid_cids, ce_scores):
                rerank_scores[cid] = float(sc)
            ranked_cids = sorted(
                valid_cids,
                key=lambda cid: (-rerank_scores[cid], -rrf_map.get(cid, 0.0), cid),
            )
        else:
            ranked_cids = sorted(valid_cids, key=lambda cid: (-rrf_map.get(cid, 0.0), cid))

        # Suppress overlapping/excessive chunks from the same doc while preserving distinct facts
        max_per_doc = self.cfg.retrieval.max_chunks_per_doc_in_topk
        chosen: list[str] = []
        doc_spans: dict[str, list[tuple[int, int]]] = {}
        overflow: list[str] = []
        for cid in ranked_cids:
            w = windows[cid]
            spans = doc_spans.get(w.doc_id, [])
            is_overlap = any(max(w.start, s) < min(w.end, e) for s, e in spans)
            if len(spans) < max_per_doc and not is_overlap:
                chosen.append(cid)
                doc_spans.setdefault(w.doc_id, []).append((w.start, w.end))
            else:
                overflow.append(cid)
            if len(chosen) >= top_k:
                break
        if len(chosen) < top_k:
            chosen.extend(overflow[: top_k - len(chosen)])

        hits: list[SearchHit] = []
        for rank, cid in enumerate(chosen, start=1):
            hits.append(
                SearchHit(
                    chunk_id=cid,
                    rank=rank,
                    bm25=bm25_score.get(cid),
                    dense_score=dense_score.get(cid),
                    rrf_score=round(rrf_map.get(cid, 0.0), 6),
                    rerank_score=round(rerank_scores[cid], 6) if cid in rerank_scores else None,
                    window=windows[cid],
                )
            )
        return hits

    def score_query_windows(self, query: str, windows: list[Window]) -> list[float] | None:
        """Score candidate windows against `query` on the exact same Cross-Encoder scale used by search_chunks."""
        if not windows or self._reranker is None:
            return None
        pairs = [
            (query, f"{w.title} | {w.source} | {w.published_at}\n{w.text}")
            for w in windows
        ]
        with self._rerank_lock:
            scores = self._reranker.predict(pairs, show_progress_bar=False)
        return [float(s) for s in scores]

    def read_article_window(self, chunk_id: str, before: int = 300, after: int = 300) -> Window | None:
        before = max(0, min(300, before))
        after = max(0, min(300, after))
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT c.chunk_id, c.doc_id, c.start, c.end,
                   a.title, a.source, a.published_at, a.url, a.body
            FROM chunks c
            JOIN articles a ON c.doc_id = a.doc_id
            WHERE c.chunk_id = ?
            """,
            (chunk_id,),
        ).fetchone()
        if row is None:
            return None
        body = row["body"]
        new_start = max(0, int(row["start"]) - before)
        new_end = min(len(body), int(row["end"]) + after)
        return Window(
            window_id=f"{chunk_id}_w{before}_{after}",
            chunk_id=chunk_id,
            doc_id=row["doc_id"],
            start=new_start,
            end=new_end,
            text=body[new_start:new_end],
            title=row["title"],
            source=row["source"],
            published_at=row["published_at"],
            url=row["url"],
            is_expanded=True,
        )

    def get_article_body(self, doc_id: str) -> str | None:
        if doc_id in self._article_body_cache:
            return self._article_body_cache[doc_id]
        conn = self._get_conn()
        row = conn.execute("SELECT body FROM articles WHERE doc_id = ?", (doc_id,)).fetchone()
        if row is None:
            return None
        self._article_body_cache[doc_id] = row["body"]
        return row["body"]

    def get_article_by_url(self, url: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT doc_id, title, source, published_at, url, body FROM articles WHERE url = ?",
            (url,),
        ).fetchone()
        return dict(row) if row else None

    @staticmethod
    def _find_all_whitespace_tolerant(haystack: str, needle: str) -> list[tuple[int, int]]:
        parts = _WS_RUN_RE.split(needle.strip())
        parts = [p for p in parts if p]
        if not parts:
            return []
        pattern = re.compile(r"(?=(" + r"\s+".join(re.escape(p) for p in parts) + r"))")
        return [(m.start(1), m.end(1)) for m in pattern.finditer(haystack)]

    @staticmethod
    def _find_whitespace_tolerant(haystack: str, needle: str) -> tuple[int, int] | None:
        """Match needle in haystack ignoring whitespace runs (newlines/multi-spaces), returning exact original span."""
        matches = LocalHybridStore._find_all_whitespace_tolerant(haystack, needle)
        if len(matches) != 1:
            return None
        return matches[0]

    def find_quote_spans_in_window(
        self, window: Window, raw_quote: str
    ) -> list[tuple[int, int, str]]:
        """Find all verbatim occurrences (0, 1, or >1) of raw_quote inside window, cross-checked against body."""
        quote = (raw_quote or "").strip()
        if not quote:
            return []

        quote_pairs = [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")]
        if quote not in window.text:
            for lq, rq in quote_pairs:
                if len(quote) >= 2 and quote[0] == lq and quote[-1] == rq:
                    stripped = quote[1:-1].strip()
                    if stripped in window.text or bool(self._find_all_whitespace_tolerant(window.text, stripped)):
                        quote = stripped
                        break

        local_spans: list[tuple[int, int]] = []
        pos = window.text.find(quote)
        while pos != -1:
            local_spans.append((pos, pos + len(quote)))
            pos = window.text.find(quote, pos + 1)
        if not local_spans:
            local_spans = self._find_all_whitespace_tolerant(window.text, quote)

        body = self.get_article_body(window.doc_id)
        if body is None:
            return []

        out: list[tuple[int, int, str]] = []
        for l_st, l_ed in local_spans:
            g_st = window.start + l_st
            g_ed = window.start + l_ed
            if g_st < 0 or g_ed > len(body) or g_ed > window.end or g_ed <= g_st:
                continue
            exact_original = body[g_st:g_ed]
            if exact_original != window.text[l_st:l_ed]:
                continue
            out.append((g_st, g_ed, exact_original))
        return out

    def verify_quote_in_window(
        self, window: Window, raw_quote: str
    ) -> tuple[int, int, str] | None:
        """Locate unique verbatim quote in window, cross-checked against article body."""
        spans = self.find_quote_spans_in_window(window, raw_quote)
        if len(spans) != 1:
            return None
        return spans[0]

    def verify_evidence_integrity(self, ev: Evidence) -> bool:
        body = self.get_article_body(ev.doc_id)
        if body is None:
            return False
        if ev.start < 0 or ev.end > len(body) or ev.end <= ev.start:
            return False
        return body[ev.start : ev.end] == ev.quote

    def close(self) -> None:
        self._conn_epoch += 1
        with self._conns_lock:
            for conn in self._all_conns:
                try:
                    conn.close()
                except Exception:
                    pass
            self._all_conns.clear()
        self._local.conn = None
