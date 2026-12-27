from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from multihop_rag.config import AppConfig
from multihop_rag.llm import DeepSeekJSONClient
from multihop_rag.pipeline import (
    LRUToolCache,
    RunRecord,
    run_multi_agent,
    run_single_agent,
    run_verifier_on_multi_agent,
)
from multihop_rag.store import LocalHybridStore

MODES = ("single_agent", "multi_agent", "multi_agent_verifier")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class RunLedger:
    """Transactional SQLite ledger enforcing UNIQUE(qid, mode) and atomic C->D pairing."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path), timeout=30.0)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS records (
                qid TEXT NOT NULL,
                mode TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (qid, mode)
            )
            """
        )
        self.conn.commit()

    def get(self, qid: str, mode: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT payload_json FROM records WHERE qid = ? AND mode = ?", (qid, mode)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def exists_map(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {m: set() for m in MODES}
        for qid, mode in self.conn.execute("SELECT qid, mode FROM records").fetchall():
            if mode in out:
                out[mode].add(qid)
        return out

    def put_once(self, qid: str, mode: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Atomically insert if absent, then return the committed canonical row (prevents C->D drift)."""
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.conn.execute(
                "INSERT OR IGNORE INTO records (qid, mode, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (qid, mode, json.dumps(payload, ensure_ascii=False), now),
            )
            row = self.conn.execute(
                "SELECT payload_json FROM records WHERE qid = ? AND mode = ?", (qid, mode)
            ).fetchone()
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return json.loads(row[0]) if row else payload

    def export_jsonl(self, run_dir: Path, target_qids: list[str]) -> None:
        for m in MODES:
            rows = []
            for qid in target_qids:
                item = self.get(qid, m)
                if item is not None:
                    rows.append(item)
            out_path = run_dir / f"{m}.jsonl"
            tmp_path = run_dir / f"{m}.jsonl.{os.getpid()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp_path.replace(out_path)

    def close(self) -> None:
        self.conn.close()


def _prompts_fingerprint() -> str:
    from multihop_rag import agents as ag

    blob = "\n---\n".join(
        [
            ag.PLANNER_SYSTEM,
            ag.WORKER_SYSTEM,
            ag.WRITER_SYSTEM,
            ag.VERIFIER_SYSTEM,
            ag.SINGLE_AGENT_SYSTEM,
        ]
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _manifest_fingerprint(
    cfg: AppConfig,
    split_name: str,
    questions: list[dict[str, Any]],
    kb_build_id: str,
) -> dict[str, Any]:
    qids = [q["qid"] for q in questions]
    split_canonical = "\n".join(json.dumps(q, sort_keys=True, ensure_ascii=False) for q in questions)
    return {
        "split_name": split_name,
        "split_sha256": hashlib.sha256(split_canonical.encode("utf-8")).hexdigest()[:16],
        "kb_build_id": kb_build_id,
        "prompts_sha256": _prompts_fingerprint(),
        "base_url": cfg.base_url,
        "target_qids_sha256": hashlib.sha256(",".join(qids).encode("utf-8")).hexdigest()[:16],
        "num_questions": len(qids),
        "llm": cfg.llm.model_dump(),
        "retrieval": cfg.retrieval.model_dump(),
        "budget": cfg.budget.model_dump(),
        "verifier": cfg.verifier.model_dump(),
    }


async def run_ablation(
    cfg: AppConfig,
    split_name: str,
    run_id: str,
    limit: int | None = None,
    question_concurrency: int = 2,
) -> Path:
    """Run balanced, transactional 3-way ablation: Single Agent (B) vs Multi-Agent (C) vs Multi-Agent+Verifier (D).

    - Frozen manifest prevents mixing different configs/splits/KB builds into the same run_id.
    - Isolated per-mode LRU caches + alternating order (B then C->D on even q, C->D then B on odd q).
    - Resuming D ALWAYS reloads the exact persisted Group C record from SQLite ledger (never re-runs C!).
    """
    splits_dir = cfg.resolve_path(cfg.paths.splits_dir)
    split_file = splits_dir / f"{split_name}.jsonl"
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}. Run `python -m multihop_eval split` first.")

    questions = load_jsonl(split_file)
    if limit is not None and limit > 0:
        questions = questions[:limit]
    target_qids = [q["qid"] for q in questions]

    store = LocalHybridStore(cfg, load_models=True, require_hybrid=True)
    run_dir = cfg.resolve_path(cfg.paths.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = run_dir / "manifest.json"
    fp = _manifest_fingerprint(cfg, split_name, questions, store.build_id)
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in (
            "split_name",
            "split_sha256",
            "kb_build_id",
            "prompts_sha256",
            "base_url",
            "target_qids_sha256",
            "llm",
            "retrieval",
            "budget",
            "verifier",
        ):
            if key in existing_manifest and existing_manifest.get(key) != fp.get(key):
                store.close()
                raise RuntimeError(
                    f"Frozen manifest mismatch for run_id={run_id} on field '{key}'. Use a new --run-id."
                )
    else:
        manifest = {
            "run_id": run_id,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "modes": list(MODES),
            "target_qids": target_qids,
            **fp,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    ledger = RunLedger(run_dir / "ledger.sqlite")
    done_by_mode = ledger.exists_map()

    llm = DeepSeekJSONClient(cfg)
    # Separate per-mode caches so multi_agent does not reuse single_agent hits
    sa_cache = LRUToolCache(maxsize=4096)
    ma_cache = LRUToolCache(maxsize=4096)
    db_lock = asyncio.Lock()
    q_sem = asyncio.Semaphore(max(1, question_concurrency))

    completed_count = 0
    total_q = len(questions)
    t_start = time.perf_counter()

    async def _run_b(qid: str, question: str) -> None:
        sa_rec = await run_single_agent(question, store, llm, cfg, cache=sa_cache)
        row = {"qid": qid, **sa_rec.to_dict(cfg.llm.model)}
        async with db_lock:
            ledger.put_once(qid, "single_agent", row)
            done_by_mode["single_agent"].add(qid)

    async def _run_cd(qid: str, question: str, need_ma: bool, need_mav: bool) -> None:
        committed_c: dict[str, Any] | None = None
        if need_ma:
            ma_rec = await run_multi_agent(question, store, llm, cfg, cache=ma_cache)
            row_c = {"qid": qid, **ma_rec.to_dict(cfg.llm.model)}
            async with db_lock:
                committed_c = ledger.put_once(qid, "multi_agent", row_c)
                done_by_mode["multi_agent"].add(qid)
        elif need_mav:
            async with db_lock:
                committed_c = ledger.get(qid, "multi_agent")
            if committed_c is None:
                raise RuntimeError(f"Missing persisted Group C record for qid={qid}")

        if need_mav and committed_c is not None:
            # Drive Group D from the committed canonical Group C row for fresh and resumed runs
            canonical_ma = RunRecord.from_persisted_dict(committed_c)
            mav_rec = await run_verifier_on_multi_agent(canonical_ma, store, llm, cfg)
            row_d = {"qid": qid, **mav_rec.to_dict(cfg.llm.model)}
            async with db_lock:
                ledger.put_once(qid, "multi_agent_verifier", row_d)
                done_by_mode["multi_agent_verifier"].add(qid)

    async def _process_one(q_idx: int, q_item: dict[str, Any]) -> None:
        nonlocal completed_count
        qid = q_item["qid"]
        question = q_item["query"]

        need_sa = qid not in done_by_mode["single_agent"]
        need_ma = qid not in done_by_mode["multi_agent"]
        need_mav = qid not in done_by_mode["multi_agent_verifier"]
        if not (need_sa or need_ma or need_mav):
            completed_count += 1
            return

        async with q_sem:
            # Alternate B vs C->D order on even/odd questions to balance cache/latency bias
            if q_idx % 2 == 0:
                if need_sa:
                    await _run_b(qid, question)
                if need_ma or need_mav:
                    await _run_cd(qid, question, need_ma, need_mav)
            else:
                if need_ma or need_mav:
                    await _run_cd(qid, question, need_ma, need_mav)
                if need_sa:
                    await _run_b(qid, question)

            async with db_lock:
                completed_count += 1
                if completed_count % 5 == 0 or completed_count == total_q:
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"[{run_id}] Progress: {completed_count}/{total_q} questions ({elapsed:.1f}s)",
                        flush=True,
                    )

    tasks: list[asyncio.Task[Any]] = []
    try:
        tasks = [asyncio.create_task(_process_one(idx, q)) for idx, q in enumerate(questions)]
        await asyncio.gather(*tasks)
    except Exception:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        try:
            await sa_cache.drain()
            await ma_cache.drain()
        finally:
            try:
                ledger.export_jsonl(run_dir, target_qids)
            finally:
                try:
                    ledger.close()
                finally:
                    try:
                        await llm.close()
                    finally:
                        store.close()

    return run_dir
