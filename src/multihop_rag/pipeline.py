from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import unicodedata
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from .agents import (
    run_planner,
    run_single_agent_step,
    run_verifier,
    run_worker,
    run_writer,
)
from .config import AppConfig
from .contracts import (
    Abstained,
    Answered,
    Candidate,
    Claim,
    Draft,
    DraftCandidate,
    DraftNoCandidate,
    Evidence,
    EvidenceRef,
    FinalResult,
    Need,
    Plan,
    RunError,
    SearchFilters,
    SearchHit,
    SingleAbstainAction,
    SingleAnswerAction,
    SingleReadWindowAction,
    SingleSearchAction,
    VerifierOut,
    Window,
    WriterCandidate,
    WriterDraftCandidate,
)
from .llm import DeepSeekJSONClient, LLMCallError, UsageStats
from .store import LocalHybridStore

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_OUTER_PUNCT_RE = re.compile(r"^[\s.,;:!?\"'`()\[\]]+|[\s.,;:!?\"'`()\[\]]+$")
_WS_RE = re.compile(r"\s+")

_ABSTAIN_DEFECT_TYPES = frozenset(
    {
        "missing_required_premise",
        "same_doc_conflation",
        "contradicted_by_evidence",
        "wrong_polarity_or_direction",
        "wrong_date_or_temporal_order",
        "wrong_entity_or_causal_attribution",
    }
)
_REPLACE_DEFECT_TYPES = frozenset(
    {
        "contradicted_by_evidence",
        "wrong_polarity_or_direction",
        "wrong_date_or_temporal_order",
        "wrong_entity_or_causal_attribution",
        "same_doc_conflation",
    }
)


def _norm_answer_canonical(text: str) -> str:
    t = unicodedata.normalize("NFC", (text or "")).strip().lower()
    t = _WS_RE.sub(" ", t)
    t = _OUTER_PUNCT_RE.sub("", t)
    return t


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))


class LRUToolCache:
    """Per-mode LRU cache for local KB tool calls keyed by exact raw query + build_id + filters."""

    def __init__(self, maxsize: int = 2048):
        self.maxsize = maxsize
        self._store: OrderedDict[str, Any] = OrderedDict()
        self._inflight: dict[str, asyncio.Future[Any]] = {}

    def get(self, key: str) -> Any | None:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def set(self, key: str, value: Any) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)

    async def drain(self) -> None:
        """Await any detached in-flight retrieval tasks before closing the store."""
        pending = list(self._inflight.values())
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


class BudgetController:
    """Hard per-question resource and wall-time deadline controller."""

    def __init__(self, cfg: AppConfig):
        b = cfg.budget
        self.max_searches = b.max_searches
        self.max_chunks = b.max_chunks
        self.max_window_reads = b.max_window_reads
        self.max_evidence = b.max_evidence
        self.max_llm_calls = b.max_llm_calls
        self.per_search_k_cap = b.per_search_k_cap
        self.max_wall_time_seconds = b.max_wall_time_seconds

        self.searches_used = 0
        self.chunks_requested = 0
        self.chunks_returned = 0
        self.window_reads_used = 0
        self.llm_calls_used = 0
        self.start_time = time.perf_counter()
        self.deadline = self.start_time + self.max_wall_time_seconds

    def elapsed(self) -> float:
        return time.perf_counter() - self.start_time

    def time_remaining(self) -> float:
        return max(0.0, self.deadline - time.perf_counter())

    def is_timed_out(self) -> bool:
        return time.perf_counter() >= self.deadline

    def remaining_chunk_slots(self) -> int:
        return max(0, self.max_chunks - self.chunks_requested)

    def can_search(self) -> bool:
        return (
            not self.is_timed_out()
            and self.searches_used < self.max_searches
            and self.remaining_chunk_slots() > 0
        )

    def reserve_search(self, requested_k: int) -> int:
        if not self.can_search():
            return 0
        allowed_k = min(requested_k, self.per_search_k_cap, self.remaining_chunk_slots())
        if allowed_k <= 0:
            return 0
        self.searches_used += 1
        self.chunks_requested += allowed_k
        return allowed_k

    def record_returned_chunks(self, count: int) -> None:
        self.chunks_returned += count

    def can_read_window(self) -> bool:
        return not self.is_timed_out() and self.window_reads_used < self.max_window_reads

    def consume_window_read(self) -> bool:
        if not self.can_read_window():
            return False
        self.window_reads_used += 1
        return True

    def remaining_llm_calls(self) -> int:
        return max(0, self.max_llm_calls - self.llm_calls_used)

    def can_call_llm(self, reserve_downstream: int = 0) -> bool:
        return (
            not self.is_timed_out()
            and (self.llm_calls_used + 1 + reserve_downstream) <= self.max_llm_calls
        )

    def reserve_llm_calls(self, count: int, reserve_downstream: int = 0) -> int:
        """Deterministically reserve up to `count` LLM slots before parallel execution."""
        if self.is_timed_out() or count <= 0:
            return 0
        avail = max(0, self.max_llm_calls - self.llm_calls_used - reserve_downstream)
        granted = min(count, avail)
        self.llm_calls_used += granted
        return granted

    def consume_llm_call(self) -> bool:
        if self.is_timed_out() or self.llm_calls_used >= self.max_llm_calls:
            return False
        self.llm_calls_used += 1
        return True

    def refund_llm_call(self) -> None:
        if self.llm_calls_used > 0:
            self.llm_calls_used -= 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "searches_used": self.searches_used,
            "chunks_requested": self.chunks_requested,
            "chunks_returned": self.chunks_returned,
            "window_reads_used": self.window_reads_used,
            "llm_calls_used": self.llm_calls_used,
            "elapsed_seconds": round(self.elapsed(), 3),
        }


def compute_upstream_sha256(plan: Plan | None, evidence: list[Evidence], draft: Draft | None) -> str:
    payload = {
        "plan": plan.model_dump() if plan else None,
        "evidence": [e.model_dump() for e in evidence],
        "draft": draft.model_dump() if draft else None,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class RunRecord:
    mode: str  # single_agent | multi_agent | multi_agent_verifier
    question: str
    trace_id: str
    result: FinalResult
    usage: UsageStats = field(default_factory=UsageStats)
    budget: dict[str, Any] = field(default_factory=dict)
    plan: Plan | None = None
    retrieved_windows: list[Window] = field(default_factory=list)
    visible_windows: list[dict[str, Any]] = field(default_factory=list)
    hidden_anchor_eids: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    verifier_promoted_eids: list[str] = field(default_factory=list)
    draft: Draft | None = None
    verifier_out: dict[str, Any] | None = None
    verifier_decision: str | None = None
    parent_c_trace_id: str | None = None
    upstream_sha256: str | None = None
    quotes_submitted: int = 0
    quotes_verified: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    wall_time_ms: float = 0.0

    def to_dict(self, model: str) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "question": self.question,
            "trace_id": self.trace_id,
            "result": self.result.model_dump(),
            "usage": self.usage.to_dict(model),
            "budget": self.budget,
            "plan": self.plan.model_dump() if self.plan else None,
            "retrieved_doc_ids": list(dict.fromkeys(w.doc_id for w in self.retrieved_windows)),
            "retrieved_chunk_ids": [w.window_id for w in self.retrieved_windows],
            "retrieved_windows": [
                {
                    "window_id": w.window_id,
                    "chunk_id": w.chunk_id,
                    "doc_id": w.doc_id,
                    "start": w.start,
                    "end": w.end,
                    "url": w.url,
                    "title": w.title,
                    "source": w.source,
                    "published_at": w.published_at,
                    "is_expanded": w.is_expanded,
                }
                for w in self.retrieved_windows
            ],
            "visible_windows": [
                {k: v for k, v in vw.items() if k != "text"} for vw in self.visible_windows
            ],
            "hidden_anchor_eids": list(self.hidden_anchor_eids),
            "evidence": [e.model_dump() for e in self.evidence],
            "verifier_promoted_eids": list(self.verifier_promoted_eids),
            "draft": self.draft.model_dump() if self.draft else None,
            "verifier_out": self.verifier_out,
            "verifier_decision": self.verifier_decision,
            "parent_c_trace_id": self.parent_c_trace_id,
            "upstream_sha256": self.upstream_sha256,
            "quotes_submitted": self.quotes_submitted,
            "quotes_verified": self.quotes_verified,
            "events": self.events,
            "wall_time_ms": round(self.wall_time_ms, 1),
        }

    @classmethod
    def from_persisted_dict(cls, data: dict[str, Any]) -> "RunRecord":
        """Rehydrate a persisted Group C RunRecord cleanly for paired Group D resume."""
        res_d = data["result"]
        st = res_d["status"]
        if st == "answered":
            result: FinalResult = Answered.model_validate(res_d)
        elif st == "abstained":
            result = Abstained.model_validate(res_d)
        else:
            result = RunError.model_validate(res_d)

        u_d = data.get("usage", {})
        usage = UsageStats(
            prompt_tokens=int(u_d.get("prompt_tokens", 0)),
            completion_tokens=int(u_d.get("completion_tokens", 0)),
            cached_tokens=int(u_d.get("cached_tokens", 0)),
            logical_calls=int(u_d.get("logical_calls", 0)),
            raw_attempts=int(u_d.get("raw_attempts", 0)),
            retries=int(u_d.get("retries", 0)),
            latency_ms=float(u_d.get("latency_ms", 0.0)),
            model_seen=str(u_d.get("model_seen", "")),
        )

        plan = Plan.model_validate(data["plan"]) if data.get("plan") else None
        evidence = [Evidence.model_validate(e) for e in data.get("evidence", [])]

        draft: Draft | None = None
        if data.get("draft"):
            if data["draft"]["status"] == "candidate":
                draft = DraftCandidate.model_validate(data["draft"])
            else:
                draft = DraftNoCandidate.model_validate(data["draft"])

        windows = [
            Window(
                window_id=w["window_id"],
                chunk_id=w.get("chunk_id", w["window_id"]),
                doc_id=w["doc_id"],
                start=int(w["start"]),
                end=int(w["end"]),
                text="(persisted)",
                title=w.get("title", ""),
                source=w.get("source", ""),
                published_at=w.get("published_at", ""),
                url=w.get("url", ""),
                is_expanded=bool(w.get("is_expanded", False)),
            )
            for w in data.get("retrieved_windows", [])
        ]

        return cls(
            mode=data["mode"],
            question=data["question"],
            trace_id=data["trace_id"],
            result=result,
            usage=usage,
            budget=dict(data.get("budget", {})),
            plan=plan,
            retrieved_windows=windows,
            visible_windows=[dict(vw) for vw in data.get("visible_windows", [])],
            hidden_anchor_eids=list(data.get("hidden_anchor_eids", [])),
            evidence=evidence,
            verifier_promoted_eids=list(data.get("verifier_promoted_eids", [])),
            draft=draft,
            verifier_out=data.get("verifier_out"),
            verifier_decision=data.get("verifier_decision"),
            parent_c_trace_id=data.get("parent_c_trace_id"),
            upstream_sha256=data.get("upstream_sha256"),
            quotes_submitted=int(data.get("quotes_submitted", 0)),
            quotes_verified=int(data.get("quotes_verified", 0)),
            events=list(data.get("events", [])),
            wall_time_ms=float(data.get("wall_time_ms", 0.0)),
        )


def _search_cache_key(build_id: str, query: str, top_k: int, filters: SearchFilters | None) -> str:
    # Preserve exact raw query casing so embedding/reranker inputs match cache key 1-to-1
    if filters is not None:
        norm_f = json.dumps(
            {
                "source_ids": sorted(filters.source_ids),
                "published_from": filters.published_from,
                "published_to": filters.published_to,
            },
            sort_keys=True,
        )
    else:
        norm_f = "null"
    return f"search|{build_id}|{query}|{top_k}|{norm_f}"


async def _cached_search(
    store: LocalHybridStore,
    cache: LRUToolCache,
    query: str,
    top_k: int,
    filters: SearchFilters | None,
    timeout: float,
) -> tuple[list[SearchHit], bool]:
    key = _search_cache_key(store.build_id, query, top_k, filters)
    hit = cache.get(key)
    if hit is not None:
        return hit, True

    task = cache._inflight.get(key)
    is_owner = False
    if task is None:
        # Detach the shared task from the first caller's deadline so a single timeout
        # or cancellation does not block or fail concurrent waiters.
        async def _do_search() -> list[SearchHit]:
            try:
                res = await asyncio.to_thread(store.search_chunks, query, top_k, filters, True)
                cache.set(key, res)
                return res
            finally:
                cache._inflight.pop(key, None)

        task = asyncio.create_task(_do_search())
        # Consume exception if all waiters time out before the task fails
        task.add_done_callback(lambda t: t.exception() if (not t.cancelled() and t.exception() is not None) else None)
        cache._inflight[key] = task
        is_owner = True

    results = await asyncio.wait_for(asyncio.shield(task), timeout=max(0.1, timeout))
    return results, (not is_owner)


async def _cached_read_window(
    store: LocalHybridStore,
    cache: LRUToolCache,
    chunk_id: str,
    before: int,
    after: int,
    timeout: float,
) -> tuple[Window | None, bool]:
    key = f"win|{store.build_id}|{chunk_id}|{before}|{after}"
    hit = cache.get(key)
    if hit is not None:
        return hit, True
    win = await asyncio.wait_for(
        asyncio.to_thread(store.read_article_window, chunk_id, before, after),
        timeout=max(0.1, timeout),
    )
    cache.set(key, win)
    return win, False


def _merge_evidence(
    existing: list[Evidence],
    new_items: list[tuple[str, Window, int, int, str]],
    max_evidence: int,
) -> tuple[list[Evidence], set[str]]:
    """Deduplicate verified evidence by (doc_id, start, end) and return (evidence_list, retained_need_ids)."""
    by_span: dict[tuple[str, int, int], Evidence] = {
        (e.doc_id, e.start, e.end): e for e in existing
    }
    ordered = list(existing)
    retained_needs: set[str] = {nid for e in ordered for nid in e.need_ids}

    for need_id, win, st, ed, quote in new_items:
        span_key = (win.doc_id, st, ed)
        if span_key in by_span:
            ev = by_span[span_key]
            if need_id and need_id not in ev.need_ids:
                ev.need_ids.append(need_id)
                retained_needs.add(need_id)
            continue
        if len(ordered) >= max_evidence:
            continue
        e_id = f"E{len(ordered) + 1}"
        ev = Evidence(
            e_id=e_id,
            doc_id=win.doc_id,
            start=st,
            end=ed,
            quote=quote,
            title=win.title,
            source=win.source,
            published_at=win.published_at,
            url=win.url,
            need_ids=[need_id] if need_id else [],
        )
        by_span[span_key] = ev
        ordered.append(ev)
        if need_id:
            retained_needs.add(need_id)
    return ordered, retained_needs


def verify_candidate_deterministic(
    candidate: Candidate,
    evidence: list[Evidence],
    store: LocalHybridStore,
) -> list[str]:
    """Deterministic Python checks shared across B/C/D: valid e_ids + exact body[start:end] == quote."""
    errors: list[str] = []
    ev_map = {e.e_id: e for e in evidence}
    if not candidate.answer.strip():
        errors.append("empty_answer")
    if not candidate.claims:
        errors.append("empty_claims")
    for idx, claim in enumerate(candidate.claims, start=1):
        if not claim.e_ids:
            errors.append(f"claim_{idx}_no_citations")
        for eid in claim.e_ids:
            if eid not in ev_map:
                errors.append(f"claim_{idx}_unknown_eid:{eid}")
            elif not store.verify_evidence_integrity(ev_map[eid]):
                errors.append(f"claim_{idx}_integrity_failed:{eid}")
    return errors


def _clip_window_preserving_spans(
    win: Window,
    intact_spans: list[tuple[int, int]],
    max_tokens: int,
    store: LocalHybridStore,
) -> Window | None:
    """Clip a window on whitespace boundaries around intact Worker spans while keeping exact doc offsets."""
    if _estimate_tokens(win.text) <= max_tokens:
        return win
    body = store.get_article_body(win.doc_id)
    if body is None or body[win.start : win.end] != win.text:
        return None

    # Determine mandatory inner span covering all intact Worker quotes inside this window
    inside = [(s, e) for s, e in intact_spans if win.start <= s and e <= win.end]
    if inside:
        req_st = min(s for s, _ in inside)
        req_ed = max(e for _, e in inside)
        req_text = body[req_st:req_ed]
        if _estimate_tokens(req_text) > max_tokens:
            return None
    else:
        req_st = win.start
        req_ed = win.start

    # Approximate character budget proportional to token budget
    cur_toks = max(1, _estimate_tokens(win.text))
    target_chars = max(len(body[req_st:req_ed]), int(len(win.text) * (max_tokens / cur_toks) * 0.9))
    extra = max(0, target_chars - (req_ed - req_st))
    left_pad = extra // 2
    right_pad = extra - left_pad

    new_st = max(win.start, req_st - left_pad)
    new_ed = min(win.end, req_ed + right_pad)
    # Redistribute unused slack to the other side
    if new_st == win.start:
        new_ed = min(win.end, new_st + target_chars)
    elif new_ed == win.end:
        new_st = max(win.start, new_ed - target_chars)

    # Snap outward/inward to clean whitespace boundaries without ever cutting an intact span
    if new_st > win.start:
        ws_pos = body.find(" ", new_st, req_st if inside else new_ed)
        if ws_pos != -1 and (not inside or ws_pos + 1 <= req_st):
            new_st = ws_pos + 1
    if new_ed < win.end:
        ws_pos = body.rfind(" ", req_ed if inside else new_st, new_ed)
        if ws_pos != -1 and (not inside or ws_pos >= req_ed):
            new_ed = ws_pos

    if new_ed <= new_st:
        return None
    clipped_text = body[new_st:new_ed]
    # Trim right/left token-by-token if estimate still slightly exceeds max_tokens
    while _estimate_tokens(clipped_text) > max_tokens:
        trimmed = False
        if not inside or new_ed > req_ed:
            ws_pos = body.rfind(" ", req_ed if inside else new_st, new_ed - 1)
            if ws_pos != -1 and ws_pos > new_st and (not inside or ws_pos >= req_ed):
                new_ed = ws_pos
                trimmed = True
        if not trimmed and inside and new_st < req_st:
            ws_pos = body.find(" ", new_st + 1, req_st)
            if ws_pos != -1 and ws_pos + 1 <= req_st:
                new_st = ws_pos + 1
                trimmed = True
        if not trimmed:
            return None
        clipped_text = body[new_st:new_ed]

    return Window(
        window_id=win.window_id,
        chunk_id=win.chunk_id,
        doc_id=win.doc_id,
        start=new_st,
        end=new_ed,
        text=clipped_text,
        title=win.title,
        source=win.source,
        published_at=win.published_at,
        url=win.url,
        is_expanded=win.is_expanded,
    )


def _render_visible_window_payload(w: Window, role: str, covered_need_ids: list[str]) -> dict[str, Any]:
    return {
        "window_id": w.window_id,
        "chunk_id": w.chunk_id,
        "doc_id": w.doc_id,
        "start": w.start,
        "end": w.end,
        "title": w.title,
        "source": w.source,
        "published_at": w.published_at,
        "url": w.url,
        "is_expanded": w.is_expanded,
        "role": role,
        "covered_need_ids": list(covered_need_ids),
        "text": w.text,
    }


def _rendered_evidence_context_tokens(evidence: list[Evidence], packed_entries: list[dict[str, Any]]) -> int:
    """Count tokens across the ENTIRE rendered evidence + windows context block (including repeated quote text)."""
    ev_block = [
        {
            "e_id": e.e_id,
            "doc_id": e.doc_id,
            "title": e.title,
            "source": e.source,
            "published_at": e.published_at,
            "need_ids": e.need_ids,
            "quote": e.quote,
        }
        for e in evidence
    ]
    win_block = [
        {
            "window_id": p["window"].window_id,
            "doc_id": p["window"].doc_id,
            "title": p["window"].title,
            "source": p["window"].source,
            "published_at": p["window"].published_at,
            "role": p["role"],
            "covered_need_ids": p["covered_need_ids"],
            "text": p["window"].text,
        }
        for p in packed_entries
    ]
    return _estimate_tokens(json.dumps({"evidence": ev_block, "windows": win_block}, ensure_ascii=False))


def _pack_visible_context(
    plan: Plan,
    evidence: list[Evidence],
    windows_by_need: dict[str, list[Window]],
    retrieved_windows: list[Window],
    rerank_by_span: dict[tuple[str, int, int], float],
    store: LocalHybridStore,
    max_windows: int = 6,
    max_tokens: int = 2400,
    dedicated_spans_by_need: dict[str, set[tuple[str, int, int]]] | None = None,
) -> tuple[list[Evidence], list[Window], list[dict[str, Any]], list[str], dict[str, Any]]:
    """Coverage-first context packing and anchor-gated rescue under global window and token caps.

    1. Deduplicate candidate windows by canonical `(doc_id, start, end)`.
    2. Pack Worker parent windows greedily for maximum distinct-need coverage first (tie-break: rerank_score, window_id).
    3. Anchor-gated rescue (caller guarantees len(evidence) >= 1): consider top-1 ranked window per Worker-uncovered need;
       reuse if already visible (0 slots), otherwise add if slots remain.
    4. Fill remaining slots up to `max_windows` with remaining Worker parent windows.
    5. Enforce `max_tokens` across the rendered evidence+windows block: clip oversized windows around intact spans first,
       then drop lowest-priority windows; hide any anchor `E_id` whose parent window was forced out and log separately.
    """
    # Deduplicate retrieved windows by (doc_id, start, end)
    canon_windows: dict[tuple[str, int, int], Window] = {}
    for w in retrieved_windows:
        key = (w.doc_id, w.start, w.end)
        if key not in canon_windows:
            canon_windows[key] = w

    def _win_score(w: Window) -> float:
        return rerank_by_span.get((w.doc_id, w.start, w.end), -1e9)

    # Map each canonical window -> enclosed Worker evidence items & their covered need_ids
    win_to_ev: dict[tuple[str, int, int], list[Evidence]] = {}
    win_to_needs: dict[tuple[str, int, int], set[str]] = {}
    for key, w in canon_windows.items():
        enclosed = [e for e in evidence if e.doc_id == w.doc_id and w.start <= e.start and e.end <= w.end]
        if enclosed:
            win_to_ev[key] = enclosed
            win_to_needs[key] = {nid for e in enclosed for nid in e.need_ids}

    worker_covered_needs = {nid for e in evidence for nid in e.need_ids}
    selected_keys: list[tuple[str, int, int]] = []
    selected_map: dict[tuple[str, int, int], dict[str, Any]] = {}

    # Step A: Greedy coverage-first packing of parent windows
    uncovered_worker_needs = set(worker_covered_needs)
    parent_keys = list(win_to_ev.keys())
    while uncovered_worker_needs and len(selected_keys) < max_windows:
        best_key: tuple[str, int, int] | None = None
        best_rank_tuple: tuple[int, float, str] | None = None
        for key in parent_keys:
            if key in selected_map:
                continue
            gain = len(win_to_needs[key] & uncovered_worker_needs)
            if gain <= 0:
                continue
            w = canon_windows[key]
            # Maximize gain, then maximize rerank_score, then lexicographically smallest window_id
            rank_t = (gain, _win_score(w), w.window_id)
            if best_key is None or (
                rank_t[0] > best_rank_tuple[0]  # type: ignore[index]
                or (rank_t[0] == best_rank_tuple[0] and rank_t[1] > best_rank_tuple[1])  # type: ignore[index]
                or (
                    rank_t[0] == best_rank_tuple[0]  # type: ignore[index]
                    and rank_t[1] == best_rank_tuple[1]  # type: ignore[index]
                    and rank_t[2] < best_rank_tuple[2]  # type: ignore[index]
                )
            ):
                best_key = key
                best_rank_tuple = rank_t
        if best_key is None:
            break
        selected_keys.append(best_key)
        selected_map[best_key] = {
            "key": best_key,
            "window": canon_windows[best_key],
            "role": "parent",
            "priority": 0,
            "covered_need_ids": sorted(win_to_needs[best_key]),
        }
        uncovered_worker_needs -= win_to_needs[best_key]

    # Step B: anchor-gated rescue (top-1 reranked window per uncovered need)
    rescue_reused = 0
    rescue_added = 0
    ded_map = dedicated_spans_by_need or {}
    for need in plan.needs:
        if need.id in worker_covered_needs:
            continue
        cands_for_need = windows_by_need.get(need.id, [])
        if not cands_for_need:
            continue
        # Deduplicate by canonical span and score on a comparable Cross-Encoder scale against need.requirement
        uniq_cands: dict[tuple[str, int, int], Window] = {}
        for w in cands_for_need:
            uniq_cands.setdefault((w.doc_id, w.start, w.end), w)
        cand_keys = list(uniq_cands.keys())
        cand_wins = [uniq_cands[k] for k in cand_keys]
        ce_scores = store.score_query_windows(need.requirement, cand_wins) if store is not None else None
        score_for_key = {
            k: (ce_scores[i] if ce_scores is not None else _win_score(cand_wins[i]))
            for i, k in enumerate(cand_keys)
        }
        ded_spans = ded_map.get(need.id, set())
        top_key = sorted(
            cand_keys,
            key=lambda k: (
                -score_for_key[k],
                0 if k in ded_spans else 1,
                0 if uniq_cands[k].start > 0 else 1,
                uniq_cands[k].window_id,
            ),
        )[0]
        if top_key in selected_map:
            rescue_reused += 1
            if need.id not in selected_map[top_key]["covered_need_ids"]:
                selected_map[top_key]["covered_need_ids"].append(need.id)
        elif len(selected_keys) < max_windows:
            rescue_added += 1
            selected_keys.append(top_key)
            selected_map[top_key] = {
                "key": top_key,
                "window": uniq_cands[top_key],
                "role": "rescue",
                "priority": 1,
                "covered_need_ids": [need.id],
            }

    # Step C: Fill remaining slots up to max_windows with remaining parent windows
    covered_eids = {
        e.e_id for k in selected_keys for e in win_to_ev.get(k, [])
    }
    remaining_parents = [k for k in parent_keys if k not in selected_map]
    # Prefer parent windows covering evidence cards not yet enclosed, then highest rerank score
    remaining_parents.sort(
        key=lambda k: (
            -sum(1 for e in win_to_ev[k] if e.e_id not in covered_eids),
            -_win_score(canon_windows[k]),
            canon_windows[k].window_id,
        )
    )
    for k in remaining_parents:
        if len(selected_keys) >= max_windows:
            break
        selected_keys.append(k)
        selected_map[k] = {
            "key": k,
            "window": canon_windows[k],
            "role": "parent",
            "priority": 2,
            "covered_need_ids": sorted(win_to_needs[k]),
        }
        covered_eids.update(e.e_id for e in win_to_ev[k])

    # Step C2: fill remaining unused slots up to max_windows with at most one CE-ranked
    # unquoted window per need (priority=3 so dropped first under token cap)
    context_added = 0
    if len(selected_keys) < max_windows:
        extra_candidates: list[tuple[float, int, int, str, tuple[str, int, int], Window, str]] = []
        for need in plan.needs:
            cands_for_need = windows_by_need.get(need.id, [])
            uniq_unselected: dict[tuple[str, int, int], Window] = {}
            for w in cands_for_need:
                sk = (w.doc_id, w.start, w.end)
                if sk not in selected_map:
                    uniq_unselected.setdefault(sk, w)
            if not uniq_unselected:
                continue
            u_keys = list(uniq_unselected.keys())
            u_wins = [uniq_unselected[k] for k in u_keys]
            ce_scores = store.score_query_windows(need.requirement, u_wins) if store is not None else None
            ded_spans = ded_map.get(need.id, set())
            best_i = max(
                range(len(u_keys)),
                key=lambda i: (
                    ce_scores[i] if ce_scores is not None else _win_score(u_wins[i]),
                    1 if u_keys[i] in ded_spans else 0,
                    1 if u_wins[i].start > 0 else 0,
                ),
            )
            bk = u_keys[best_i]
            bw = u_wins[best_i]
            bsc = ce_scores[best_i] if ce_scores is not None else _win_score(bw)
            extra_candidates.append(
                (bsc, 1 if bk in ded_spans else 0, 1 if bw.start > 0 else 0, bw.window_id, bk, bw, need.id)
            )
        extra_candidates.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
        for _, _, _, _, bk, bw, nid in extra_candidates:
            if len(selected_keys) >= max_windows:
                break
            if bk in selected_map:
                continue
            selected_keys.append(bk)
            selected_map[bk] = {
                "key": bk,
                "window": bw,
                "role": "context",
                "priority": 3,
                "covered_need_ids": [nid],
            }
            context_added += 1

    packed = [selected_map[k] for k in selected_keys]
    clipped_count = 0

    def _active_evidence(entries: list[dict[str, Any]]) -> tuple[list[Evidence], list[str]]:
        if not entries:
            return [], [e.e_id for e in evidence]
        vis: list[Evidence] = []
        omitted: list[str] = []
        for e in evidence:
            if any(
                p["window"].doc_id == e.doc_id and p["window"].start <= e.start and e.end <= p["window"].end
                for p in entries
            ):
                vis.append(e)
            else:
                omitted.append(e.e_id)
        return vis, omitted

    # Step D: Enforce rendered evidence-context token budget (<= max_tokens)
    vis_ev, omitted_eids = _active_evidence(packed)
    cur_tokens = _rendered_evidence_context_tokens(vis_ev, packed)

    # D1: Try clipping longest windows around intact Worker spans first
    while cur_tokens > max_tokens and packed:
        excess = cur_tokens - max_tokens
        # Pick the longest window that can be trimmed
        longest_idx = max(range(len(packed)), key=lambda i: _estimate_tokens(packed[i]["window"].text))
        entry = packed[longest_idx]
        w = entry["window"]
        w_toks = _estimate_tokens(w.text)
        intact = [(e.start, e.end) for e in vis_ev if e.doc_id == w.doc_id and w.start <= e.start and e.end <= w.end]
        target_w_toks = max(40, w_toks - excess - 15)
        clipped = _clip_window_preserving_spans(w, intact, target_w_toks, store)
        if clipped is not None and _estimate_tokens(clipped.text) < w_toks:
            entry["window"] = clipped
            clipped_count += 1
            vis_ev, omitted_eids = _active_evidence(packed)
            cur_tokens = _rendered_evidence_context_tokens(vis_ev, packed)
            continue

        # D2: Cannot clip further -> drop lowest-priority window (priority 2 -> 1 -> 0)
        drop_idx = max(range(len(packed)), key=lambda i: (packed[i]["priority"], i))
        packed.pop(drop_idx)
        vis_ev, omitted_eids = _active_evidence(packed)
        cur_tokens = _rendered_evidence_context_tokens(vis_ev, packed)

    omitted_set = set(omitted_eids)
    omitted_needs = sorted({nid for e in evidence if e.e_id in omitted_set for nid in e.need_ids})
    retained_needs = {nid for e in vis_ev for nid in e.need_ids}
    omitted_only_needs = [nid for nid in omitted_needs if nid not in retained_needs]

    packed_windows = [p["window"] for p in packed]
    packed_payloads = [_render_visible_window_payload(p["window"], p["role"], p["covered_need_ids"]) for p in packed]
    meta = {
        "visible_window_count": len(packed),
        "parent_window_count": sum(1 for p in packed if p["role"] == "parent"),
        "rescue_window_count": sum(1 for p in packed if p["role"] == "rescue"),
        "context_window_count": sum(1 for p in packed if p["role"] == "context"),
        "rescue_reused_existing": rescue_reused,
        "rescue_added_new": rescue_added,
        "context_added_new": context_added,
        "clipped_windows": clipped_count,
        "rendered_context_tokens": cur_tokens,
        "omitted_anchor_eids": omitted_eids,
        "omitted_anchor_only_needs": omitted_only_needs,
    }
    return vis_ev, packed_windows, packed_payloads, omitted_eids, meta


def _rehydrate_visible_windows(
    visible_meta: list[dict[str, Any]],
    store: LocalHybridStore,
) -> tuple[list[Window], list[dict[str, Any]]]:
    """Rehydrate exact Window texts from KB offsets so fresh and resumed Group D see identical windows."""
    wins: list[Window] = []
    payloads: list[dict[str, Any]] = []
    for item in visible_meta:
        doc_id = item["doc_id"]
        st = int(item["start"])
        ed = int(item["end"])
        text = item.get("text")
        if not text or text == "(persisted)":
            body = store.get_article_body(doc_id)
            if body is None or st < 0 or ed > len(body) or ed <= st:
                continue
            text = body[st:ed]
        w = Window(
            window_id=item["window_id"],
            chunk_id=item.get("chunk_id", item["window_id"]),
            doc_id=doc_id,
            start=st,
            end=ed,
            text=text,
            title=item.get("title", ""),
            source=item.get("source", ""),
            published_at=item.get("published_at", ""),
            url=item.get("url", ""),
            is_expanded=bool(item.get("is_expanded", False)),
        )
        wins.append(w)
        payloads.append(
            {
                "window_id": w.window_id,
                "doc_id": w.doc_id,
                "title": w.title,
                "source": w.source,
                "published_at": w.published_at,
                "role": item.get("role", "parent"),
                "covered_need_ids": list(item.get("covered_need_ids", [])),
                "text": w.text,
            }
        )
    return wins, payloads


def _resolve_evidence_refs(
    refs: list[EvidenceRef],
    visible_ev_ids: set[str],
    visible_windows_map: dict[str, Window],
    temp_evidence: list[Evidence],
    max_evidence: int,
    store: LocalHybridStore,
    tag_need_id: str,
    allow_promote: bool = True,
) -> tuple[list[str], list[str], int, int, list[dict[str, Any]]]:
    """Resolve unified EvidenceRefs against visible evidence & visible windows into a temporary evidence copy.

    Returns (resolved_eids, newly_promoted_eids, inline_submitted, inline_verified, diagnostics).
    """
    resolved_eids: list[str] = []
    promoted_eids: list[str] = []
    inline_submitted = 0
    inline_verified = 0
    diags: list[dict[str, Any]] = []

    for ref in refs:
        if ref.e_id is not None:
            if ref.e_id in visible_ev_ids:
                if ref.e_id not in resolved_eids:
                    resolved_eids.append(ref.e_id)
            else:
                diags.append({"status": "rejected", "reason": "unknown_or_hidden_eid", "e_id": ref.e_id})
            continue

        inline_submitted += 1
        assert ref.window_id is not None and ref.quote is not None
        win, st, ed, exact_q, diag = _verify_quote_in_visible_windows(
            ref.window_id, ref.quote, visible_windows_map, store
        )
        if diag["status"] != "exact_match":
            diags.append(diag)
        if win is None:
            continue
        inline_verified += 1

        # Check if exact span already exists in temp_evidence (dedup by doc_id, start, end)
        existing_ev = next((e for e in temp_evidence if e.doc_id == win.doc_id and e.start == st and e.end == ed), None)
        if existing_ev is not None:
            if existing_ev.e_id in visible_ev_ids or existing_ev.e_id in promoted_eids:
                if existing_ev.e_id not in resolved_eids:
                    resolved_eids.append(existing_ev.e_id)
            else:
                # Span existed only in a hidden anchor -> cannot expose hidden e_id
                diags.append({"status": "rejected", "reason": "span_belongs_to_hidden_anchor", "e_id": existing_ev.e_id})
            continue

        if not allow_promote:
            # Read-only verification succeeded (for premise/defect audit checks without mutating evidence store)
            resolved_eids.append(f"INLINE:{win.doc_id}:{st}:{ed}")
            continue

        if len(temp_evidence) >= max_evidence:
            diags.append({"status": "rejected", "reason": "max_evidence_cap_reached"})
            continue

        new_eid = f"E{len(temp_evidence) + 1}"
        new_ev = Evidence(
            e_id=new_eid,
            doc_id=win.doc_id,
            start=st,
            end=ed,
            quote=exact_q,
            title=win.title,
            source=win.source,
            published_at=win.published_at,
            url=win.url,
            need_ids=[tag_need_id] if tag_need_id else [],
        )
        temp_evidence.append(new_ev)
        promoted_eids.append(new_eid)
        resolved_eids.append(new_eid)

    return resolved_eids, promoted_eids, inline_submitted, inline_verified, diags


def resolve_writer_candidate(
    writer_cand: WriterCandidate,
    base_evidence: list[Evidence],
    visible_ev_ids: set[str],
    visible_windows_map: dict[str, Window],
    max_evidence: int,
    store: LocalHybridStore,
    tag_need_id: str = "writer_inline",
) -> tuple[Candidate | None, list[Evidence], list[str], int, int, list[str], list[dict[str, Any]]]:
    """Resolve a WriterCandidate or VerifierAlternative in a temporary copy of evidence (commit only on success!)."""
    temp_ev = [e.model_copy(deep=True) for e in base_evidence]
    all_promoted: list[str] = []
    sub_total = 0
    ver_total = 0
    all_diags: list[dict[str, Any]] = []
    errors: list[str] = []
    resolved_claims: list[Claim] = []

    if writer_cand.answer.strip().lower().startswith("insufficient information"):
        errors.append("answer_is_abstain_phrase")

    for idx, wc in enumerate(writer_cand.claims, start=1):
        r_eids, prom, sub_c, ver_c, diags = _resolve_evidence_refs(
            wc.refs,
            visible_ev_ids | set(all_promoted),
            visible_windows_map,
            temp_ev,
            max_evidence,
            store,
            tag_need_id=tag_need_id,
            allow_promote=True,
        )
        sub_total += sub_c
        ver_total += ver_c
        all_promoted.extend(prom)
        for d in diags:
            all_diags.append({"claim_idx": idx, **d})
        if not r_eids:
            errors.append(f"claim_{idx}_no_valid_refs")
        else:
            resolved_claims.append(Claim(text=wc.text, e_ids=r_eids))

    if errors or not resolved_claims:
        return None, base_evidence, [], sub_total, ver_total, errors, all_diags

    cand = Candidate(answer=writer_cand.answer.strip(), claims=resolved_claims)
    det_errs = verify_candidate_deterministic(cand, temp_ev, store)
    if det_errs:
        return None, base_evidence, [], sub_total, ver_total, det_errs, all_diags

    return cand, temp_ev, all_promoted, sub_total, ver_total, [], all_diags


def evaluate_verifier(
    v_out: VerifierOut,
    needs: list[Need],
    draft: Draft,
    base_evidence: list[Evidence],
    visible_ev_ids: set[str],
    visible_windows_map: dict[str, Window],
    max_evidence: int,
    allow_alternative: bool,
    store: LocalHybridStore,
) -> tuple[FinalResult, list[Evidence], list[str], str, list[str], dict[str, Any] | None]:
    """Deterministic Verifier enforcement table (keep / abstain / replace / shadow rescue).

    Returns (final_result, final_evidence, promoted_eids, decision, notes, shadow_rescue_event).
    """
    notes: list[str] = []
    expected_needs = [n.id for n in needs]
    need_set = set(expected_needs)

    # 1. Validate premise audits (1-to-1 coverage of needs, read-only ref check)
    seen_nids = [p.need_id for p in v_out.premises]
    if len(seen_nids) != len(set(seen_nids)) or set(seen_nids) != need_set:
        notes.append("premise_audit_coverage_mismatch")
    premise_by_need = {p.need_id: p for p in v_out.premises if p.need_id in need_set}
    premise_valid_refs: dict[str, list[str]] = {}
    for p in v_out.premises:
        if p.need_id not in need_set:
            continue
        r_eids, _, _, _, _ = _resolve_evidence_refs(
            p.refs,
            visible_ev_ids,
            visible_windows_map,
            list(base_evidence),
            max_evidence,
            store,
            tag_need_id="",
            allow_promote=False,
        )
        premise_valid_refs[p.need_id] = r_eids
        if p.status in ("supported", "refuted") and not r_eids:
            notes.append(f"premise_{p.need_id}_{p.status}_without_valid_ref")

    # Resolve defect.refs read-only
    defect = v_out.defect
    defect_valid_refs, _, _, _, _ = _resolve_evidence_refs(
        defect.refs,
        visible_ev_ids,
        visible_windows_map,
        list(base_evidence),
        max_evidence,
        store,
        tag_need_id="",
        allow_promote=False,
    )

    def _check_alt_premise_grounding(alt_cand: Candidate, alt_promoted: list[str]) -> list[str]:
        alt_errs: list[str] = []
        ans_norm = _norm_answer_canonical(alt_cand.answer)
        if len(seen_nids) != len(set(seen_nids)) or set(seen_nids) != need_set:
            alt_errs.append("alt_missing_complete_premise_audit")
        if ans_norm in ("yes", "agree", "true"):
            for nid in expected_needs:
                p = premise_by_need.get(nid)
                if p is None or p.status != "supported" or not premise_valid_refs.get(nid):
                    alt_errs.append(f"alt_affirmative_need_not_supported:{nid}")
        elif ans_norm in ("no", "disagree", "false"):
            has_refuted_premise = any(
                premise_by_need.get(nid) is not None
                and premise_by_need[nid].status == "refuted"
                and bool(premise_valid_refs.get(nid))
                for nid in expected_needs
            )
            if not has_refuted_premise and not defect_valid_refs:
                alt_errs.append("alt_negative_without_cited_refutation")
        else:
            has_grounded_premise = any(
                premise_by_need.get(nid) is not None
                and premise_by_need[nid].status in ("supported", "refuted")
                and bool(premise_valid_refs.get(nid))
                for nid in expected_needs
            )
            if not has_grounded_premise:
                alt_errs.append("alt_entity_without_grounded_premise")
        return alt_errs

    # Incoming no_candidate always stays abstained; log validated rescue proposals in shadow.
    if isinstance(draft, DraftNoCandidate):
        shadow_evt: dict[str, Any] | None = None
        if (
            v_out.verdict == "replace"
            and defect.defect_type == "wrongful_abstention"
            and v_out.alternative is not None
        ):
            alt_cand, _, alt_prom, _, _, res_errs, _ = resolve_writer_candidate(
                v_out.alternative,  # type: ignore[arg-type]
                base_evidence,
                visible_ev_ids,
                visible_windows_map,
                max_evidence,
                store,
                tag_need_id="verifier_shadow",
            )
            sh_reasons = list(res_errs)
            if not defect_valid_refs:
                sh_reasons.append("shadow_missing_defect_refs")
            if alt_cand is not None:
                sh_reasons.extend(_check_alt_premise_grounding(alt_cand, alt_prom))
            shadow_evt = {
                "stage": "verifier_shadow_rescue",
                "valid": (alt_cand is not None and len(sh_reasons) == 0),
                "proposed_answer": v_out.alternative.answer.strip(),
                "reasons": sh_reasons,
            }
        return Abstained(), list(base_evidence), [], "kept_abstention", notes, shadow_evt

    # Case A: Incoming state is DraftCandidate
    draft_cand = draft.value
    draft_det_errs = verify_candidate_deterministic(draft_cand, base_evidence, store)
    if draft_det_errs or draft_cand.answer.strip().lower().startswith("insufficient information"):
        notes.append(f"incoming_draft_invalid:{','.join(draft_det_errs)}")
        return Abstained(), list(base_evidence), [], "invalid_draft_abstained", notes, None

    valid_draft_result = Answered(answer=draft_cand.answer.strip(), claims=draft_cand.claims)

    # Valid draft + keep -> keep draft (log conflicting refuted audit without overriding)
    if v_out.verdict == "keep":
        refuted_needs = [p.need_id for p in v_out.premises if p.status == "refuted"]
        if refuted_needs and _norm_answer_canonical(draft_cand.answer) in ("yes", "agree", "true"):
            notes.append(f"inconsistent_keep_with_refuted_audit:{','.join(refuted_needs)}")
        return valid_draft_result, list(base_evidence), [], "keep_draft", notes, None

    def _validate_concrete_defect(transition: str) -> list[str]:
        d_errs: list[str] = []
        allowed_types = _ABSTAIN_DEFECT_TYPES if transition == "abstain" else _REPLACE_DEFECT_TYPES
        if defect.defect_type not in allowed_types:
            d_errs.append(f"invalid_defect_type_for_{transition}:{defect.defect_type}")

        has_valid_need_target = defect.target_need_id is not None and defect.target_need_id in need_set
        has_valid_claim_target = defect.target_claim_no is not None and (
            1 <= defect.target_claim_no <= len(draft_cand.claims)
        )
        if not (has_valid_need_target or has_valid_claim_target):
            d_errs.append("missing_or_invalid_defect_target")

        if defect.defect_type == "same_doc_conflation":
            ev_map = {e.e_id: e for e in base_evidence}
            cited_docs = {
                ev_map[eid].doc_id for cl in draft_cand.claims for eid in cl.e_ids if eid in ev_map
            }
            if not defect_valid_refs and not (len(needs) >= 2 and len(cited_docs) <= 1):
                d_errs.append("same_doc_conflation_unverified")
        elif defect.defect_type == "missing_required_premise":
            # Require a verifiable missing gap or span rather than an unresolved tag alone.
            if not has_valid_need_target:
                d_errs.append("missing_premise_requires_target_need_id")
            else:
                tnid = defect.target_need_id
                assert tnid is not None
                p = premise_by_need.get(tnid)
                if p is None or p.status != "unresolved":
                    d_errs.append(f"target_need_not_unresolved:{tnid}")
                worker_eids_for_need = [
                    e.e_id for e in base_evidence if e.e_id in visible_ev_ids and tnid in e.need_ids
                ]
                writer_promoted_inline = any(
                    "writer_inline" in e.need_ids for e in base_evidence if e.e_id in visible_ev_ids
                )
                draft_ans_norm = _norm_answer_canonical(draft_cand.answer)
                has_refuted_premise = any(
                    premise_by_need.get(nid) is not None
                    and premise_by_need[nid].status == "refuted"
                    and bool(premise_valid_refs.get(nid))
                    for nid in expected_needs
                )
                # For negative drafts with a verified refuted premise, a missing companion need is not a defect.
                if draft_ans_norm in ("no", "disagree", "false") and has_refuted_premise:
                    d_errs.append("negative_draft_already_has_refuted_premise")
                # Checkable failure: 0 Worker evidence for target need (and no writer inline promotion), OR explicit verified defect_refs
                python_missing_need = (len(worker_eids_for_need) == 0) and (not writer_promoted_inline)
                if not python_missing_need and not defect_valid_refs:
                    d_errs.append("missing_premise_unbacked_by_gap_or_span")
        else:
            # Factual/polarity/date/entity defects require a verified supporting span.
            if not defect_valid_refs:
                d_errs.append("defect_missing_verified_span")
        return d_errs

    # Row 2: Valid draft + verdict == "abstain"
    if v_out.verdict == "abstain":
        d_errs = _validate_concrete_defect("abstain")
        if d_errs:
            notes.append(f"abstain_rejected_fallback_keep:{','.join(d_errs)}")
            return valid_draft_result, list(base_evidence), [], "keep_draft_abstain_rejected", notes, None
        notes.append(f"abstained_on:{defect.defect_type}")
        return Abstained(), list(base_evidence), [], "abstained_on_defect", notes, None

    # Row 3: Valid draft + verdict == "replace"
    if not allow_alternative or v_out.alternative is None:
        notes.append("replace_rejected_no_alternative_fallback_keep")
        return valid_draft_result, list(base_evidence), [], "keep_draft_replace_rejected", notes, None

    d_errs = _validate_concrete_defect("replace")
    if d_errs:
        notes.append(f"replace_defect_rejected_fallback_keep:{','.join(d_errs)}")
        return valid_draft_result, list(base_evidence), [], "keep_draft_replace_rejected", notes, None

    if _norm_answer_canonical(v_out.alternative.answer) == _norm_answer_canonical(draft_cand.answer):
        notes.append("replace_same_canonical_answer_fallback_keep")
        return valid_draft_result, list(base_evidence), [], "keep_draft_replace_rejected", notes, None

    alt_cand, temp_ev, alt_prom, _, _, res_errs, _ = resolve_writer_candidate(
        v_out.alternative,  # type: ignore[arg-type]
        base_evidence,
        visible_ev_ids,
        visible_windows_map,
        max_evidence,
        store,
        tag_need_id="verifier_alt",
    )
    if alt_cand is None or res_errs:
        notes.append(f"replace_alt_grounding_failed_fallback_keep:{','.join(res_errs)}")
        return valid_draft_result, list(base_evidence), [], "keep_draft_replace_rejected", notes, None

    prem_errs = _check_alt_premise_grounding(alt_cand, alt_prom)
    if prem_errs:
        notes.append(f"replace_alt_premise_failed_fallback_keep:{','.join(prem_errs)}")
        return valid_draft_result, list(base_evidence), [], "keep_draft_replace_rejected", notes, None

    # Commit promoted evidence only when the replacement is accepted.
    notes.append(f"replaced_on:{defect.defect_type}")
    return (
        Answered(answer=alt_cand.answer, claims=alt_cand.claims),
        temp_ev,
        alt_prom,
        "replaced_with_alternative",
        notes,
        None,
    )


def _verify_quote_in_visible_windows(
    submitted_window_id: str,
    quote: str,
    visible_windows: dict[str, Window],
    store: LocalHybridStore,
) -> tuple[Window | None, int, int, str, dict[str, Any]]:
    """Shared verbatim quote validator with unambiguous wrong-window-ID repair across visible windows."""
    direct_win = visible_windows.get(submitted_window_id)
    if direct_win is not None:
        loc = store.verify_quote_in_window(direct_win, quote)
        if loc is not None:
            st, ed, exact_q = loc
            return direct_win, st, ed, exact_q, {"status": "exact_match", "window_id": direct_win.window_id}

    # Check whether the verbatim quote maps to a single canonical (doc_id, start, end)
    # across all visible windows (including intra-window duplicates).
    matches_by_span: dict[tuple[str, int, int], tuple[Window, str]] = {}
    cand_win_ids: list[str] = []
    for win in visible_windows.values():
        for st, ed, exact_q in store.find_quote_spans_in_window(win, quote):
            span = (win.doc_id, st, ed)
            if span not in matches_by_span:
                matches_by_span[span] = (win, exact_q)
            if win.window_id not in cand_win_ids:
                cand_win_ids.append(win.window_id)

    if len(matches_by_span) == 1:
        (doc_id, st, ed), (win, exact_q) = next(iter(matches_by_span.items()))
        return (
            win,
            st,
            ed,
            exact_q,
            {
                "status": "repaired_window_id",
                "submitted_window_id": submitted_window_id,
                "repaired_window_id": win.window_id,
                "doc_id": doc_id,
                "start": st,
                "end": ed,
            },
        )

    reason = (
        "ambiguous_window_repair"
        if len(matches_by_span) > 1
        else ("unknown_window_id" if direct_win is None else "no_verbatim_match")
    )
    return (
        None,
        0,
        0,
        "",
        {
            "status": "rejected",
            "reason": reason,
            "submitted_window_id": submitted_window_id,
            "candidate_window_ids": cand_win_ids,
            "quote_preview": quote[:120],
        },
    )


def _validate_worker_reports(
    reports: list[Any],
    assigned_need_ids: set[str],
    assigned_windows: dict[str, Window],
    store: LocalHybridStore,
    anchor_need_id: str | None,
) -> tuple[
    list[tuple[str, Window, int, int, str]],
    list[tuple[str, str, Window, int, int, str]],
    int,
    int,
    list[dict[str, Any]],
    dict[str, str],
]:
    """Single unified worker scope + verbatim quote validator with diagnostic traces and refined_query capture."""
    verified_items: list[tuple[str, Window, int, int, str]] = []
    anchors: list[tuple[str, str, Window, int, int, str]] = []
    diagnostics: list[dict[str, Any]] = []
    refined_queries: dict[str, str] = {}
    submitted = 0
    verified = 0
    seen_needs: set[str] = set()

    for rep in reports:
        if rep.need_id not in assigned_need_ids or rep.need_id in seen_needs:
            if rep.quotes:
                submitted += len(rep.quotes)
                diagnostics.append(
                    {
                        "need_id": rep.need_id,
                        "status": "rejected",
                        "reason": "unassigned_or_duplicate_need_id",
                        "dropped_quotes": len(rep.quotes),
                    }
                )
            continue
        seen_needs.add(rep.need_id)
        if rep.status != "found":
            rq = (getattr(rep, "refined_query", None) or "").strip()
            if rq:
                refined_queries[rep.need_id] = rq
            continue

        valid_quotes_for_rep: list[tuple[int, Window, int, int, str]] = []
        for q_idx, qp in enumerate(rep.quotes):
            submitted += 1
            win, st, ed, exact_q, diag = _verify_quote_in_visible_windows(
                qp.window_id, qp.quote, assigned_windows, store
            )
            if diag["status"] != "exact_match":
                diagnostics.append({"need_id": rep.need_id, **diag})
            if win is None:
                continue
            verified += 1
            verified_items.append((rep.need_id, win, st, ed, exact_q))
            valid_quotes_for_rep.append((q_idx, win, st, ed, exact_q))

        if (
            anchor_need_id is not None
            and rep.need_id == anchor_need_id
            and rep.binding is not None
            and valid_quotes_for_rep
        ):
            for q_idx, w, st, ed, exact_q in valid_quotes_for_rep:
                if q_idx == rep.binding.quote_index and rep.binding.text.lower() in exact_q.lower():
                    anchors.append((rep.need_id, rep.binding.text.strip(), w, st, ed, exact_q))
                    break

    return verified_items, anchors, submitted, verified, diagnostics, refined_queries


# Single-agent pipeline (serial loop under shared budget and quote checks)


async def run_single_agent(
    question: str,
    store: LocalHybridStore,
    llm: DeepSeekJSONClient,
    cfg: AppConfig,
    cache: LRUToolCache | None = None,
) -> RunRecord:
    t0 = time.perf_counter()
    trace_id = f"sa_{uuid.uuid4().hex[:10]}"
    budget = BudgetController(cfg)
    cache = cache or LRUToolCache()
    usage = UsageStats()
    events: list[dict[str, Any]] = []

    windows_by_id: dict[str, Window] = {}
    original_chunk_ids: set[str] = set()
    retrieved_windows: list[Window] = []
    history: list[dict[str, Any]] = []
    known_sources = [s["source_id"] for s in store.list_sources()]
    quotes_submitted = 0
    quotes_verified = 0

    try:
        while budget.can_call_llm():
            must_terminate = budget.remaining_llm_calls() == 1 or (
                not budget.can_search() and not budget.can_read_window()
            )
            session_state: dict[str, Any] = {
                "question": question,
                "available_source_ids": known_sources,
                "remaining_budget": {
                    "searches_left": budget.max_searches - budget.searches_used,
                    "chunks_left": budget.remaining_chunk_slots(),
                    "per_search_k_cap": budget.per_search_k_cap,
                    "window_reads_left": budget.max_window_reads - budget.window_reads_used,
                    "steps_left": budget.remaining_llm_calls(),
                },
                "must_terminate": must_terminate,
                "history": history,
            }
            if must_terminate:
                session_state["instruction"] = (
                    "must_terminate=true. You MUST return action='answer' or action='abstain' now."
                )

            budget.consume_llm_call()
            res = await run_single_agent_step(llm, session_state, deadline=budget.deadline)
            usage.merge(res.usage)
            step = res.parsed.step

            if must_terminate and isinstance(step, (SingleSearchAction, SingleReadWindowAction)):
                events.append({"stage": "single_violated_must_terminate", "action": step.action})
                return RunRecord(
                    mode="single_agent",
                    question=question,
                    trace_id=trace_id,
                    result=RunError(code="budget_exhausted", detail="Agent attempted tool call on final step"),
                    usage=usage,
                    budget=budget.to_dict(),
                    retrieved_windows=retrieved_windows,
                    events=events,
                    wall_time_ms=(time.perf_counter() - t0) * 1000.0,
                )

            if isinstance(step, SingleSearchAction):
                req_k = min(step.top_k, cfg.budget.single_agent_default_k)
                allowed_k = budget.reserve_search(req_k)
                if allowed_k <= 0:
                    history.append({"action": "search", "error": "search_budget_exhausted"})
                    events.append({"stage": "single_search_denied", "query": step.query})
                    continue

                hits, from_cache = await _cached_search(
                    store, cache, step.query, allowed_k, step.filters, timeout=budget.time_remaining()
                )
                budget.record_returned_chunks(len(hits))
                new_wins: list[dict[str, Any]] = []
                for h in hits:
                    w = h.window
                    is_dup = w.window_id in windows_by_id
                    if not is_dup:
                        windows_by_id[w.window_id] = w
                        original_chunk_ids.add(w.chunk_id)
                        retrieved_windows.append(w)
                        new_wins.append(
                            {
                                "window_id": w.window_id,
                                "doc_id": w.doc_id,
                                "title": w.title,
                                "source": w.source,
                                "published_at": w.published_at,
                                "text": w.text,
                            }
                        )
                    else:
                        new_wins.append({"window_id": w.window_id, "note": "already_shown_above"})
                history.append(
                    {
                        "action": "search",
                        "query": step.query,
                        "filters": step.filters.model_dump() if step.filters else None,
                        "hits": new_wins,
                    }
                )
                events.append(
                    {
                        "stage": "single_search",
                        "query": step.query,
                        "k": allowed_k,
                        "n_hits": len(hits),
                        "from_cache": from_cache,
                    }
                )

            elif isinstance(step, SingleReadWindowAction):
                if step.chunk_id not in original_chunk_ids:
                    history.append({"action": "read_window", "error": f"invalid_or_unseen_chunk_id:{step.chunk_id}"})
                    continue
                if not budget.consume_window_read():
                    history.append({"action": "read_window", "error": "window_read_budget_exhausted"})
                    continue
                win, from_cache = await _cached_read_window(
                    store, cache, step.chunk_id, step.before, step.after, timeout=budget.time_remaining()
                )
                if win is None:
                    history.append({"action": "read_window", "error": "chunk_not_found"})
                    continue
                windows_by_id[win.window_id] = win
                retrieved_windows.append(win)
                history.append(
                    {
                        "action": "read_window",
                        "window": {
                            "window_id": win.window_id,
                            "doc_id": win.doc_id,
                            "title": win.title,
                            "source": win.source,
                            "published_at": win.published_at,
                            "text": win.text,
                        },
                    }
                )
                events.append({"stage": "single_read_window", "chunk_id": step.chunk_id, "from_cache": from_cache})

            elif isinstance(step, SingleAbstainAction):
                events.append({"stage": "single_abstain", "reason": step.reason})
                return RunRecord(
                    mode="single_agent",
                    question=question,
                    trace_id=trace_id,
                    result=Abstained(),
                    usage=usage,
                    budget=budget.to_dict(),
                    retrieved_windows=retrieved_windows,
                    evidence=[],
                    events=events,
                    wall_time_ms=(time.perf_counter() - t0) * 1000.0,
                )

            elif isinstance(step, SingleAnswerAction):
                # Enforce the SAME strict quote bar as Multi-Agent: every claim must have valid verified quotes
                evidence: list[Evidence] = []
                verified_claims: list[Claim] = []
                any_claim_ungrounded = False

                quote_diags: list[dict[str, Any]] = []
                for c_idx, sc in enumerate(step.claims, start=1):
                    claim_eids: list[str] = []
                    for qp in sc.quotes:
                        quotes_submitted += 1
                        win, st, ed, exact_q, diag = _verify_quote_in_visible_windows(
                            qp.window_id, qp.quote, windows_by_id, store
                        )
                        if diag["status"] != "exact_match":
                            quote_diags.append({"claim_idx": c_idx, **diag})
                        if win is None:
                            continue
                        quotes_verified += 1
                        evidence, _ = _merge_evidence(
                            evidence,
                            [(f"C{c_idx}", win, st, ed, exact_q)],
                            cfg.budget.max_evidence,
                        )
                        for ev in evidence:
                            if ev.doc_id == win.doc_id and ev.start == st and ev.end == ed:
                                if ev.e_id not in claim_eids:
                                    claim_eids.append(ev.e_id)
                                break
                    if not claim_eids:
                        any_claim_ungrounded = True
                    else:
                        verified_claims.append(Claim(text=sc.text, e_ids=claim_eids))

                events.append(
                    {
                        "stage": "single_answer",
                        "answer": step.answer,
                        "verified_claims": len(verified_claims),
                        "quotes_submitted": quotes_submitted,
                        "quotes_verified": quotes_verified,
                        "any_claim_ungrounded": any_claim_ungrounded,
                        "quote_diagnostics": quote_diags,
                    }
                )
                if (
                    any_claim_ungrounded
                    or not verified_claims
                    or step.answer.strip().lower().startswith("insufficient information")
                ):
                    return RunRecord(
                        mode="single_agent",
                        question=question,
                        trace_id=trace_id,
                        result=Abstained(),
                        usage=usage,
                        budget=budget.to_dict(),
                        retrieved_windows=retrieved_windows,
                        evidence=evidence,
                        quotes_submitted=quotes_submitted,
                        quotes_verified=quotes_verified,
                        events=events,
                        wall_time_ms=(time.perf_counter() - t0) * 1000.0,
                    )

                cand = Candidate(answer=step.answer.strip(), claims=verified_claims)
                det_errs = verify_candidate_deterministic(cand, evidence, store)
                final_res: FinalResult = (
                    Answered(answer=cand.answer, claims=cand.claims) if not det_errs else Abstained()
                )
                return RunRecord(
                    mode="single_agent",
                    question=question,
                    trace_id=trace_id,
                    result=final_res,
                    usage=usage,
                    budget=budget.to_dict(),
                    retrieved_windows=retrieved_windows,
                    evidence=evidence,
                    draft=DraftCandidate(status="candidate", value=cand),
                    quotes_submitted=quotes_submitted,
                    quotes_verified=quotes_verified,
                    events=events,
                    wall_time_ms=(time.perf_counter() - t0) * 1000.0,
                )

        return RunRecord(
            mode="single_agent",
            question=question,
            trace_id=trace_id,
            result=RunError(code="budget_exhausted", detail="Single agent reached deadline or LLM cap"),
            usage=usage,
            budget=budget.to_dict(),
            retrieved_windows=retrieved_windows,
            quotes_submitted=quotes_submitted,
            quotes_verified=quotes_verified,
            events=events,
            wall_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
    except asyncio.TimeoutError:
        return RunRecord(
            mode="single_agent",
            question=question,
            trace_id=trace_id,
            result=RunError(code="timeout", detail="Single agent search or step timed out"),
            usage=usage,
            budget=budget.to_dict(),
            retrieved_windows=retrieved_windows,
            quotes_submitted=quotes_submitted,
            quotes_verified=quotes_verified,
            events=events,
            wall_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
    except LLMCallError as e:
        usage.merge(e.usage)
        return RunRecord(
            mode="single_agent",
            question=question,
            trace_id=trace_id,
            result=RunError(code=e.code, detail=str(e)),  # type: ignore[arg-type]
            usage=usage,
            budget=budget.to_dict(),
            retrieved_windows=retrieved_windows,
            quotes_submitted=quotes_submitted,
            quotes_verified=quotes_verified,
            events=events,
            wall_time_ms=(time.perf_counter() - t0) * 1000.0,
        )


# Multi-agent pipeline (Planner, parallel Workers, context packing, Writer)


_QUERY_STOPWORDS = frozenset({"the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "with", "by", "from", "at"})


def _content_tokens(q: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (q or "").lower()) if t not in _QUERY_STOPWORDS}


def _is_materially_different_query(cand: str, prev: str | None) -> bool:
    c_toks = _content_tokens(cand)
    if len(c_toks) < 2:
        return False
    if not prev:
        return True
    p_toks = _content_tokens(prev)
    return c_toks != p_toks


def _choose_fallback_query_and_filters(
    need: Need,
    first_query: str | None,
    first_filters: SearchFilters | None,
    first_hits: int,
    worker_refined_query: str | None = None,
) -> tuple[str, SearchFilters | None, str]:
    """Ensure fallback search uses an evidence-informed or materially distinct query and sensible filter relaxation."""
    query_source = "planner_fallback"
    rq = (worker_refined_query or "").strip()
    if rq and _is_materially_different_query(rq, first_query):
        fb_q = rq
        query_source = "worker_refined"
    else:
        fb_q = need.fallback_query.strip()
        if first_query and not _is_materially_different_query(fb_q, first_query):
            # Strip common directive boilerplate from requirement to form a distinct neutral query
            req = need.requirement.strip()
            for prefix in (
                "Find the article from ",
                "Find the ",
                "Determine whether ",
                "Verify whether ",
                "Verify that ",
                "Identify whether ",
                "Identify ",
                "Check whether ",
            ):
                if req.lower().startswith(prefix.lower()):
                    req = req[len(prefix) :].strip()
                    break
            fb_q = req[:200] if req else fb_q
            query_source = "requirement_fallback"

    # Preserve explicit source_ids when first search returned hits (drop date range in case it was tight);
    # drop all filters if first search returned 0 hits.
    fb_filters: SearchFilters | None = None
    if first_hits > 0 and first_filters is not None and first_filters.source_ids:
        fb_filters = SearchFilters(source_ids=list(first_filters.source_ids))
    return fb_q[:256], fb_filters, query_source


def _select_target_window_for_expand(
    still_missing: list[Need],
    windows_by_need: dict[str, list[Window]],
    evidence: list[Evidence],
    rerank_by_span: dict[tuple[str, int, int], float] | None = None,
    dedicated_spans_by_need: dict[str, set[tuple[str, int, int]]] | None = None,
    store: LocalHybridStore | None = None,
) -> tuple[str | None, str | None]:
    """Select the highest-scoring unexpanded chunk for an UNSOLVED need on a comparable reranker scale.

    Prefers docs not yet in evidence, scored against the unresolved need's requirement, with dedicated
    single-need provenance and non-intro body position as tie-breakers (fixes insertion-order c000 bias!).
    """
    ev_docs = {e.doc_id for e in evidence}
    rr_map = rerank_by_span or {}
    ded_map = dedicated_spans_by_need or {}

    for prefer_new_doc in (True, False):
        best_choice: tuple[float, int, int, str, str, str] | None = None
        for need in still_missing:
            uniq: dict[tuple[str, int, int], Window] = {}
            for w in windows_by_need.get(need.id, []):
                if w.is_expanded:
                    continue
                if prefer_new_doc and w.doc_id in ev_docs:
                    continue
                uniq.setdefault((w.doc_id, w.start, w.end), w)
            if not uniq:
                continue
            keys = list(uniq.keys())
            wins = [uniq[k] for k in keys]
            ce_scores = store.score_query_windows(need.requirement, wins) if store is not None else None
            ded_spans = ded_map.get(need.id, set())
            for i, k in enumerate(keys):
                w = wins[i]
                sc = ce_scores[i] if ce_scores is not None else rr_map.get(k, -1e9)
                is_ded = 1 if k in ded_spans else 0
                non_intro = 1 if w.start > 0 else 0
                cand_rank = (sc, is_ded, non_intro, w.chunk_id, need.id)
                if best_choice is None or (
                    cand_rank[0] > best_choice[0]
                    or (cand_rank[0] == best_choice[0] and cand_rank[1] > best_choice[1])
                    or (cand_rank[0] == best_choice[0] and cand_rank[1] == best_choice[1] and cand_rank[2] > best_choice[2])
                    or (
                        cand_rank[0] == best_choice[0]
                        and cand_rank[1] == best_choice[1]
                        and cand_rank[2] == best_choice[2]
                        and cand_rank[3] < best_choice[3]
                    )
                ):
                    best_choice = (*cand_rank, w.window_id)
        if best_choice is not None:
            return best_choice[3], best_choice[4]
    return None, None


async def run_multi_agent(
    question: str,
    store: LocalHybridStore,
    llm: DeepSeekJSONClient,
    cfg: AppConfig,
    cache: LRUToolCache | None = None,
) -> RunRecord:
    t0 = time.perf_counter()
    trace_id = f"ma_{uuid.uuid4().hex[:10]}"
    budget = BudgetController(cfg)
    cache = cache or LRUToolCache()
    usage = UsageStats()
    events: list[dict[str, Any]] = []
    retrieved_windows: list[Window] = []
    evidence: list[Evidence] = []
    plan: Plan | None = None
    quotes_submitted = 0
    quotes_verified = 0
    # Reserve one LLM call out of max_llm_calls for the paired Verifier so both
    # multi-agent variants share the same hard budget ceiling as single_agent.
    verifier_reserve = 1 if cfg.budget.max_llm_calls >= 5 else 0

    try:
        if not budget.can_call_llm(reserve_downstream=1 + verifier_reserve):
            return RunRecord(
                mode="multi_agent",
                question=question,
                trace_id=trace_id,
                result=RunError(code="budget_exhausted", detail="No budget for planner"),
                usage=usage,
                budget=budget.to_dict(),
                wall_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        known_sources = [s["source_id"] for s in store.list_sources()]
        budget.consume_llm_call()
        plan_res = await run_planner(llm, question, known_sources, deadline=budget.deadline)
        usage.merge(plan_res.usage)
        plan = plan_res.parsed
        need_map = {n.id: n for n in plan.needs}
        anchor_need_id = plan.deferred.bind_from if plan.deferred else None
        events.append({"stage": "planner", "plan": plan.model_dump()})

        async def _run_branch(
            branch_idx: int,
            stage_name: str,
            need_ids: list[str],
            query: str,
            filters: SearchFilters | None,
            k_req: int,
            has_llm_slot: bool,
            anchor_ev: Evidence | None = None,
            anchor_text_val: str | None = None,
        ) -> dict[str, Any]:
            allowed_k = budget.reserve_search(k_req)
            if allowed_k <= 0:
                if has_llm_slot:
                    budget.refund_llm_call()
                return {
                    "branch_idx": branch_idx,
                    "need_ids": list(need_ids),
                    "error": None,
                    "windows": [],
                    "verified": [],
                    "anchors": [],
                    "submitted": 0,
                    "verified_cnt": 0,
                    "usage": UsageStats(),
                }
            try:
                hits, from_cache = await _cached_search(
                    store, cache, query, allowed_k, filters, timeout=budget.time_remaining()
                )
            except asyncio.TimeoutError:
                if has_llm_slot:
                    budget.refund_llm_call()
                return {
                    "branch_idx": branch_idx,
                    "need_ids": list(need_ids),
                    "error": RunError(code="timeout", detail=f"Branch {branch_idx} search timed out"),
                    "windows": [],
                    "verified": [],
                    "anchors": [],
                    "submitted": 0,
                    "verified_cnt": 0,
                    "usage": UsageStats(),
                }

            budget.record_returned_chunks(len(hits))
            wins = [h.window for h in hits]
            win_scores: dict[tuple[str, int, int], float] = {}
            for h in hits:
                s_val = (
                    float(h.rerank_score)
                    if h.rerank_score is not None
                    else (float(h.rrf_score) if h.rrf_score else (1.0 / max(1, h.rank)))
                )
                sk = (h.window.doc_id, h.window.start, h.window.end)
                if sk not in win_scores or s_val > win_scores[sk]:
                    win_scores[sk] = s_val
            ev_rec = {
                "stage": stage_name,
                "branch": branch_idx,
                "need_ids": list(need_ids),
                "query": query,
                "filters": filters.model_dump() if filters else None,
                "k": allowed_k,
                "n_hits": len(wins),
                "from_cache": from_cache,
            }
            if not wins or not has_llm_slot:
                if has_llm_slot and not wins:
                    budget.refund_llm_call()
                outcome = "no_hits" if not wins else "no_llm_slot"
                return {
                    "branch_idx": branch_idx,
                    "need_ids": list(need_ids),
                    "event": {**ev_rec, "outcome": outcome},
                    "error": None,
                    "windows": wins,
                    "win_scores": win_scores,
                    "verified": [],
                    "anchors": [],
                    "submitted": 0,
                    "verified_cnt": 0,
                    "usage": UsageStats(),
                }

            assigned_needs = [need_map[nid] for nid in need_ids if nid in need_map]
            branch_anchor_need = anchor_need_id if (anchor_need_id in need_ids and anchor_ev is None) else None
            try:
                w_res = await run_worker(
                    llm,
                    assigned_needs,
                    wins,
                    question=question,
                    anchor=anchor_ev,
                    anchor_need_id=branch_anchor_need,
                    anchor_text=anchor_text_val,
                    deadline=budget.deadline,
                )
            except LLMCallError as e:
                return {
                    "branch_idx": branch_idx,
                    "need_ids": list(need_ids),
                    "event": {**ev_rec, "outcome": "worker_error", "worker_error": e.code},
                    "error": RunError(code=e.code, detail=str(e)),  # type: ignore[arg-type]
                    "windows": wins,
                    "win_scores": win_scores,
                    "verified": [],
                    "anchors": [],
                    "submitted": 0,
                    "verified_cnt": 0,
                    "usage": e.usage,
                }

            win_map = {w.window_id: w for w in wins}
            v_items, anchors, sub_c, ver_c, q_diags, refined_qs = _validate_worker_reports(
                w_res.parsed.reports,
                set(need_ids),
                win_map,
                store,
                branch_anchor_need,
            )
            if ver_c > 0:
                outcome = "quotes_verified"
            elif sub_c > 0:
                outcome = "quotes_rejected"
            else:
                outcome = "no_quotes_submitted"
            br_event: dict[str, Any] = {
                **ev_rec,
                "outcome": outcome,
                "verified_quotes": ver_c,
                "submitted_quotes": sub_c,
            }
            if refined_qs:
                br_event["refined_queries"] = refined_qs
            if q_diags:
                br_event["quote_diagnostics"] = q_diags
            return {
                "branch_idx": branch_idx,
                "need_ids": list(need_ids),
                "event": br_event,
                "error": None,
                "windows": wins,
                "win_scores": win_scores,
                "verified": v_items,
                "anchors": anchors,
                "refined_queries": refined_qs,
                "submitted": sub_c,
                "verified_cnt": ver_c,
                "usage": w_res.usage,
            }

        # Pre-allocate deterministic LLM slots for first-round parallel workers (reserving Writer + Verifier)
        n_first = len(plan.first)
        granted_first_slots = budget.reserve_llm_calls(n_first, reserve_downstream=1 + verifier_reserve)
        first_query_by_need: dict[str, str] = {}
        first_filters_by_need: dict[str, SearchFilters | None] = {}
        for s in plan.first:
            for nid in s.need_ids:
                first_query_by_need.setdefault(nid, s.query)
                first_filters_by_need.setdefault(nid, s.filters)

        branch_tasks = [
            _run_branch(
                i,
                "worker_search",
                s.need_ids,
                s.query,
                s.filters,
                cfg.budget.first_round_per_worker_k,
                has_llm_slot=(i < granted_first_slots),
            )
            for i, s in enumerate(plan.first)
        ]
        branch_results = await asyncio.gather(*branch_tasks)
        branch_results.sort(key=lambda x: x["branch_idx"])

        covered_needs: set[str] = set()
        anchors_by_need: dict[str, list[tuple[str, Window, int, int, str]]] = {}
        windows_by_need: dict[str, list[Window]] = {}
        dedicated_spans_by_need: dict[str, set[tuple[str, int, int]]] = {}
        worker_refined_by_need: dict[str, str] = {}
        rerank_by_span: dict[tuple[str, int, int], float] = {}
        first_hits_by_need: dict[str, int] = {}
        seen_win_ids: set[str] = set()
        branch_errors: list[RunError] = []

        def _merge_scores(score_map: dict[tuple[str, int, int], float]) -> None:
            for sk, sv in score_map.items():
                if sk not in rerank_by_span or sv > rerank_by_span[sk]:
                    rerank_by_span[sk] = sv

        for br in branch_results:
            if "event" in br:
                events.append(br["event"])
            usage.merge(br["usage"])
            _merge_scores(br.get("win_scores", {}))
            for rnid, rq in br.get("refined_queries", {}).items():
                worker_refined_by_need[rnid] = rq
            if br["error"] is not None:
                branch_errors.append(br["error"])
            is_dedicated = len(br["need_ids"]) == 1
            for nid in br["need_ids"]:
                first_hits_by_need[nid] = first_hits_by_need.get(nid, 0) + len(br["windows"])
                win_list = windows_by_need.setdefault(nid, [])
                existing_ids = {w.window_id for w in win_list}
                for w in br["windows"]:
                    if is_dedicated:
                        dedicated_spans_by_need.setdefault(nid, set()).add((w.doc_id, w.start, w.end))
                    if w.window_id not in existing_ids:
                        win_list.append(w)
                        existing_ids.add(w.window_id)
            for w in br["windows"]:
                if w.window_id not in seen_win_ids:
                    seen_win_ids.add(w.window_id)
                    retrieved_windows.append(w)
            evidence, retained_nids = _merge_evidence(evidence, br["verified"], cfg.budget.max_evidence)
            covered_needs.update(retained_nids)
            quotes_submitted += br["submitted"]
            quotes_verified += br["verified_cnt"]
            for nid, a_text, w, st, ed, exact_q in br["anchors"]:
                anchors_by_need.setdefault(nid, []).append((a_text, w, st, ed, exact_q))

        # Step 3: Follow-up recovery within remaining search & LLM budget (reserving Writer + Verifier)
        # 3a. Deferred chained search if unique verified anchor was found
        if (
            plan.deferred is not None
            and budget.can_search()
            and budget.can_call_llm(reserve_downstream=1 + verifier_reserve)
        ):
            bind_candidates = anchors_by_need.get(plan.deferred.bind_from, [])
            unique_anchors = list(dict.fromkeys(a[0] for a in bind_candidates if a[0]))
            if len(unique_anchors) == 1:
                anchor_text = unique_anchors[0]
                _, aw, ast, aed, _ = bind_candidates[0]
                anchor_ev = next(
                    (e for e in evidence if e.doc_id == aw.doc_id and e.start == ast and e.end == aed),
                    None,
                )
                if anchor_ev is not None:
                    chained_query = plan.deferred.query_template.replace("{anchor}", anchor_text)[:256]
                    budget.consume_llm_call()
                    br_d = await _run_branch(
                        99,
                        "deferred_chained_search",
                        plan.deferred.target_need_ids,
                        chained_query,
                        plan.deferred.filters,
                        cfg.budget.followup_k,
                        has_llm_slot=True,
                        anchor_ev=anchor_ev,
                        anchor_text_val=anchor_text,
                    )
                    if "event" in br_d:
                        events.append(br_d["event"])
                    usage.merge(br_d["usage"])
                    _merge_scores(br_d.get("win_scores", {}))
                    for rnid, rq in br_d.get("refined_queries", {}).items():
                        worker_refined_by_need[rnid] = rq
                    if br_d["error"] is not None:
                        branch_errors.append(br_d["error"])
                    is_ded_d = len(br_d["need_ids"]) == 1
                    for nid in br_d["need_ids"]:
                        win_list = windows_by_need.setdefault(nid, [])
                        existing_ids = {w.window_id for w in win_list}
                        for w in br_d["windows"]:
                            if is_ded_d:
                                dedicated_spans_by_need.setdefault(nid, set()).add((w.doc_id, w.start, w.end))
                            if w.window_id not in existing_ids:
                                win_list.append(w)
                                existing_ids.add(w.window_id)
                    for w in br_d["windows"]:
                        if w.window_id not in seen_win_ids:
                            seen_win_ids.add(w.window_id)
                            retrieved_windows.append(w)
                    evidence, retained_nids = _merge_evidence(evidence, br_d["verified"], cfg.budget.max_evidence)
                    covered_needs.update(retained_nids)
                    quotes_submitted += br_d["submitted"]
                    quotes_verified += br_d["verified_cnt"]

        # 3b. Fallback searches for remaining missing needs (Worker-refined or Planner distinct query + filter relaxation)
        tried_fallback_needs: set[str] = set()
        while budget.can_search() and budget.can_call_llm(reserve_downstream=1 + verifier_reserve):
            missing_needs = [n for n in plan.needs if n.id not in covered_needs and n.id not in tried_fallback_needs]
            if not missing_needs:
                break
            target_need = missing_needs[0]
            tried_fallback_needs.add(target_need.id)
            fb_query, fb_filters, query_source = _choose_fallback_query_and_filters(
                target_need,
                first_query_by_need.get(target_need.id),
                first_filters_by_need.get(target_need.id),
                first_hits_by_need.get(target_need.id, 0),
                worker_refined_query=worker_refined_by_need.get(target_need.id),
            )
            budget.consume_llm_call()
            br_fb = await _run_branch(
                100 + len(tried_fallback_needs),
                "fallback_search",
                [target_need.id],
                fb_query,
                fb_filters,
                cfg.budget.followup_k,
                has_llm_slot=True,
            )
            if "event" in br_fb:
                br_fb["event"]["query_source"] = query_source
                events.append(br_fb["event"])
            usage.merge(br_fb["usage"])
            _merge_scores(br_fb.get("win_scores", {}))
            if br_fb["error"] is not None:
                branch_errors.append(br_fb["error"])
            for nid in br_fb["need_ids"]:
                win_list = windows_by_need.setdefault(nid, [])
                existing_ids = {w.window_id for w in win_list}
                for w in br_fb["windows"]:
                    dedicated_spans_by_need.setdefault(nid, set()).add((w.doc_id, w.start, w.end))
                    if w.window_id not in existing_ids:
                        win_list.append(w)
                        existing_ids.add(w.window_id)
            for w in br_fb["windows"]:
                if w.window_id not in seen_win_ids:
                    seen_win_ids.add(w.window_id)
                    retrieved_windows.append(w)
            evidence, retained_nids = _merge_evidence(evidence, br_fb["verified"], cfg.budget.max_evidence)
            covered_needs.update(retained_nids)
            quotes_submitted += br_fb["submitted"]
            quotes_verified += br_fb["verified_cnt"]

        # 3c. Expand the highest-scoring unsolved need chunk on the reranker scale
        still_missing = [n for n in plan.needs if n.id not in covered_needs]
        if (
            still_missing
            and budget.can_read_window()
            and budget.can_call_llm(reserve_downstream=1 + verifier_reserve)
        ):
            target_chunk, target_nid = _select_target_window_for_expand(
                still_missing,
                windows_by_need,
                evidence,
                rerank_by_span=rerank_by_span,
                dedicated_spans_by_need=dedicated_spans_by_need,
                store=store,
            )
            if target_chunk and budget.consume_window_read():
                try:
                    exp_win, from_cache = await _cached_read_window(
                        store, cache, target_chunk, 300, 300, timeout=budget.time_remaining()
                    )
                except asyncio.TimeoutError:
                    exp_win, from_cache = None, False
                if exp_win is not None:
                    retrieved_windows.append(exp_win)
                    if target_nid:
                        windows_by_need.setdefault(target_nid, []).append(exp_win)
                        dedicated_spans_by_need.setdefault(target_nid, set()).add(
                            (exp_win.doc_id, exp_win.start, exp_win.end)
                        )
                        # Score expanded text with the same Cross-Encoder reranker
                        ce_exp = store.score_query_windows(need_map[target_nid].requirement, [exp_win])
                        if ce_exp is not None:
                            rerank_by_span[(exp_win.doc_id, exp_win.start, exp_win.end)] = ce_exp[0]
                    events.append(
                        {
                            "stage": "window_expand",
                            "chunk_id": target_chunk,
                            "target_need_id": target_nid,
                            "from_cache": from_cache,
                        }
                    )
                    budget.consume_llm_call()
                    try:
                        w_res = await run_worker(
                            llm, still_missing, [exp_win], question=question, deadline=budget.deadline
                        )
                        usage.merge(w_res.usage)
                        v_items, _, sub_c, ver_c, q_diags, _ = _validate_worker_reports(
                            w_res.parsed.reports,
                            {n.id for n in still_missing},
                            {exp_win.window_id: exp_win},
                            store,
                            None,
                        )
                        if q_diags:
                            events.append({"stage": "window_expand_quote_diagnostics", "diagnostics": q_diags})
                        evidence, retained_nids = _merge_evidence(evidence, v_items, cfg.budget.max_evidence)
                        covered_needs.update(retained_nids)
                        quotes_submitted += sub_c
                        quotes_verified += ver_c
                    except LLMCallError as e:
                        usage.merge(e.usage)
                        branch_errors.append(RunError(code=e.code, detail=str(e)))  # type: ignore[arg-type]

        # Surface worker system error instead of abstaining when no evidence was collected
        if not evidence and branch_errors:
            return RunRecord(
                mode="multi_agent",
                question=question,
                trace_id=trace_id,
                result=branch_errors[0],
                usage=usage,
                budget=budget.to_dict(),
                plan=plan,
                retrieved_windows=retrieved_windows,
                evidence=evidence,
                quotes_submitted=quotes_submitted,
                quotes_verified=quotes_verified,
                events=events,
                wall_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # All-missing gate: abstain before Writer/Verifier if no Worker quote passed validation
        if not evidence:
            draft: Draft = DraftNoCandidate(status="no_candidate", missing_need_ids=[n.id for n in plan.needs])
            events.append(
                {
                    "stage": "all_missing_null_gate",
                    "retrieved_windows_count": len(retrieved_windows),
                    "retrieved_doc_ids": list(dict.fromkeys(w.doc_id for w in retrieved_windows)),
                }
            )
            return RunRecord(
                mode="multi_agent",
                question=question,
                trace_id=trace_id,
                result=Abstained(),
                usage=usage,
                budget=budget.to_dict(),
                plan=plan,
                retrieved_windows=retrieved_windows,
                evidence=evidence,
                draft=draft,
                upstream_sha256=compute_upstream_sha256(plan, evidence, draft),
                quotes_submitted=quotes_submitted,
                quotes_verified=quotes_verified,
                events=events,
                wall_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if not budget.can_call_llm(reserve_downstream=verifier_reserve):
            return RunRecord(
                mode="multi_agent",
                question=question,
                trace_id=trace_id,
                result=RunError(code="budget_exhausted", detail="No LLM budget left for writer"),
                usage=usage,
                budget=budget.to_dict(),
                plan=plan,
                retrieved_windows=retrieved_windows,
                evidence=evidence,
                quotes_submitted=quotes_submitted,
                quotes_verified=quotes_verified,
                events=events,
                wall_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Step 4: Coverage-first context packing and anchor-gated rescue (<=6 windows, <=2400 tokens)
        visible_evidence, packed_windows, visible_win_payloads, omitted_anchor_eids, pack_meta = _pack_visible_context(
            plan=plan,
            evidence=evidence,
            windows_by_need=windows_by_need,
            retrieved_windows=retrieved_windows,
            rerank_by_span=rerank_by_span,
            store=store,
            max_windows=cfg.budget.max_visible_windows,
            max_tokens=cfg.budget.max_evidence_context_tokens,
            dedicated_spans_by_need=dedicated_spans_by_need,
        )
        events.append({"stage": "context_packing", **pack_meta})
        writer_windows_for_prompt = [
            {
                "window_id": p["window_id"],
                "doc_id": p["doc_id"],
                "title": p["title"],
                "source": p["source"],
                "published_at": p["published_at"],
                "role": p["role"],
                "covered_need_ids": p["covered_need_ids"],
                "text": p["text"],
            }
            for p in visible_win_payloads
        ]

        budget.consume_llm_call()
        w_out = await run_writer(
            llm,
            question,
            plan.needs,
            visible_evidence,
            visible_windows=writer_windows_for_prompt,
            deadline=budget.deadline,
        )
        usage.merge(w_out.usage)
        raw_writer_draft = w_out.parsed.draft
        events.append({"stage": "writer", "raw_draft": raw_writer_draft.model_dump()})

        if isinstance(raw_writer_draft, DraftNoCandidate):
            draft = raw_writer_draft
            final_res: FinalResult = Abstained()
        else:
            assert isinstance(raw_writer_draft, WriterDraftCandidate)
            visible_ev_ids = {e.e_id for e in visible_evidence}
            visible_win_map = {w.window_id: w for w in packed_windows}
            cand, new_ev, promoted_eids, sub_w, ver_w, res_errs, q_diags = resolve_writer_candidate(
                raw_writer_draft.value,
                evidence,
                visible_ev_ids,
                visible_win_map,
                cfg.budget.max_evidence,
                store,
                tag_need_id="writer_inline",
            )
            quotes_submitted += sub_w
            quotes_verified += ver_w
            if cand is None or res_errs:
                events.append(
                    {
                        "stage": "writer_grounding_failed",
                        "errors": res_errs,
                        "quote_diagnostics": q_diags,
                    }
                )
                draft = DraftNoCandidate(
                    status="no_candidate",
                    missing_need_ids=[n.id for n in plan.needs if n.id not in covered_needs],
                )
                final_res = Abstained()
            else:
                evidence = new_ev
                if promoted_eids:
                    events.append({"stage": "writer_inline_promoted", "promoted_eids": promoted_eids})
                draft = DraftCandidate(status="candidate", value=cand)
                final_res = Answered(answer=cand.answer, claims=cand.claims)

        return RunRecord(
            mode="multi_agent",
            question=question,
            trace_id=trace_id,
            result=final_res,
            usage=usage,
            budget=budget.to_dict(),
            plan=plan,
            retrieved_windows=retrieved_windows,
            visible_windows=visible_win_payloads,
            hidden_anchor_eids=omitted_anchor_eids,
            evidence=evidence,
            draft=draft,
            upstream_sha256=compute_upstream_sha256(plan, evidence, draft),
            quotes_submitted=quotes_submitted,
            quotes_verified=quotes_verified,
            events=events,
            wall_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
    except LLMCallError as e:
        usage.merge(e.usage)
        return RunRecord(
            mode="multi_agent",
            question=question,
            trace_id=trace_id,
            result=RunError(code=e.code, detail=str(e)),  # type: ignore[arg-type]
            usage=usage,
            budget=budget.to_dict(),
            plan=plan,
            retrieved_windows=retrieved_windows,
            evidence=evidence,
            quotes_submitted=quotes_submitted,
            quotes_verified=quotes_verified,
            events=events,
            wall_time_ms=(time.perf_counter() - t0) * 1000.0,
        )


# Verifier stage paired to multi_agent upstream record


async def run_verifier_on_multi_agent(
    ma_record: RunRecord,
    store: LocalHybridStore,
    llm: DeepSeekJSONClient,
    cfg: AppConfig,
) -> RunRecord:
    t0 = time.perf_counter()
    trace_id = f"mav_{uuid.uuid4().hex[:10]}"
    usage = UsageStats()
    usage.merge(ma_record.usage)
    events = list(ma_record.events)
    upstream_hash = ma_record.upstream_sha256 or compute_upstream_sha256(
        ma_record.plan, ma_record.evidence, ma_record.draft
    )

    if isinstance(ma_record.result, RunError) or ma_record.plan is None or ma_record.draft is None:
        return RunRecord(
            mode="multi_agent_verifier",
            question=ma_record.question,
            trace_id=trace_id,
            result=ma_record.result,
            usage=usage,
            budget=dict(ma_record.budget),
            plan=ma_record.plan,
            retrieved_windows=list(ma_record.retrieved_windows),
            visible_windows=[dict(vw) for vw in ma_record.visible_windows],
            hidden_anchor_eids=list(ma_record.hidden_anchor_eids),
            evidence=list(ma_record.evidence),
            draft=ma_record.draft,
            verifier_decision="upstream_error",
            parent_c_trace_id=ma_record.trace_id,
            upstream_sha256=upstream_hash,
            quotes_submitted=ma_record.quotes_submitted,
            quotes_verified=ma_record.quotes_verified,
            events=events,
            wall_time_ms=ma_record.wall_time_ms,
        )

    if not ma_record.evidence:
        events.append({"stage": "verifier_skipped_empty_evidence"})
        return RunRecord(
            mode="multi_agent_verifier",
            question=ma_record.question,
            trace_id=trace_id,
            result=Abstained(),
            usage=usage,
            budget=dict(ma_record.budget),
            plan=ma_record.plan,
            retrieved_windows=list(ma_record.retrieved_windows),
            visible_windows=[dict(vw) for vw in ma_record.visible_windows],
            hidden_anchor_eids=list(ma_record.hidden_anchor_eids),
            evidence=[],
            draft=ma_record.draft,
            verifier_decision="skipped_empty",
            parent_c_trace_id=ma_record.trace_id,
            upstream_sha256=upstream_hash,
            quotes_submitted=ma_record.quotes_submitted,
            quotes_verified=ma_record.quotes_verified,
            events=events,
            wall_time_ms=ma_record.wall_time_ms,
        )

    # Enforce shared max_llm_calls and max_wall_time_seconds across all modes
    ma_calls_used = int(ma_record.budget.get("llm_calls_used", 0))
    remaining_calls = cfg.budget.max_llm_calls - ma_calls_used
    remaining_wall_s = cfg.budget.max_wall_time_seconds - (ma_record.wall_time_ms / 1000.0)
    if remaining_calls < 1 or remaining_wall_s <= 1.0:
        events.append(
            {
                "stage": "verifier_budget_skipped",
                "remaining_calls": remaining_calls,
                "remaining_wall_s": round(remaining_wall_s, 3),
            }
        )
        return RunRecord(
            mode="multi_agent_verifier",
            question=ma_record.question,
            trace_id=trace_id,
            result=ma_record.result,
            usage=usage,
            budget=dict(ma_record.budget),
            plan=ma_record.plan,
            retrieved_windows=list(ma_record.retrieved_windows),
            visible_windows=[dict(vw) for vw in ma_record.visible_windows],
            hidden_anchor_eids=list(ma_record.hidden_anchor_eids),
            evidence=list(ma_record.evidence),
            draft=ma_record.draft,
            verifier_decision="budget_skipped",
            parent_c_trace_id=ma_record.trace_id,
            upstream_sha256=upstream_hash,
            quotes_submitted=ma_record.quotes_submitted,
            quotes_verified=ma_record.quotes_verified,
            events=events,
            wall_time_ms=ma_record.wall_time_ms,
        )

    verifier_deadline = time.perf_counter() + min(cfg.llm.timeout_seconds, remaining_wall_s)
    budget_d = dict(ma_record.budget)
    budget_d["verifier_calls_used"] = 1
    budget_d["llm_calls_used"] = ma_calls_used + 1

    # Rehydrate the same visible windows and evidence shown to Writer
    rehydrated_wins, visible_win_payloads = _rehydrate_visible_windows(ma_record.visible_windows, store)
    hidden_set = set(ma_record.hidden_anchor_eids)
    visible_evidence = [e for e in ma_record.evidence if e.e_id not in hidden_set]
    visible_ev_ids = {e.e_id for e in visible_evidence}
    visible_win_map = {w.window_id: w for w in rehydrated_wins}

    try:
        v_res = await run_verifier(
            llm,
            question=ma_record.question,
            needs=ma_record.plan.needs,
            evidence=visible_evidence,
            draft=ma_record.draft,
            visible_windows=visible_win_payloads,
            allow_alternative=cfg.verifier.allow_alternative,
            deadline=verifier_deadline,
        )
        usage.merge(v_res.usage)
        v_out: VerifierOut = v_res.parsed

        final_res, final_ev, promoted_eids, decision, detail_notes, shadow_evt = evaluate_verifier(
            v_out=v_out,
            needs=ma_record.plan.needs,
            draft=ma_record.draft,
            base_evidence=ma_record.evidence,
            visible_ev_ids=visible_ev_ids,
            visible_windows_map=visible_win_map,
            max_evidence=cfg.budget.max_evidence,
            allow_alternative=cfg.verifier.allow_alternative,
            store=store,
        )
        if shadow_evt is not None:
            events.append(shadow_evt)
        events.append(
            {
                "stage": "verifier_decision",
                "verdict": v_out.verdict,
                "defect_type": v_out.defect.defect_type,
                "decision": decision,
                "promoted_eids": promoted_eids,
                "notes": detail_notes,
            }
        )
        return RunRecord(
            mode="multi_agent_verifier",
            question=ma_record.question,
            trace_id=trace_id,
            result=final_res,
            usage=usage,
            budget=budget_d,
            plan=ma_record.plan,
            retrieved_windows=list(ma_record.retrieved_windows),
            visible_windows=[dict(vw) for vw in ma_record.visible_windows],
            hidden_anchor_eids=list(ma_record.hidden_anchor_eids),
            evidence=final_ev,
            verifier_promoted_eids=promoted_eids,
            draft=ma_record.draft,
            verifier_out=v_out.model_dump(),
            verifier_decision=decision,
            parent_c_trace_id=ma_record.trace_id,
            upstream_sha256=upstream_hash,
            quotes_submitted=ma_record.quotes_submitted,
            quotes_verified=ma_record.quotes_verified,
            events=events,
            wall_time_ms=ma_record.wall_time_ms + (time.perf_counter() - t0) * 1000.0,
        )
    except LLMCallError as e:
        usage.merge(e.usage)
        events.append({"stage": "verifier_error", "code": e.code, "detail": str(e)})
        return RunRecord(
            mode="multi_agent_verifier",
            question=ma_record.question,
            trace_id=trace_id,
            result=RunError(code=e.code, detail=str(e)),  # type: ignore[arg-type]
            usage=usage,
            budget=budget_d,
            plan=ma_record.plan,
            retrieved_windows=list(ma_record.retrieved_windows),
            visible_windows=[dict(vw) for vw in ma_record.visible_windows],
            hidden_anchor_eids=list(ma_record.hidden_anchor_eids),
            evidence=list(ma_record.evidence),
            draft=ma_record.draft,
            verifier_decision="verifier_error",
            parent_c_trace_id=ma_record.trace_id,
            upstream_sha256=upstream_hash,
            quotes_submitted=ma_record.quotes_submitted,
            quotes_verified=ma_record.quotes_verified,
            events=events,
            wall_time_ms=ma_record.wall_time_ms + (time.perf_counter() - t0) * 1000.0,
        )
