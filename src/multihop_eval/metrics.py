from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from multihop_rag.config import AppConfig
from multihop_rag.store import LocalHybridStore

from .runs import MODES, load_jsonl
from .split import QUESTION_TYPES

_OUTER_PUNCT_RE = re.compile(r"^[\s.,;:!?\"'`()\[\]]+|[\s.,;:!?\"'`()\[\]]+$")
_WS_RE = re.compile(r"\s+")


def normalize_answer(text: str) -> str:
    """Strict normalization: Unicode NFC, lowercase, collapse spaces, strip outer punctuation."""
    t = unicodedata.normalize("NFC", (text or "")).strip().lower()
    t = _WS_RE.sub(" ", t)
    t = _OUTER_PUNCT_RE.sub("", t)
    return t


def is_exact_match(pred: str, gold: str) -> bool:
    return normalize_answer(pred) == normalize_answer(gold)


def is_primary_correct(qtype: str, status: str, pred_answer: str, gold_answer: str) -> bool:
    """Unified strict primary correctness metric across all 4 question types.

    - System errors ALWAYS score False.
    - null_query scores True ONLY if status == "abstained".
    - Answerable questions score True ONLY if status == "answered" AND normalized EM matches.
    """
    if status == "error":
        return False
    if qtype == "null_query":
        return status == "abstained"
    if status != "answered":
        return False
    return is_exact_match(pred_answer, gold_answer)


def is_lenient_substring_match(qtype: str, status: str, pred: str, gold: str) -> bool:
    """Compatibility metric: normalized gold substring match (with strict Yes/No guard)."""
    if status == "error":
        return False
    if qtype == "null_query":
        return status == "abstained"
    if status != "answered":
        return False
    p = normalize_answer(pred)
    g = normalize_answer(gold)
    if not g:
        return p == g
    if g in ("yes", "no"):
        return p == g
    return g in p


def _find_fact_span_in_body(body: str, fact: str) -> tuple[int, int] | None:
    pos = body.find(fact)
    if pos != -1:
        return (pos, pos + len(fact))
    parts = [p for p in _WS_RE.split(fact.strip()) if p]
    if not parts:
        return None
    m = re.search(r"\s+".join(re.escape(p) for p in parts), body)
    if m:
        return (m.start(), m.end())
    return None


def _locate_gold_facts(
    gold_evidence: list[dict[str, Any]], store: LocalHybridStore
) -> dict[str, Any]:
    """Align gold evidence URLs and facts to local KB, explicitly tracking alignment failures."""
    gold_doc_ids: set[str] = set()
    gold_spans: list[tuple[str, int, int]] = []
    total_items = len(gold_evidence)
    url_aligned = 0
    fact_aligned = 0

    for ev in gold_evidence:
        url = (ev.get("url") or "").strip()
        fact = (ev.get("fact") or "").strip()
        art = store.get_article_by_url(url) if url else None
        if art is None:
            continue
        url_aligned += 1
        doc_id = art["doc_id"]
        gold_doc_ids.add(doc_id)
        if fact:
            sp = _find_fact_span_in_body(art["body"], fact)
            if sp is not None:
                fact_aligned += 1
                gold_spans.append((doc_id, sp[0], sp[1]))

    return {
        "total_items": total_items,
        "url_aligned": url_aligned,
        "fact_aligned": fact_aligned,
        "gold_doc_ids": gold_doc_ids,
        "gold_spans": gold_spans,
    }


def _overlap_ratio(gold_start: int, gold_end: int, cand_start: int, cand_end: int) -> float:
    inter = max(0, min(gold_end, cand_end) - max(gold_start, cand_start))
    g_len = max(1, gold_end - gold_start)
    return inter / g_len


def _stage_recall(
    gold_info: dict[str, Any],
    stage_spans: list[tuple[str, int, int]],
    min_fact_overlap: float = 0.5,
) -> dict[str, float | None]:
    gold_docs: set[str] = gold_info["gold_doc_ids"]
    gold_spans: list[tuple[str, int, int]] = gold_info["gold_spans"]
    total_items: int = gold_info["total_items"]

    stage_docs = {d for d, _, _ in stage_spans}
    doc_rec = (len(gold_docs & stage_docs) / len(gold_docs)) if gold_docs else None
    full_doc = (1.0 if gold_docs.issubset(stage_docs) else 0.0) if gold_docs else None

    if total_items > 0 and gold_spans:
        hit_facts = 0
        for gd, gs, ge in gold_spans:
            if any(sd == gd and _overlap_ratio(gs, ge, ss, se) >= min_fact_overlap for sd, ss, se in stage_spans):
                hit_facts += 1
        # Keep unaligned gold facts in denominator to avoid inflating recall
        fact_rec: float | None = hit_facts / total_items
        full_fact: float | None = 1.0 if hit_facts == total_items else 0.0
    else:
        fact_rec = None
        full_fact = None

    return {
        "doc_recall": doc_rec,
        "full_doc_recall": full_doc,
        "fact_recall": fact_rec,
        "full_fact_recall": full_fact,
    }


def _paired_bootstrap_ci(
    a_scores: list[float], b_scores: list[float], n_boot: int = 2000, seed: int = 42
) -> dict[str, float | None]:
    if not a_scores or len(a_scores) != len(b_scores) or n_boot <= 0:
        return {"diff_mean": None, "ci_low": None, "ci_high": None, "n_paired": len(a_scores)}
    diffs = np.array(b_scores, dtype=np.float64) - np.array(a_scores, dtype=np.float64)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = diffs[idx].mean()
    return {
        "n_paired": n,
        "diff_mean": round(float(diffs.mean()), 4),
        "ci_low": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci_high": round(float(np.percentile(boot_means, 97.5)), 4),
    }


def _recompute_payload_upstream_sha256(
    row: dict[str, Any], evidence_override: list[dict[str, Any]] | None = None
) -> str:
    """Recompute upstream SHA-256 directly from scored JSONL payload (plan + evidence + draft)."""
    payload = {
        "plan": row.get("plan"),
        "evidence": evidence_override if evidence_override is not None else (row.get("evidence") or []),
        "draft": row.get("draft"),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def score_run(cfg: AppConfig, run_id: str, allow_partial: bool = False) -> dict[str, Any]:
    run_dir = cfg.resolve_path(cfg.paths.runs_dir) / run_id
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    split_name = manifest["split_name"]
    target_qids: list[str] = manifest.get("target_qids", [])
    split_rows = load_jsonl(cfg.resolve_path(cfg.paths.splits_dir) / f"{split_name}.jsonl")

    gold_by_qid: dict[str, dict[str, Any]] = {}
    for r in split_rows:
        qid = r["qid"]
        if qid in gold_by_qid:
            raise RuntimeError(f"Duplicate qid={qid!r} in split file {split_name}.jsonl")
        gold_by_qid[qid] = r
    if not target_qids:
        target_qids = [r["qid"] for r in split_rows]
    if len(target_qids) != len(set(target_qids)):
        raise RuntimeError(f"Duplicate qids in manifest target_qids for run_id={run_id}")

    # Verify split bytes & KB build_id against manifest (fail closed on drift)
    if manifest.get("split_sha256"):
        selected_gold = [gold_by_qid[q] for q in target_qids if q in gold_by_qid]
        canon = "\n".join(json.dumps(q, sort_keys=True, ensure_ascii=False) for q in selected_gold)
        actual_split_sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
        if actual_split_sha != manifest["split_sha256"]:
            raise RuntimeError(
                f"Split content mismatch for run_id={run_id}: expected split_sha256={manifest['split_sha256']}, got {actual_split_sha}"
            )

    store = LocalHybridStore(cfg, load_models=False)
    try:
        if manifest.get("kb_build_id") and (not store.build_id or store.build_id != manifest["kb_build_id"]):
            raise RuntimeError(
                f"KB build_id mismatch/missing for run_id={run_id}: manifest={manifest['kb_build_id']} vs current KB={store.build_id!r}"
            )

        report_dir = cfg.resolve_path(cfg.paths.reports_dir) / run_id
        report_dir.mkdir(parents=True, exist_ok=True)

        mode_rows: dict[str, dict[str, dict[str, Any]]] = {}
        missing_by_mode: dict[str, int] = {}
        for m in MODES:
            rows = load_jsonl(run_dir / f"{m}.jsonl")
            by_q: dict[str, dict[str, Any]] = {}
            for r in rows:
                qid = r["qid"]
                if qid in by_q:
                    raise RuntimeError(f"Duplicate qid={qid!r} in {run_dir / f'{m}.jsonl'}")
                by_q[qid] = r
            mode_rows[m] = by_q
            missing_by_mode[m] = sum(1 for qid in target_qids if qid not in by_q)

        common_qids = [
            qid
            for qid in target_qids
            if qid in gold_by_qid
            and qid in mode_rows["single_agent"]
            and qid in mode_rows["multi_agent"]
            and qid in mode_rows["multi_agent_verifier"]
        ]
        if not allow_partial and (len(common_qids) != len(target_qids) or any(v > 0 for v in missing_by_mode.values())):
            raise RuntimeError(
                f"Incomplete run_id={run_id}: target={len(target_qids)}, common_paired={len(common_qids)}, missing={missing_by_mode}. Pass allow_partial=True for partial diagnostics."
            )

        # Validate C -> D pairing by recomputing upstream SHA-256 from scored payloads
        cd_pairing_mismatches = 0
        for qid in common_qids:
            c_row = mode_rows["multi_agent"][qid]
            d_row = mode_rows["multi_agent_verifier"][qid]
            c_tid = c_row.get("trace_id")
            d_parent = d_row.get("parent_c_trace_id")
            c_digest = _recompute_payload_upstream_sha256(c_row)

            # Group D may append newly promoted e_ids only on replaced_with_alternative;
            # strip those verified tail items to reconstruct base upstream evidence.
            promoted_eids = list(d_row.get("verifier_promoted_eids") or [])
            d_ev_list = list(d_row.get("evidence") or [])
            if promoted_eids:
                if d_row.get("verifier_decision") != "replaced_with_alternative" or len(promoted_eids) > len(d_ev_list):
                    cd_pairing_mismatches += 1
                    continue
                tail = d_ev_list[len(d_ev_list) - len(promoted_eids) :]
                tail_eids = [e.get("e_id") for e in tail]
                tail_valid = tail_eids == promoted_eids and all(
                    (body := store.get_article_body(e["doc_id"])) is not None
                    and body[e["start"] : e["end"]] == e["quote"]
                    for e in tail
                )
                if not tail_valid:
                    cd_pairing_mismatches += 1
                    continue
                d_base_ev = d_ev_list[: len(d_ev_list) - len(promoted_eids)]
                d_digest = _recompute_payload_upstream_sha256(d_row, evidence_override=d_base_ev)
            else:
                d_digest = _recompute_payload_upstream_sha256(d_row)

            if not c_tid or not d_parent or d_parent != c_tid:
                cd_pairing_mismatches += 1
            elif c_digest != d_digest:
                cd_pairing_mismatches += 1
            elif c_row.get("upstream_sha256") and c_row.get("upstream_sha256") != c_digest:
                cd_pairing_mismatches += 1
            elif d_row.get("upstream_sha256") and d_row.get("upstream_sha256") != d_digest:
                cd_pairing_mismatches += 1

        if not allow_partial and cd_pairing_mismatches > 0:
            raise RuntimeError(
                f"C->D pairing integrity failure for run_id={run_id}: cd_pairing_mismatches={cd_pairing_mismatches}. Pass allow_partial=True for diagnostic inspection."
            )

        # Use the frozen manifest budget for cap_violations (not mutable current config)
        manifest_budget = manifest.get("budget") or cfg.budget.model_dump()
        cap_max_calls = int(manifest_budget.get("max_llm_calls", cfg.budget.max_llm_calls))
        cap_max_searches = int(manifest_budget.get("max_searches", cfg.budget.max_searches))
        cap_max_chunks = int(manifest_budget.get("max_chunks", cfg.budget.max_chunks))
        cap_max_win_reads = int(manifest_budget.get("max_window_reads", cfg.budget.max_window_reads))
        cap_max_evidence = int(manifest_budget.get("max_evidence", cfg.budget.max_evidence))
        cap_max_wall_ms = float(manifest_budget.get("max_wall_time_seconds", cfg.budget.max_wall_time_seconds)) * 1000.0 + 1000.0

        # Pre-align gold evidence & compute alignment statistics
        gold_aligned: dict[str, dict[str, Any]] = {}
        total_gold_items = 0
        total_url_aligned = 0
        total_fact_aligned = 0
        for qid in common_qids:
            g = gold_by_qid[qid]
            if g["question_type"] != "null_query":
                info = _locate_gold_facts(g["evidence_list"], store)
                gold_aligned[qid] = info
                total_gold_items += info["total_items"]
                total_url_aligned += info["url_aligned"]
                total_fact_aligned += info["fact_aligned"]
            else:
                gold_aligned[qid] = {
                    "total_items": 0,
                    "url_aligned": 0,
                    "fact_aligned": 0,
                    "gold_doc_ids": set(),
                    "gold_spans": [],
                }

        mode_metrics: dict[str, Any] = {}
        primary_series: dict[str, list[float]] = {m: [] for m in MODES}

        for m in MODES:
            overall_primary: list[float] = []
            overall_sub: list[float] = []
            by_type_primary: dict[str, list[float]] = defaultdict(list)

            status_counts: Counter[str] = Counter()
            verifier_decisions: Counter[str] = Counter()
            answered_count = 0
            answered_correct = 0
            null_correct = 0
            null_false_answer = 0
            null_errors = 0
            null_total = 0

            ans_over_abstain = 0
            ans_errors = 0
            ans_total = 0

            ret_stage_scores: dict[str, list[dict[str, float | None]]] = {
                "retrieved": [],
                "evidence_pool": [],
                "final_citations": [],
            }
            full_ev_but_wrong = 0
            full_ev_count = 0

            latencies: list[float] = []
            total_prompt_tok = 0
            total_comp_tok = 0
            total_cached_tok = 0
            total_cost_idle = 0.0
            total_cost_peak = 0.0
            total_logical_calls = 0
            total_raw_attempts = 0
            total_searches = 0
            max_logical_calls = 0
            max_raw_attempts = 0
            max_searches_seen = 0
            cap_violations = 0
            total_quotes_submitted = 0
            total_quotes_verified = 0
            total_stored_quotes = 0
            valid_stored_quotes = 0

            for qid in common_qids:
                gold = gold_by_qid[qid]
                rec = mode_rows[m][qid]
                qtype = gold["question_type"]
                gold_ans = gold["answer"]

                res_obj = rec["result"]
                status = res_obj["status"]
                status_counts[status] += 1
                if rec.get("verifier_decision"):
                    verifier_decisions[rec["verifier_decision"]] += 1

                pred_ans = res_obj.get("answer", "") if status != "error" else ""
                prim = 1.0 if is_primary_correct(qtype, status, pred_ans, gold_ans) else 0.0
                sub = 1.0 if is_lenient_substring_match(qtype, status, pred_ans, gold_ans) else 0.0

                if status == "answered":
                    answered_count += 1
                    if prim >= 1.0:
                        answered_correct += 1

                overall_primary.append(prim)
                overall_sub.append(sub)
                primary_series[m].append(prim)
                by_type_primary[qtype].append(prim)

                if qtype == "null_query":
                    null_total += 1
                    if status == "abstained":
                        null_correct += 1
                    elif status == "error":
                        null_errors += 1
                    else:
                        null_false_answer += 1
                else:
                    ans_total += 1
                    if status == "abstained":
                        ans_over_abstain += 1
                    elif status == "error":
                        ans_errors += 1

                    gold_info = gold_aligned[qid]
                    ret_spans = [(w["doc_id"], int(w["start"]), int(w["end"])) for w in rec.get("retrieved_windows", [])]
                    ev_list = rec.get("evidence", [])
                    ev_spans = [(e["doc_id"], int(e["start"]), int(e["end"])) for e in ev_list]

                    ev_map = {e["e_id"]: e for e in ev_list}
                    cited_ids = {
                        eid
                        for cl in res_obj.get("claims", [])
                        for eid in cl.get("e_ids", [])
                        if eid in ev_map
                    }
                    cited_spans = [
                        (ev_map[eid]["doc_id"], int(ev_map[eid]["start"]), int(ev_map[eid]["end"]))
                        for eid in cited_ids
                    ]

                    r_ret = _stage_recall(gold_info, ret_spans)
                    r_ev = _stage_recall(gold_info, ev_spans)
                    r_cit = _stage_recall(gold_info, cited_spans)
                    ret_stage_scores["retrieved"].append(r_ret)
                    ret_stage_scores["evidence_pool"].append(r_ev)
                    ret_stage_scores["final_citations"].append(r_cit)

                    if r_ev["full_doc_recall"] == 1.0:
                        full_ev_count += 1
                        if prim < 1.0:
                            full_ev_but_wrong += 1

                total_quotes_submitted += int(rec.get("quotes_submitted", 0))
                total_quotes_verified += int(rec.get("quotes_verified", 0))
                for e in rec.get("evidence", []):
                    total_stored_quotes += 1
                    body = store.get_article_body(e["doc_id"])
                    if body is not None and body[e["start"] : e["end"]] == e["quote"]:
                        valid_stored_quotes += 1

                wall_ms = float(rec.get("wall_time_ms", 0.0))
                latencies.append(wall_ms)
                u = rec.get("usage", {})
                b_d = rec.get("budget", {})
                total_prompt_tok += int(u.get("prompt_tokens", 0))
                total_comp_tok += int(u.get("completion_tokens", 0))
                total_cached_tok += int(u.get("cached_tokens", 0))
                total_cost_idle += float(u.get("cost_rmb_idle", 0.0))
                total_cost_peak += float(u.get("cost_rmb_peak", 0.0))
                l_calls = int(u.get("logical_calls", u.get("calls", 0)))
                r_attempts = int(u.get("raw_attempts", u.get("calls", 0)))
                s_used = int(b_d.get("searches_used", 0))
                c_req = int(b_d.get("chunks_requested", 0))
                w_reads = int(b_d.get("window_reads_used", 0))
                ev_len = len(rec.get("evidence", []))
                total_logical_calls += l_calls
                total_raw_attempts += r_attempts
                total_searches += s_used
                max_logical_calls = max(max_logical_calls, l_calls)
                max_raw_attempts = max(max_raw_attempts, r_attempts)
                max_searches_seen = max(max_searches_seen, s_used)
                # Audit ALL hard budget dimensions (including controller calls & invalid/negative telemetry)
                ctrl_calls = int(b_d.get("llm_calls_used", 0))
                if (
                    not np.isfinite(wall_ms)
                    or wall_ms < 0
                    or l_calls < 0
                    or ctrl_calls < 0
                    or s_used < 0
                    or l_calls > cap_max_calls
                    or ctrl_calls > cap_max_calls
                    or s_used > cap_max_searches
                    or c_req > cap_max_chunks
                    or w_reads > cap_max_win_reads
                    or ev_len > cap_max_evidence
                    or wall_ms > cap_max_wall_ms
                ):
                    cap_violations += 1

            def _avg_stage(items: list[dict[str, float | None]]) -> dict[str, float | None]:
                if not items:
                    return {}
                out: dict[str, float | None] = {}
                for k in items[0].keys():
                    vals = [x[k] for x in items if x[k] is not None]
                    out[k] = round(float(np.mean(vals)), 4) if vals else None
                return out

            type_means = [float(np.mean(by_type_primary[qt])) for qt in QUESTION_TYPES if by_type_primary[qt]]
            macro_acc = float(np.mean(type_means)) if type_means else 0.0
            n_q = max(1, len(common_qids))
            mode_metrics[m] = {
                "n_questions": len(common_qids),
                "primary_micro_acc": round(float(np.mean(overall_primary)), 4) if overall_primary else 0.0,
                "primary_macro_acc": round(macro_acc, 4),
                "lenient_substring_acc": round(float(np.mean(overall_sub)), 4) if overall_sub else 0.0,
                "answered_precision": round(answered_correct / answered_count, 4) if answered_count else None,
                "answered_coverage": round(answered_count / n_q, 4),
                "wrong_among_answered_rate": (
                    round((answered_count - answered_correct) / answered_count, 4) if answered_count else None
                ),
                "by_type_primary_acc": {
                    qt: round(float(np.mean(by_type_primary[qt])), 4) for qt in QUESTION_TYPES if by_type_primary[qt]
                },
                "status_counts": dict(status_counts),
                "verifier_decisions": dict(verifier_decisions) if verifier_decisions else None,
                "null_metrics": {
                    "total": null_total,
                    "correct_abstain_rate": round(null_correct / max(1, null_total), 4) if null_total else None,
                    "false_answer_rate": round(null_false_answer / max(1, null_total), 4) if null_total else None,
                    "error_rate": round(null_errors / max(1, null_total), 4) if null_total else None,
                },
                "answerable_metrics": {
                    "total": ans_total,
                    "over_abstain_rate": round(ans_over_abstain / max(1, ans_total), 4) if ans_total else None,
                    "error_rate": round(ans_errors / max(1, ans_total), 4) if ans_total else None,
                    "full_doc_in_evidence_count": full_ev_count,
                    "full_doc_in_evidence_but_wrong_rate": (
                        round(full_ev_but_wrong / full_ev_count, 4) if full_ev_count else None
                    ),
                },
                "retrieval_stages": {k: _avg_stage(v) for k, v in ret_stage_scores.items()},
                "quote_verification": {
                    "submitted": total_quotes_submitted,
                    "accepted": total_quotes_verified,
                    "accept_rate": (
                        round(total_quotes_verified / total_quotes_submitted, 4) if total_quotes_submitted else None
                    ),
                    "stored_integrity_rate": (
                        round(valid_stored_quotes / total_stored_quotes, 4) if total_stored_quotes else None
                    ),
                },
                "efficiency": {
                    "avg_searches": round(total_searches / n_q, 2),
                    "max_searches": max_searches_seen,
                    "avg_logical_llm_calls": round(total_logical_calls / n_q, 2),
                    "max_logical_llm_calls": max_logical_calls,
                    "avg_raw_llm_attempts": round(total_raw_attempts / n_q, 2),
                    "max_raw_llm_attempts": max_raw_attempts,
                    "cap_violations": cap_violations,
                    "total_prompt_tokens": total_prompt_tok,
                    "total_completion_tokens": total_comp_tok,
                    "total_cached_tokens": total_cached_tok,
                    "total_cost_rmb_idle": round(total_cost_idle, 4),
                    "total_cost_rmb_peak": round(total_cost_peak, 4),
                    "p50_latency_ms": round(float(np.percentile(latencies, 50)), 1) if latencies else 0.0,
                    "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
                    "max_latency_ms": round(max(latencies), 1) if latencies else 0.0,
                },
            }

        # Paired Verifier Net Gain (D vs C), Transitions, All-Missing Gate Price, Shadow Rescues
        per_qid_records: list[dict[str, Any]] = []
        error_cases: list[dict[str, Any]] = []
        v_fix = 0
        v_reg = 0
        v_null_fix = 0
        v_ans_over_reject = 0
        v_alt_fix = 0
        v_observable_changes = 0
        v_trans: Counter[str] = Counter()
        shadow_stats: Counter[str] = Counter()
        all_missing_gate: Counter[str] = Counter()

        for idx, qid in enumerate(common_qids):
            gold = gold_by_qid[qid]
            qtype = gold["question_type"]
            p_b = primary_series["single_agent"][idx]
            p_c = primary_series["multi_agent"][idx]
            p_d = primary_series["multi_agent_verifier"][idx]
            c_rec = mode_rows["multi_agent"][qid]
            d_rec = mode_rows["multi_agent_verifier"][qid]

            c_events = c_rec.get("events", [])
            if any(ev.get("stage") in ("all_missing_null_gate", "writer_skipped_no_evidence") for ev in c_events):
                all_missing_gate["total_triggered"] += 1
                if qtype == "null_query":
                    all_missing_gate["null_protected"] += 1
                else:
                    all_missing_gate["answerable_lost"] += 1

            for ev in d_rec.get("events", []):
                if ev.get("stage") == "verifier_shadow_rescue" and ev.get("valid"):
                    shadow_stats["total_valid"] += 1
                    sh_ans = str(ev.get("proposed_answer", ""))
                    if qtype == "null_query":
                        shadow_stats["on_null_false_answer"] += 1
                    elif is_exact_match(sh_ans, gold["answer"]):
                        shadow_stats["would_be_right"] += 1
                    else:
                        shadow_stats["would_be_wrong"] += 1

            changed = (
                c_rec["result"]["status"] != d_rec["result"]["status"]
                or c_rec["result"].get("answer") != d_rec["result"].get("answer")
            )
            if changed:
                v_observable_changes += 1
                c_st = c_rec["result"]["status"]
                d_st = d_rec["result"]["status"]
                if p_c == 0.0 and p_d == 1.0:
                    v_trans["wrong_to_right"] += 1
                elif p_c == 1.0 and p_d == 0.0:
                    if d_st == "abstained":
                        v_trans["right_to_abstain"] += 1
                    else:
                        v_trans["right_to_wrong"] += 1
                elif p_c == 0.0 and p_d == 0.0:
                    if c_st == "answered" and d_st == "abstained":
                        v_trans["wrong_to_abstain"] += 1
                    else:
                        v_trans["wrong_to_wrong_changed"] += 1
            else:
                v_trans["unchanged"] += 1

            if p_c == 0.0 and p_d == 1.0:
                v_fix += 1
                if qtype == "null_query":
                    v_null_fix += 1
                elif d_rec.get("verifier_decision") in ("alternative_accepted", "replaced_with_alternative"):
                    v_alt_fix += 1
            elif p_c == 1.0 and p_d == 0.0:
                v_reg += 1
                if qtype != "null_query" and d_rec["result"]["status"] == "abstained":
                    v_ans_over_reject += 1

            row_summary = {
                "qid": qid,
                "question_type": qtype,
                "query": gold["query"],
                "gold_answer": gold["answer"],
                "gold_doc_ids": sorted(gold_aligned[qid]["gold_doc_ids"]),
                "single_agent": {
                    "status": mode_rows["single_agent"][qid]["result"]["status"],
                    "answer": mode_rows["single_agent"][qid]["result"].get("answer", ""),
                    "correct": p_b,
                    "retrieved_doc_ids": mode_rows["single_agent"][qid].get("retrieved_doc_ids", []),
                },
                "multi_agent": {
                    "status": c_rec["result"]["status"],
                    "answer": c_rec["result"].get("answer", ""),
                    "correct": p_c,
                    "retrieved_doc_ids": c_rec.get("retrieved_doc_ids", []),
                    "evidence_doc_ids": sorted({e["doc_id"] for e in c_rec.get("evidence", [])}),
                },
                "multi_agent_verifier": {
                    "status": d_rec["result"]["status"],
                    "answer": d_rec["result"].get("answer", ""),
                    "correct": p_d,
                    "verifier_decision": d_rec.get("verifier_decision"),
                    "verifier_events": [
                        ev for ev in d_rec.get("events", []) if str(ev.get("stage", "")).startswith("verifier")
                    ],
                },
            }
            per_qid_records.append(row_summary)
            if p_b < 1.0 or p_c < 1.0 or p_d < 1.0:
                error_cases.append(row_summary)

        n_common = max(1, len(common_qids))
        # Actual paired execution spend = B + D (D reuses C's persisted upstream)
        shared_idle = round(
            mode_metrics["single_agent"]["efficiency"]["total_cost_rmb_idle"]
            + mode_metrics["multi_agent_verifier"]["efficiency"]["total_cost_rmb_idle"],
            4,
        )
        shared_peak = round(
            mode_metrics["single_agent"]["efficiency"]["total_cost_rmb_peak"]
            + mode_metrics["multi_agent_verifier"]["efficiency"]["total_cost_rmb_peak"],
            4,
        )
        verifier_inc_idle = round(
            mode_metrics["multi_agent_verifier"]["efficiency"]["total_cost_rmb_idle"]
            - mode_metrics["multi_agent"]["efficiency"]["total_cost_rmb_idle"],
            4,
        )
        summary = {
            "run_id": run_id,
            "split_name": split_name,
            "target_questions": len(target_qids),
            "common_paired_questions": len(common_qids),
            "missing_by_mode": missing_by_mode,
            "cd_pairing_mismatches": cd_pairing_mismatches,
            "shared_execution_cost_rmb": {
                "idle": shared_idle,
                "peak": shared_peak,
                "verifier_incremental_idle": verifier_inc_idle,
            },
            "gold_alignment": {
                "total_gold_items": total_gold_items,
                "url_aligned_rate": round(total_url_aligned / max(1, total_gold_items), 4) if total_gold_items else None,
                "fact_aligned_rate": round(total_fact_aligned / max(1, total_gold_items), 4) if total_gold_items else None,
            },
            "modes": mode_metrics,
            "verifier_net_gain": {
                "observable_changes": v_observable_changes,
                "fix_count": v_fix,
                "regression_count": v_reg,
                "net_gain_count": v_fix - v_reg,
                "net_gain_rate": round((v_fix - v_reg) / n_common, 4),
                "null_fixes": v_null_fix,
                "alternative_answer_fixes": v_alt_fix,
                "answerable_over_rejections": v_ans_over_reject,
                "transitions": dict(v_trans),
                "shadow_rescues": dict(shadow_stats),
            },
            "all_missing_gate": dict(all_missing_gate),
            "paired_bootstrap_95ci": {
                "multi_agent_vs_single_agent": _paired_bootstrap_ci(
                    primary_series["single_agent"],
                    primary_series["multi_agent"],
                    n_boot=cfg.eval.bootstrap_samples,
                    seed=cfg.eval.seed,
                ),
                "multi_agent_verifier_vs_multi_agent": _paired_bootstrap_ci(
                    primary_series["multi_agent"],
                    primary_series["multi_agent_verifier"],
                    n_boot=cfg.eval.bootstrap_samples,
                    seed=cfg.eval.seed,
                ),
                "multi_agent_verifier_vs_single_agent": _paired_bootstrap_ci(
                    primary_series["single_agent"],
                    primary_series["multi_agent_verifier"],
                    n_boot=cfg.eval.bootstrap_samples,
                    seed=cfg.eval.seed,
                ),
            },
        }

        (report_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        with open(report_dir / "per_qid.jsonl", "w", encoding="utf-8") as f:
            for r in per_qid_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(report_dir / "error_cases.jsonl", "w", encoding="utf-8") as f:
            for r in error_cases:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        return summary
    finally:
        store.close()
