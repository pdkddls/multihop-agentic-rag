from __future__ import annotations

import json
from pathlib import Path

import pytest

from multihop_eval.metrics import is_exact_match, is_lenient_substring_match, is_primary_correct, normalize_answer
from multihop_eval.runs import RunLedger
from multihop_rag.config import AppConfig
from multihop_rag.contracts import (
    Answered,
    Candidate,
    Claim,
    DefectSpec,
    DeferredSearch,
    DraftCandidate,
    DraftNoCandidate,
    Evidence,
    EvidenceRef,
    Need,
    Plan,
    PlannedSearch,
    PremiseAudit,
    SearchFilters,
    VerifierAlternative,
    VerifierOut,
    Window,
    WriterCandidate,
    WriterClaim,
    WriterDraftCandidate,
    WriterDraftEnvelope,
)
from multihop_rag.pipeline import (
    BudgetController,
    RunRecord,
    _pack_visible_context,
    compute_upstream_sha256,
    evaluate_verifier,
    resolve_writer_candidate,
    verify_candidate_deterministic,
)
from multihop_rag.store import LocalHybridStore, chunk_article_body, compile_fts_query


def test_chunk_article_body_exact_spans_and_long_token() -> None:
    body = "First sentence is here. Second sentence follows quickly.\n\n" + ("A" * 500) + " tailword."
    spans = chunk_article_body(body, target_words=40, overlap_words=10, max_chars=200)
    assert len(spans) >= 4
    for st, ed in spans:
        assert 0 <= st < ed <= len(body)
        assert (ed - st) <= 200
    assert any("tailword." in body[st:ed] for st, ed in spans)


def test_compile_fts_query_unicode_and_x_entity() -> None:
    q = 'Did "X" acquire Beyoncé-Co & NOT 2023?'
    expr = compile_fts_query(q)
    assert '"X"' in expr
    assert '"Beyoncé"' in expr
    assert '"2023"' in expr
    assert '"NOT"' not in expr


def test_plan_validation_rules() -> None:
    p = Plan(
        needs=[
            Need(id="N1", requirement="Find author", fallback_query="author paper"),
            Need(id="N2", requirement="Find university", fallback_query="university phd"),
        ],
        first=[PlannedSearch(need_ids=["N1"], query="paper first author")],
        deferred=DeferredSearch(
            target_need_ids=["N2"],
            bind_from="N1",
            query_template="{anchor} PhD university",
        ),
    )
    assert len(p.needs) == 2

    with pytest.raises(ValueError):
        DeferredSearch(target_need_ids=["N2"], bind_from="N1", query_template="bad {other} placeholder")

    with pytest.raises(ValueError):
        SearchFilters(published_from="2023-02-30")  # invalid calendar date

    with pytest.raises(ValueError):
        SearchFilters(published_from="2023-10-10", published_to="2023-10-01")


def test_bm25_column_weights_title_beats_body_beats_source(tmp_path: Path) -> None:
    """Verify FTS5 BM25 column weights: title=2.0 > body=1.0 > source=0.5."""
    corpus = [
        {
            "title": "Routine market wrap",
            "author": "",
            "source": "Zebrawire",
            "published_at": "2023-10-01",
            "category": "business",
            "url": "https://example.com/1",
            "body": "Markets closed higher today without major surprises.",
        },
        {
            "title": "Routine market wrap",
            "author": "",
            "source": "DailyNews",
            "published_at": "2023-10-01",
            "category": "business",
            "url": "https://example.com/2",
            "body": "Analysts mentioned Zebrawire in passing during the call.",
        },
        {
            "title": "Zebrawire quarterly earnings",
            "author": "",
            "source": "DailyNews",
            "published_at": "2023-10-01",
            "category": "business",
            "url": "https://example.com/3",
            "body": "Markets closed higher today without major surprises.",
        },
    ]
    corpus_file = tmp_path / "corpus.json"
    corpus_file.write_text(json.dumps(corpus), encoding="utf-8")

    cfg = AppConfig(project_root=tmp_path)
    cfg.paths.raw_corpus = str(corpus_file)
    store = LocalHybridStore(cfg, load_models=False)
    store.build_from_corpus(encode_dense=False)

    bm25_hits = store._bm25_search("Zebrawire", limit=3, filters=None)
    ranked_docs = [cid.split("_c")[0] for cid, _ in bm25_hits]
    # doc_0002 has match in title (2.0), doc_0001 in body (1.0), doc_0000 in source (0.5)
    assert ranked_docs[0] == "doc_0002"
    assert ranked_docs[-1] == "doc_0000"
    store.close()


def test_quote_verification_whitespace_and_smart_quotes(tmp_path: Path) -> None:
    corpus = [
        {
            "title": "Alpha Launches New Chip",
            "author": "Jane Doe",
            "source": "TechCrunch",
            "published_at": "2023-10-01T10:00:00+00:00",
            "category": "technology",
            "url": "https://example.com/alpha",
            "body": "Alpha Corp announced the X1 chip.\nThe company   plans to ship in 2024.",
        }
    ]
    corpus_file = tmp_path / "corpus.json"
    corpus_file.write_text(json.dumps(corpus), encoding="utf-8")
    cfg = AppConfig(project_root=tmp_path)
    cfg.paths.raw_corpus = str(corpus_file)
    store = LocalHybridStore(cfg, load_models=False)
    store.build_from_corpus(encode_dense=False)

    win = store.search_chunks("Alpha X1", top_k=1, use_rerank=False)[0].window
    # Smart quotes + collapsed spaces still map back to exact original body slice
    loc = store.verify_quote_in_window(win, "“The company plans to ship in 2024.”")
    assert loc is not None
    st, ed, exact_q = loc
    assert exact_q == "The company   plans to ship in 2024."
    assert store.get_article_body(win.doc_id)[st:ed] == exact_q

    # Paraphrased quote MUST still fail
    assert store.verify_quote_in_window(win, "The company shipped in 2024.") is None
    store.close()


def test_evidence_ref_and_blank_answer_validation() -> None:
    from pydantic import ValidationError
    from multihop_rag.contracts import QuotePick, SingleAnswerAction, SingleClaimDraft

    # Valid EvidenceRef forms (including explicit None on unused fields)
    r1 = EvidenceRef(e_id="E1", window_id=None, quote=None)
    assert r1.e_id == "E1" and r1.window_id is None
    r2 = EvidenceRef(e_id=None, window_id="doc_0001_c000", quote="exact quote")
    assert r2.e_id is None and r2.window_id == "doc_0001_c000"

    # Invalid EvidenceRef forms: neither, partial, or both
    with pytest.raises(ValidationError):
        EvidenceRef()
    with pytest.raises(ValidationError):
        EvidenceRef(e_id="E1", window_id="w1", quote="q")
    with pytest.raises(ValidationError):
        EvidenceRef(window_id="w1")

    # Whitespace-only answers must fail validation across SingleAnswerAction, WriterCandidate, VerifierAlternative
    with pytest.raises(ValidationError):
        SingleAnswerAction(
            action="answer",
            answer="   ",
            claims=[SingleClaimDraft(text="c", quotes=[QuotePick(window_id="w1", quote="q")])],
        )
    with pytest.raises(ValidationError):
        WriterCandidate(answer="   ", claims=[WriterClaim(text="c", refs=[EvidenceRef(e_id="E1")])])
    with pytest.raises(ValidationError):
        VerifierAlternative(answer="  ", claims=[WriterClaim(text="c", refs=[EvidenceRef(e_id="E1")])])


def test_primary_metrics_and_ledger_roundtrip(tmp_path: Path) -> None:
    assert is_primary_correct("null_query", "abstained", "Insufficient information.", "Insufficient information.")
    assert not is_primary_correct("null_query", "error", "", "Insufficient information.")
    assert not is_primary_correct("null_query", "answered", "Insufficient information.", "Insufficient information.")
    assert not is_primary_correct("comparison_query", "abstained", "Insufficient information.", "Yes")
    assert not is_lenient_substring_match("comparison_query", "answered", "No, not yes", "Yes")

    ledger = RunLedger(tmp_path / "ledger.sqlite")
    plan = Plan(
        needs=[Need(id="N1", requirement="r", fallback_query="q")],
        first=[PlannedSearch(need_ids=["N1"], query="q")],
    )
    ev = [
        Evidence(
            e_id="E1", doc_id="doc_0000", start=0, end=4, quote="test", title="t", source="s", published_at="2023-10-01"
        )
    ]
    cand = Candidate(answer="Yes", claims=[Claim(text="c", e_ids=["E1"])])
    draft = DraftCandidate(status="candidate", value=cand)
    rec = RunRecord(
        mode="multi_agent",
        question="q?",
        trace_id="ma_1234",
        result=Answered(answer="Yes", claims=cand.claims),
        plan=plan,
        evidence=ev,
        draft=draft,
        upstream_sha256=compute_upstream_sha256(plan, ev, draft),
    )
    ledger.put_once("q_0001", "multi_agent", {"qid": "q_0001", **rec.to_dict("deepseek-flash")})
    loaded = ledger.get("q_0001", "multi_agent")
    assert loaded is not None
    rehydrated = RunRecord.from_persisted_dict(loaded)
    assert rehydrated.trace_id == "ma_1234"
    assert rehydrated.upstream_sha256 == rec.upstream_sha256
    ledger.close()


def test_budget_controller() -> None:
    cfg = AppConfig()
    b = BudgetController(cfg)
    assert b.reserve_search(10) == 4  # capped by per_search_k_cap=4
    assert b.reserve_search(4) == 4
    assert b.reserve_search(4) == 4
    assert b.reserve_search(4) == 4
    assert b.reserve_search(4) == 0
    assert normalize_answer("  Insufficient information. ") == "insufficient information"
    assert is_exact_match("Insufficient information.", "insufficient information")


def test_recovery_and_common_budget_cap() -> None:
    import asyncio
    from multihop_rag.contracts import SearchFilters, Window
    from multihop_rag.pipeline import (
        _choose_fallback_query_and_filters,
        _select_target_window_for_expand,
        run_verifier_on_multi_agent,
    )

    n2 = Need(id="N2", requirement="Find the Engadget review of EP-133 Android compatibility", fallback_query="same query")
    q_fb, f_fb, src_fb = _choose_fallback_query_and_filters(
        n2,
        first_query="same query",
        first_filters=SearchFilters(source_ids=["engadget"], published_from="2023-12-01"),
        first_hits=2,
    )
    assert q_fb.lower() != "same query"
    assert src_fb == "requirement_fallback"
    assert "Engadget" in q_fb
    assert f_fb is not None and f_fb.source_ids == ["engadget"] and f_fb.published_from is None

    # Worker-refined query overrides static Planner fallback when materially different
    q_ref, _, src_ref = _choose_fallback_query_and_filters(
        n2,
        first_query="Engadget EP-133 Android phone compatibility standard",
        first_filters=SearchFilters(source_ids=["engadget"]),
        first_hits=4,
        worker_refined_query="Engadget EP-133 Android phone browser Chrome",
    )
    assert src_ref == "worker_refined" and "Chrome" in q_ref

    _, f_zero, _ = _choose_fallback_query_and_filters(
        n2,
        first_query="other query",
        first_filters=SearchFilters(source_ids=["engadget"]),
        first_hits=0,
    )
    assert f_zero is None

    # Window expansion should pick the dedicated body chunk over an insertion-order intro chunk
    w_n1 = Window(window_id="doc_0001_c000", chunk_id="doc_0001_c000", doc_id="doc_0001", start=0, end=10, text="a" * 10, title="T1", source="S1", published_at="2023-10-01")
    w_n2_intro = Window(window_id="doc_0002_c000", chunk_id="doc_0002_c000", doc_id="doc_0002", start=0, end=10, text="intro text", title="T2", source="S2", published_at="2023-10-02")
    w_n2_body = Window(window_id="doc_0002_c016", chunk_id="doc_0002_c016", doc_id="doc_0002", start=500, end=510, text="body terms", title="T2", source="S2", published_at="2023-10-02")
    ev = [Evidence(e_id="E1", doc_id="doc_0001", start=0, end=5, quote="aaaaa", title="t", source="s", published_at="2023-10-01", need_ids=["N1"])]
    chunk_id, target_nid = _select_target_window_for_expand(
        [n2],
        {"N1": [w_n1], "N2": [w_n2_intro, w_n2_body]},
        ev,
        rerank_by_span={("doc_0002", 0, 10): 0.2, ("doc_0002", 500, 510): 0.2},
        dedicated_spans_by_need={"N2": {("doc_0002", 500, 510)}},
    )
    assert chunk_id == "doc_0002_c016"
    assert target_nid == "N2"

    # Shared budget cap: verifier skips when upstream already used max_llm_calls
    cfg = AppConfig()
    plan = Plan(needs=[Need(id="N1", requirement="r", fallback_query="q")], first=[PlannedSearch(need_ids=["N1"], query="q")])
    cand = Candidate(answer="Yes", claims=[Claim(text="c", e_ids=["E1"])])
    ma_rec = RunRecord(
        mode="multi_agent",
        question="q?",
        trace_id="ma_cap",
        result=Answered(answer="Yes", claims=cand.claims),
        budget={"llm_calls_used": cfg.budget.max_llm_calls},
        plan=plan,
        evidence=ev,
        draft=DraftCandidate(status="candidate", value=cand),
        wall_time_ms=1000.0,
    )
    mav_rec = asyncio.run(run_verifier_on_multi_agent(ma_rec, store=None, llm=None, cfg=cfg))  # type: ignore[arg-type]
    assert mav_rec.verifier_decision == "budget_skipped"
    assert mav_rec.result == ma_rec.result


def test_context_packing_rescue_and_quote_window_repair(tmp_path: Path) -> None:
    from multihop_rag.pipeline import _verify_quote_in_visible_windows

    corpus = [
        {
            "title": "Card Review",
            "author": "A",
            "source": "Fortune",
            "published_at": "2023-12-12T00:00:00+00:00",
            "category": "business",
            "url": "https://example.com/card",
            "body": "Intro text. Cardholders can get 20% back as a statement credit on Delta flights. Repeated phrase. Repeated phrase.",
        },
        {
            "title": "Second Article",
            "author": "B",
            "source": "TechCrunch",
            "published_at": "2023-12-13T00:00:00+00:00",
            "category": "tech",
            "url": "https://example.com/second",
            "body": "Lourdes Gurriel Jr. signed a three-year contract worth $42 million with the Arizona Diamondbacks.",
        },
    ]
    raw_path = tmp_path / "corpus.json"
    raw_path.write_text(json.dumps(corpus), encoding="utf-8")
    cfg = AppConfig(project_root=tmp_path)
    cfg.paths.raw_corpus = str(raw_path)
    store = LocalHybridStore(cfg, load_models=False)
    store.build_from_corpus(encode_dense=False)
    body0 = store.get_article_body("doc_0000")
    body1 = store.get_article_body("doc_0001")
    assert body0 is not None and body1 is not None

    # Context packing: N1 covered by Worker evidence; N2 uncovered gets top-1 rescue window
    plan = Plan(
        needs=[
            Need(id="N1", requirement="Check Delta credit", fallback_query="Delta credit"),
            Need(id="N2", requirement="Check contract amount", fallback_query="Gurriel contract"),
        ],
        first=[
            PlannedSearch(need_ids=["N1"], query="Delta credit"),
            PlannedSearch(need_ids=["N2"], query="Gurriel contract"),
        ],
    )
    w_doc0 = Window(window_id="doc_0000_c000", chunk_id="doc_0000_c000", doc_id="doc_0000", start=0, end=len(body0), text=body0, title="Card Review", source="Fortune", published_at="2023-12-12")
    w_doc1 = Window(window_id="doc_0001_c000", chunk_id="doc_0001_c000", doc_id="doc_0001", start=0, end=len(body1), text=body1, title="Second Article", source="TechCrunch", published_at="2023-12-13")
    q0 = "Cardholders can get 20% back as a statement credit on Delta flights."
    st0 = body0.index(q0)
    ev = [
        Evidence(e_id="E1", doc_id="doc_0000", start=st0, end=st0 + len(q0), quote=q0, title="Card Review", source="Fortune", published_at="2023-12-12", need_ids=["N1"])
    ]
    vis_ev, packed_wins, payloads, omitted, meta = _pack_visible_context(
        plan=plan,
        evidence=ev,
        windows_by_need={"N1": [w_doc0], "N2": [w_doc1]},
        retrieved_windows=[w_doc0, w_doc1],
        rerank_by_span={("doc_0000", 0, len(body0)): 0.9, ("doc_0001", 0, len(body1)): 0.8},
        store=store,
        max_windows=6,
        max_tokens=2400,
    )
    assert len(vis_ev) == 1 and not omitted
    assert meta["parent_window_count"] == 1 and meta["rescue_window_count"] == 1
    assert [p["role"] for p in payloads] == ["parent", "rescue"]

    # Writer resolves E1 plus inline quote from rescue window
    wc_good = WriterCandidate(
        answer="Lourdes Gurriel Jr.",
        claims=[
            WriterClaim(text="Delta credit exists.", refs=[EvidenceRef(e_id="E1")]),
            WriterClaim(
                text="Gurriel signed for $42 million.",
                refs=[EvidenceRef(window_id="doc_0001_c000", quote="Lourdes Gurriel Jr. signed a three-year contract worth $42 million")],
            ),
        ],
    )
    cand, new_ev, prom, _, _, errs, _ = resolve_writer_candidate(
        wc_good, ev, {"E1"}, {w.window_id: w for w in packed_wins}, 16, store
    )
    assert cand is not None and not errs and prom == ["E2"] and len(new_ev) == 2

    # Rejected inline quote must roll back temp evidence without mutating base store
    wc_bad = WriterCandidate(
        answer="Wrong",
        claims=[
            WriterClaim(text="Valid.", refs=[EvidenceRef(window_id="doc_0001_c000", quote="Lourdes Gurriel Jr. signed")]),
            WriterClaim(text="Hallucinated.", refs=[EvidenceRef(window_id="doc_0001_c000", quote="not in text at all")]),
        ],
    )
    cand_b, ev_after_b, prom_b, _, _, errs_b, _ = resolve_writer_candidate(
        wc_bad, ev, {"E1"}, {w.window_id: w for w in packed_wins}, 16, store
    )
    assert cand_b is None and errs_b and prom_b == [] and len(ev_after_b) == 1

    # 2. Unambiguous wrong-window-ID repair vs ambiguous rejection
    w1 = Window(window_id="doc_0000_c000", chunk_id="doc_0000_c000", doc_id="doc_0000", start=0, end=12, text=body0[0:12], title="Card Review", source="Fortune", published_at="2023-12-12")
    w2 = Window(window_id="doc_0000_c001", chunk_id="doc_0000_c001", doc_id="doc_0000", start=12, end=len(body0), text=body0[12:], title="Card Review", source="Fortune", published_at="2023-12-12")
    w2_overlap = Window(window_id="doc_0000_c002", chunk_id="doc_0000_c002", doc_id="doc_0000", start=10, end=len(body0), text=body0[10:], title="Card Review", source="Fortune", published_at="2023-12-12")
    visible = {w1.window_id: w1, w2.window_id: w2, w2_overlap.window_id: w2_overlap}

    win_r, st, ed, exact_q, diag = _verify_quote_in_visible_windows("doc_0000_c000", q0, visible, store)
    assert win_r is not None and diag["status"] == "repaired_window_id" and body0[st:ed] == exact_q

    p1 = body0.index("Repeated phrase.")
    p2 = body0.rindex("Repeated phrase.")
    w_dup1 = Window(window_id="doc_0000_d1", chunk_id="doc_0000_d1", doc_id="doc_0000", start=p1, end=p2, text=body0[p1:p2], title="Card Review", source="Fortune", published_at="2023-12-12")
    w_dup2 = Window(window_id="doc_0000_d2", chunk_id="doc_0000_d2", doc_id="doc_0000", start=p2, end=len(body0), text=body0[p2:], title="Card Review", source="Fortune", published_at="2023-12-12")
    win_amb, _, _, _, diag_amb = _verify_quote_in_visible_windows(
        "doc_0000_c000", "Repeated phrase.", {"doc_0000_c000": w1, "doc_0000_d1": w_dup1, "doc_0000_d2": w_dup2}, store
    )
    assert win_amb is None and diag_amb["reason"] == "ambiguous_window_repair"
    store.close()


def test_e2e_offline_bcd_and_resume_pairing(tmp_path: Path) -> None:
    """Offline end-to-end B/C/D orchestration with scripted LLM, RunLedger race safety, and strict score_run."""
    import asyncio
    from multihop_eval.metrics import score_run
    from multihop_eval.runs import _manifest_fingerprint
    from multihop_rag.contracts import (
        NeedReport,
        QuotePick,
        SingleAgentEnvelope,
        SingleAnswerAction,
        SingleClaimDraft,
        SingleSearchAction,
        WorkerOut,
    )
    from multihop_rag.llm import LLMResult, UsageStats
    from multihop_rag.pipeline import (
        LRUToolCache,
        run_multi_agent,
        run_single_agent,
        run_verifier_on_multi_agent,
    )

    corpus = [
        {
            "title": "Alpha Launch",
            "author": "A",
            "source": "TechCrunch",
            "published_at": "2023-10-10T10:00:00+00:00",
            "category": "tech",
            "url": "https://example.com/alpha",
            "body": "Alpha Corp announced Project Nova on October 10, 2023 in Berlin.",
        },
        {
            "title": "Beta Followup",
            "author": "B",
            "source": "The Verge",
            "published_at": "2023-10-15T10:00:00+00:00",
            "category": "tech",
            "url": "https://example.com/beta",
            "body": "Beta Labs confirmed Project Nova runs locally on consumer GPUs.",
        },
    ]
    raw_path = tmp_path / "corpus.json"
    raw_path.write_text(json.dumps(corpus), encoding="utf-8")
    cfg = AppConfig(project_root=tmp_path)
    cfg.paths.raw_corpus = str(raw_path)
    store = LocalHybridStore(cfg, load_models=False)
    store.build_from_corpus(encode_dense=False)

    class ScriptedLLM:
        def __init__(self) -> None:
            self.sa_step = 0

        async def complete_json(self, *, system_prompt, user_payload, schema_cls, **kwargs):  # type: ignore[no-untyped-def]
            u = UsageStats(prompt_tokens=100, completion_tokens=40, logical_calls=1, raw_attempts=1, latency_ms=10.0, model_seen="deepseek-flash")
            if schema_cls is SingleAgentEnvelope:
                self.sa_step += 1
                if self.sa_step == 1:
                    return LLMResult(
                        parsed=SingleAgentEnvelope(step=SingleSearchAction(action="search", query="Project Nova Alpha Beta", top_k=4)),
                        raw_text="{}",
                        usage=u,
                    )
                return LLMResult(
                    parsed=SingleAgentEnvelope(
                        step=SingleAnswerAction(
                            action="answer",
                            answer="Yes",
                            claims=[
                                SingleClaimDraft(
                                    text="Alpha Corp announced Project Nova.",
                                    quotes=[QuotePick(window_id="doc_0000_c000", quote="Alpha Corp announced Project Nova on October 10, 2023 in Berlin.")],
                                ),
                                SingleClaimDraft(
                                    text="Beta Labs confirmed it runs locally.",
                                    quotes=[QuotePick(window_id="doc_0001_c000", quote="Beta Labs confirmed Project Nova runs locally on consumer GPUs.")],
                                ),
                            ],
                        )
                    ),
                    raw_text="{}",
                    usage=u,
                )
            if schema_cls is Plan:
                return LLMResult(
                    parsed=Plan(
                        needs=[
                            Need(id="N1", requirement="Alpha Corp Project Nova", fallback_query="Alpha Nova"),
                            Need(id="N2", requirement="Beta Labs Project Nova", fallback_query="Beta Nova"),
                        ],
                        first=[
                            PlannedSearch(need_ids=["N1"], query="Alpha Corp Project Nova"),
                            PlannedSearch(need_ids=["N2"], query="Beta Labs Project Nova"),
                        ],
                    ),
                    raw_text="{}",
                    usage=u,
                )
            if schema_cls is WorkerOut:
                nid = user_payload["needs"][0]["id"]
                if nid == "N1":
                    q = QuotePick(window_id="doc_0000_c000", quote="Alpha Corp announced Project Nova on October 10, 2023 in Berlin.")
                else:
                    q = QuotePick(window_id="doc_0001_c000", quote="Beta Labs confirmed Project Nova runs locally on consumer GPUs.")
                return LLMResult(parsed=WorkerOut(reports=[NeedReport(need_id=nid, status="found", quotes=[q])]), raw_text="{}", usage=u)
            if schema_cls is WriterDraftEnvelope:
                return LLMResult(
                    parsed=WriterDraftEnvelope(
                        draft=WriterDraftCandidate(
                            status="candidate",
                            value=WriterCandidate(
                                answer="Yes",
                                claims=[
                                    WriterClaim(text="Alpha Corp announced Project Nova.", refs=[EvidenceRef(e_id="E1")]),
                                    WriterClaim(text="Beta Labs confirmed local GPU support.", refs=[EvidenceRef(e_id="E2")]),
                                ],
                            ),
                        )
                    ),
                    raw_text="{}",
                    usage=u,
                )
            if schema_cls is VerifierOut:
                return LLMResult(
                    parsed=VerifierOut(
                        premises=[
                            PremiseAudit(need_id="N1", status="supported", refs=[EvidenceRef(e_id="E1")]),
                            PremiseAudit(need_id="N2", status="supported", refs=[EvidenceRef(e_id="E2")]),
                        ],
                        verdict="keep",
                        defect=DefectSpec(defect_type="none"),
                        alternative=None,
                    ),
                    raw_text="{}",
                    usage=u,
                )
            raise AssertionError(f"Unexpected schema {schema_cls}")

    llm = ScriptedLLM()
    q_item = {
        "qid": "q_e2e_1",
        "question_type": "comparison_query",
        "query": "Did Alpha Corp announce Project Nova and Beta Labs confirm it runs locally?",
        "answer": "Yes",
        "evidence_list": [
            {"url": "https://example.com/alpha", "fact": "Alpha Corp announced Project Nova on October 10, 2023 in Berlin."},
            {"url": "https://example.com/beta", "fact": "Beta Labs confirmed Project Nova runs locally on consumer GPUs."},
        ],
    }
    splits_dir = cfg.resolve_path(cfg.paths.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    (splits_dir / "tiny.jsonl").write_text(json.dumps(q_item) + "\n", encoding="utf-8")

    async def _run_all() -> tuple[RunRecord, RunRecord, RunRecord]:
        b = await run_single_agent(q_item["query"], store, llm, cfg, cache=LRUToolCache())  # type: ignore[arg-type]
        c = await run_multi_agent(q_item["query"], store, llm, cfg, cache=LRUToolCache())  # type: ignore[arg-type]
        # Persist C and test concurrent INSERT OR IGNORE canonical readback before running D
        run_dir = cfg.resolve_path(cfg.paths.runs_dir) / "e2e_run"
        run_dir.mkdir(parents=True, exist_ok=True)
        ledger = RunLedger(run_dir / "ledger.sqlite")
        ledger.put_once("q_e2e_1", "single_agent", {"qid": "q_e2e_1", **b.to_dict(cfg.llm.model)})
        committed_c = ledger.put_once("q_e2e_1", "multi_agent", {"qid": "q_e2e_1", **c.to_dict(cfg.llm.model)})
        # A second racing write must return the original committed row
        racing_c = ledger.put_once("q_e2e_1", "multi_agent", {"qid": "q_e2e_1", "trace_id": "ma_loser"})
        assert racing_c["trace_id"] == committed_c["trace_id"]
        d = await run_verifier_on_multi_agent(RunRecord.from_persisted_dict(committed_c), store, llm, cfg)  # type: ignore[arg-type]
        ledger.put_once("q_e2e_1", "multi_agent_verifier", {"qid": "q_e2e_1", **d.to_dict(cfg.llm.model)})
        ledger.export_jsonl(run_dir, ["q_e2e_1"])
        ledger.close()
        fp = _manifest_fingerprint(cfg, "tiny", [q_item], store.build_id)
        (run_dir / "manifest.json").write_text(
            json.dumps({"run_id": "e2e_run", "target_qids": ["q_e2e_1"], **fp}), encoding="utf-8"
        )
        return b, c, d

    b_rec, c_rec, d_rec = asyncio.run(_run_all())
    assert b_rec.result.status == "answered" and c_rec.result.status == "answered" and d_rec.result.status == "answered"
    assert d_rec.verifier_decision == "keep_draft"
    store.close()

    summary = score_run(cfg, "e2e_run")
    assert summary["cd_pairing_mismatches"] == 0
    for m in ("single_agent", "multi_agent", "multi_agent_verifier"):
        assert summary["modes"][m]["primary_micro_acc"] == 1.0
        assert summary["modes"][m]["efficiency"]["cap_violations"] == 0


def test_cached_search_cancellation_and_deadline_isolation() -> None:
    """Caller 1 timing out or cancelling must NOT hang or poison concurrent Caller 2."""
    import asyncio
    import time
    from multihop_rag.pipeline import LRUToolCache, _cached_search

    class SlowFakeStore:
        build_id = "b1"

        def search_chunks(self, query, top_k, filters, use_rerank):  # type: ignore[no-untyped-def]
            time.sleep(0.25)
            return ["ok_hit"]

    async def _run() -> list[str]:
        cache = LRUToolCache()
        s = SlowFakeStore()
        t1 = asyncio.create_task(_cached_search(s, cache, "q", 4, None, timeout=0.05))  # type: ignore[arg-type]
        await asyncio.sleep(0.01)
        t2 = asyncio.create_task(_cached_search(s, cache, "q", 4, None, timeout=2.0))  # type: ignore[arg-type]
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        res2, from_cache2 = await t2
        assert from_cache2 is True
        await cache.drain()
        return res2  # type: ignore[return-value]

    assert asyncio.run(_run()) == ["ok_hit"]


def test_eval_drift_and_kb_corruption_fail_closed(tmp_path: Path) -> None:
    """Verify fail-closed detection for split drift, C/D payload tampering, corrupted Window offset, and atomic KB rebuild."""
    from multihop_eval.metrics import score_run
    from multihop_eval.runs import _manifest_fingerprint
    from multihop_rag.contracts import Window
    from multihop_rag.pipeline import _verify_quote_in_visible_windows

    corpus = [
        {
            "title": "Doc",
            "author": "A",
            "source": "News",
            "published_at": "2023-10-01",
            "category": "tech",
            "url": "https://example.com/d",
            "body": "Hello world. Repeat me. Repeat me.",
        }
    ]
    raw_path = tmp_path / "corpus.json"
    raw_path.write_text(json.dumps(corpus), encoding="utf-8")
    cfg = AppConfig(project_root=tmp_path)
    cfg.paths.raw_corpus = str(raw_path)
    store = LocalHybridStore(cfg, load_models=False)
    stats1 = store.build_from_corpus(encode_dense=False)

    # 1. Corrupted Window offset must fail quote verification
    bad_win = Window(window_id="doc_0000_c000", chunk_id="doc_0000_c000", doc_id="doc_0000", start=5, end=17, text="Hello world.", title="Doc", source="News", published_at="2023-10-01")
    assert store.verify_quote_in_window(bad_win, "Hello world.") is None

    # 2. Intra-window duplicate quote must be rejected as ambiguous even in cross-window repair
    body = store.get_article_body("doc_0000")
    assert body is not None
    w_full = Window(window_id="doc_0000_c000", chunk_id="doc_0000_c000", doc_id="doc_0000", start=0, end=len(body), text=body, title="Doc", source="News", published_at="2023-10-01")
    win_dup, _, _, _, diag_dup = _verify_quote_in_visible_windows("wrong_id", "Repeat me.", {"doc_0000_c000": w_full}, store)
    assert win_dup is None and diag_dup["reason"] == "ambiguous_window_repair"

    # 3. Interrupted KB build must preserve existing working KB
    bad_corpus = tmp_path / "bad.json"
    bad_corpus.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        store.build_from_corpus(corpus_path=bad_corpus, encode_dense=False)
    assert store.build_id == stats1.build_id
    assert store.get_article_body("doc_0000") == body

    # 4. Split drift & C/D payload tampering must be caught by score_run
    q_item = {"qid": "q1", "question_type": "null_query", "query": "Unknown?", "answer": "Insufficient information.", "evidence_list": []}
    splits_dir = cfg.resolve_path(cfg.paths.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    split_file = splits_dir / "s.jsonl"
    split_file.write_text(json.dumps(q_item) + "\n", encoding="utf-8")
    run_dir = cfg.resolve_path(cfg.paths.runs_dir) / "drift_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    fp = _manifest_fingerprint(cfg, "s", [q_item], store.build_id)
    (run_dir / "manifest.json").write_text(json.dumps({"run_id": "drift_run", "target_qids": ["q1"], **fp}), encoding="utf-8")

    base_row = {"qid": "q1", "trace_id": "t1", "result": {"status": "abstained", "answer": "Insufficient information.", "claims": []}, "usage": {"logical_calls": 1, "raw_attempts": 1}, "budget": {"searches_used": 1}, "evidence": [], "plan": None, "draft": None, "wall_time_ms": 100.0}
    (run_dir / "single_agent.jsonl").write_text(json.dumps({**base_row, "mode": "single_agent"}) + "\n", encoding="utf-8")
    (run_dir / "multi_agent.jsonl").write_text(json.dumps({**base_row, "mode": "multi_agent", "trace_id": "c1", "upstream_sha256": "fake_same"}) + "\n", encoding="utf-8")
    # Tamper D draft payload while keeping matching upstream_sha256
    (run_dir / "multi_agent_verifier.jsonl").write_text(
        json.dumps({**base_row, "mode": "multi_agent_verifier", "parent_c_trace_id": "c1", "upstream_sha256": "fake_same", "draft": {"status": "no_candidate", "missing_need_ids": ["N1"]}}) + "\n",
        encoding="utf-8",
    )
    store.close()

    # Fail closed by default when C->D payload is tampered
    with pytest.raises(RuntimeError, match="pairing integrity failure"):
        score_run(cfg, "drift_run")
    res_tamper = score_run(cfg, "drift_run", allow_partial=True)
    assert res_tamper["cd_pairing_mismatches"] == 1

    # Mutating gold label under same qid should trigger split content mismatch
    q_mut = {**q_item, "answer": "Changed!"}
    split_file.write_text(json.dumps(q_mut) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Split content mismatch"):
        score_run(cfg, "drift_run")


def test_verifier_enforcement_table_and_shadow_rescue(tmp_path: Path) -> None:
    """Verify deterministic Verifier enforcement rules (keep / abstain / replace / shadow rescue)."""
    corpus = [
        {
            "title": "Sale Report",
            "author": "A",
            "source": "Mashable",
            "published_at": "2023-11-25",
            "category": "tech",
            "url": "https://example.com/sale",
            "body": "The Echelon Connect Sport is on sale for over $400 off during Black Friday.",
        },
        {
            "title": "Companion Report",
            "author": "B",
            "source": "TechCrunch",
            "published_at": "2023-11-26",
            "category": "tech",
            "url": "https://example.com/comp",
            "body": "The Verge also covered Peloton pricing changes in November.",
        },
    ]
    raw_path = tmp_path / "corpus.json"
    raw_path.write_text(json.dumps(corpus), encoding="utf-8")
    cfg = AppConfig(project_root=tmp_path)
    cfg.paths.raw_corpus = str(raw_path)
    store = LocalHybridStore(cfg, load_models=False)
    store.build_from_corpus(encode_dense=False)
    body0 = store.get_article_body("doc_0000")
    body1 = store.get_article_body("doc_0001")
    assert body0 is not None and body1 is not None

    needs = [
        Need(id="N1", requirement="Check Echelon discount", fallback_query="Echelon discount"),
        Need(id="N2", requirement="Check second article", fallback_query="Peloton pricing"),
    ]
    w0 = Window(window_id="doc_0000_c000", chunk_id="doc_0000_c000", doc_id="doc_0000", start=0, end=len(body0), text=body0, title="Sale Report", source="Mashable", published_at="2023-11-25")
    w1 = Window(window_id="doc_0001_c000", chunk_id="doc_0001_c000", doc_id="doc_0001", start=0, end=len(body1), text=body1, title="Companion Report", source="TechCrunch", published_at="2023-11-26")
    ev = [
        Evidence(e_id="E1", doc_id="doc_0000", start=0, end=len(body0), quote=body0, title="Sale Report", source="Mashable", published_at="2023-11-25", need_ids=["N1"]),
        Evidence(e_id="E2", doc_id="doc_0001", start=0, end=len(body1), quote=body1, title="Companion Report", source="TechCrunch", published_at="2023-11-26", need_ids=["N2"]),
    ]
    vis_wins = {w0.window_id: w0, w1.window_id: w1}
    draft_yes = DraftCandidate(
        status="candidate",
        value=Candidate(answer="Yes", claims=[Claim(text="Discount is under $400.", e_ids=["E1"]), Claim(text="Covered.", e_ids=["E2"])]),
    )

    # 1. Valid draft + keep keeps draft and logs conflicting refuted audit
    v_keep = VerifierOut(
        premises=[
            PremiseAudit(need_id="N1", status="refuted", refs=[EvidenceRef(e_id="E1")]),
            PremiseAudit(need_id="N2", status="supported", refs=[EvidenceRef(e_id="E2")]),
        ],
        verdict="keep",
        defect=DefectSpec(defect_type="none"),
    )
    res_k, ev_k, prom_k, dec_k, notes_k, _ = evaluate_verifier(
        v_keep, needs, draft_yes, ev, {"E1", "E2"}, vis_wins, 16, True, store
    )
    assert res_k.status == "answered" and res_k.answer == "Yes" and dec_k == "keep_draft"
    assert any("inconsistent_keep_with_refuted_audit" in n for n in notes_k) and prom_k == []

    # 2. Valid draft + unbacked abstain falls back to keep_draft
    v_vague_abs = VerifierOut(
        premises=[
            PremiseAudit(need_id="N1", status="supported", refs=[EvidenceRef(e_id="E1")]),
            PremiseAudit(need_id="N2", status="unresolved", refs=[]),
        ],
        verdict="abstain",
        defect=DefectSpec(defect_type="missing_required_premise", target_need_id="N2", refs=[]),
    )
    res_va, _, _, dec_va, _, _ = evaluate_verifier(
        v_vague_abs, needs, draft_yes, ev, {"E1", "E2"}, vis_wins, 16, True, store
    )
    assert res_va.status == "answered" and dec_va == "keep_draft_abstain_rejected"

    # 3. Valid draft + concrete replace promotes inline quote into E3 and updates answer
    v_rep = VerifierOut(
        premises=[
            PremiseAudit(need_id="N1", status="refuted", refs=[EvidenceRef(window_id="doc_0000_c000", quote="over $400 off")]),
            PremiseAudit(need_id="N2", status="supported", refs=[EvidenceRef(e_id="E2")]),
        ],
        verdict="replace",
        defect=DefectSpec(
            defect_type="wrong_polarity_or_direction",
            target_need_id="N1",
            target_claim_no=1,
            explanation="Article states over $400 off, not less than $400 off.",
            refs=[EvidenceRef(window_id="doc_0000_c000", quote="over $400 off")],
        ),
        alternative=VerifierAlternative(
            answer="No",
            claims=[WriterClaim(text="The discount is over $400 off.", refs=[EvidenceRef(window_id="doc_0000_c000", quote="over $400 off")])],
        ),
    )
    res_r, ev_r, prom_r, dec_r, _, _ = evaluate_verifier(
        v_rep, needs, draft_yes, ev, {"E1", "E2"}, vis_wins, 16, True, store
    )
    assert res_r.status == "answered" and res_r.answer == "No" and dec_r == "replaced_with_alternative"
    assert prom_r == ["E3"] and len(ev_r) == 3

    # 4. Invalid replace rolls back temp evidence and falls back to valid draft
    v_rep_bad = v_rep.model_copy(
        update={
            "alternative": VerifierAlternative(
                answer="No",
                claims=[WriterClaim(text="Bad.", refs=[EvidenceRef(window_id="doc_0000_c000", quote="nonexistent text")])],
            )
        }
    )
    res_rb, ev_rb, prom_rb, dec_rb, _, _ = evaluate_verifier(
        v_rep_bad, needs, draft_yes, ev, {"E1", "E2"}, vis_wins, 16, True, store
    )
    assert res_rb.status == "answered" and res_rb.answer == "Yes" and dec_rb == "keep_draft_replace_rejected"
    assert prom_rb == [] and len(ev_rb) == 2

    # 5. no_candidate + wrongful_abstention stays abstained and logs valid shadow rescue
    v_shadow = VerifierOut(
        premises=[
            PremiseAudit(need_id="N1", status="refuted", refs=[EvidenceRef(e_id="E1")]),
            PremiseAudit(need_id="N2", status="supported", refs=[EvidenceRef(e_id="E2")]),
        ],
        verdict="replace",
        defect=DefectSpec(defect_type="wrongful_abstention", target_need_id="N1", refs=[EvidenceRef(e_id="E1")]),
        alternative=VerifierAlternative(
            answer="No",
            claims=[WriterClaim(text="Refuted by over $400 off.", refs=[EvidenceRef(e_id="E1")])],
        ),
    )
    res_sh, ev_sh, prom_sh, dec_sh, _, sh_evt = evaluate_verifier(
        v_shadow, needs, DraftNoCandidate(status="no_candidate", missing_need_ids=["N1"]), ev, {"E1", "E2"}, vis_wins, 16, True, store
    )
    assert res_sh.status == "abstained" and dec_sh == "kept_abstention" and prom_sh == [] and len(ev_sh) == 2
    assert sh_evt is not None and sh_evt["valid"] is True and sh_evt["proposed_answer"] == "No"
    store.close()


def test_context_fill_drop_first_and_promoted_pairing_integrity(tmp_path: Path) -> None:
    """Locks Step C2 context-window drop-first under tight token cap + Group D promoted evidence pairing audit."""
    from multihop_eval.metrics import score_run
    from multihop_eval.runs import _manifest_fingerprint

    body0 = "Alpha parent anchor text. " + ("fillerword " * 120)
    body1 = "Beta unquoted retrieved context passage. " + ("moretext " * 120)
    corpus = [
        {"title": "Doc0", "author": "A", "source": "News", "published_at": "2023-10-01", "category": "tech", "url": "https://example.com/0", "body": body0},
        {"title": "Doc1", "author": "B", "source": "News", "published_at": "2023-10-02", "category": "tech", "url": "https://example.com/1", "body": body1},
    ]
    raw_path = tmp_path / "corpus.json"
    raw_path.write_text(json.dumps(corpus), encoding="utf-8")
    cfg = AppConfig(project_root=tmp_path)
    cfg.paths.raw_corpus = str(raw_path)
    store = LocalHybridStore(cfg, load_models=False)
    store.build_from_corpus(encode_dense=False)

    plan = Plan(
        needs=[Need(id="N1", requirement="Find Alpha fact", fallback_query="Alpha")],
        first=[PlannedSearch(need_ids=["N1"], query="Alpha")],
    )
    w0 = Window(window_id="doc_0000_c000", chunk_id="doc_0000_c000", doc_id="doc_0000", start=0, end=len(body0), text=body0, title="Doc0", source="News", published_at="2023-10-01")
    w1 = Window(window_id="doc_0001_c000", chunk_id="doc_0001_c000", doc_id="doc_0001", start=0, end=len(body1), text=body1, title="Doc1", source="News", published_at="2023-10-02")
    q0 = "Alpha parent anchor text."
    ev = [Evidence(e_id="E1", doc_id="doc_0000", start=0, end=len(q0), quote=q0, title="Doc0", source="News", published_at="2023-10-01", need_ids=["N1"])]

    # Generous token cap -> packs parent + Step C2 context fill
    vis_ev, _, payloads, _, meta = _pack_visible_context(
        plan, ev, {"N1": [w0, w1]}, [w0, w1], {("doc_0000", 0, len(body0)): 0.9, ("doc_0001", 0, len(body1)): 0.7}, store, max_windows=6, max_tokens=2400
    )
    assert len(vis_ev) == 1 and meta["parent_window_count"] == 1 and meta["context_window_count"] == 1
    assert [p["role"] for p in payloads] == ["parent", "context"]

    # Tight token cap drops priority=3 context window first while preserving parent anchor
    vis_ev_t, packed_t, payloads_t, omitted_t, meta_t = _pack_visible_context(
        plan, ev, {"N1": [w0, w1]}, [w0, w1], {("doc_0000", 0, len(body0)): 0.9, ("doc_0001", 0, len(body1)): 0.7}, store, max_windows=6, max_tokens=200
    )
    assert len(vis_ev_t) == 1 and not omitted_t and meta_t["rendered_context_tokens"] <= 200
    assert any(p["role"] == "parent" for p in payloads_t)
    for w in packed_t:
        assert store.get_article_body(w.doc_id)[w.start : w.end] == w.text

    # Promoted evidence on replaced_with_alternative passes pairing check; tampering fails closed
    q_item = {"qid": "q_p1", "question_type": "comparison_query", "query": "Test?", "answer": "No", "evidence_list": [{"url": "https://example.com/0", "fact": q0}]}
    splits_dir = cfg.resolve_path(cfg.paths.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    (splits_dir / "sp.jsonl").write_text(json.dumps(q_item) + "\n", encoding="utf-8")
    run_dir = cfg.resolve_path(cfg.paths.runs_dir) / "prom_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    fp = _manifest_fingerprint(cfg, "sp", [q_item], store.build_id)
    (run_dir / "manifest.json").write_text(json.dumps({"run_id": "prom_run", "target_qids": ["q_p1"], **fp}), encoding="utf-8")

    cand_yes = Candidate(answer="Yes", claims=[Claim(text="c", e_ids=["E1"])])
    cand_no = Candidate(answer="No", claims=[Claim(text="c", e_ids=["E2"])])
    draft_c = DraftCandidate(status="candidate", value=cand_yes)
    up_sha = compute_upstream_sha256(plan, ev, draft_c)
    ev2 = Evidence(e_id="E2", doc_id="doc_0001", start=0, end=40, quote=body1[:40], title="Doc1", source="News", published_at="2023-10-02", need_ids=["verifier_alt"])

    b_row = {"qid": "q_p1", "mode": "single_agent", "trace_id": "b1", "result": Answered(answer="No", claims=[Claim(text="c", e_ids=["E1"])]).model_dump(), "usage": {"logical_calls": 2, "raw_attempts": 2}, "budget": {"searches_used": 1, "llm_calls_used": 2}, "evidence": [ev[0].model_dump()], "wall_time_ms": 100.0}
    c_row = {"qid": "q_p1", "mode": "multi_agent", "trace_id": "c1", "result": Answered(answer="Yes", claims=cand_yes.claims).model_dump(), "usage": {"logical_calls": 3, "raw_attempts": 3}, "budget": {"searches_used": 1, "llm_calls_used": 3}, "plan": plan.model_dump(), "evidence": [ev[0].model_dump()], "draft": draft_c.model_dump(), "upstream_sha256": up_sha, "wall_time_ms": 100.0}
    d_row = {**c_row, "mode": "multi_agent_verifier", "trace_id": "d1", "parent_c_trace_id": "c1", "result": Answered(answer="No", claims=cand_no.claims).model_dump(), "evidence": [ev[0].model_dump(), ev2.model_dump()], "verifier_promoted_eids": ["E2"], "verifier_decision": "replaced_with_alternative"}

    (run_dir / "single_agent.jsonl").write_text(json.dumps(b_row) + "\n", encoding="utf-8")
    (run_dir / "multi_agent.jsonl").write_text(json.dumps(c_row) + "\n", encoding="utf-8")
    (run_dir / "multi_agent_verifier.jsonl").write_text(json.dumps(d_row) + "\n", encoding="utf-8")
    store.close()

    summary = score_run(cfg, "prom_run")
    assert summary["cd_pairing_mismatches"] == 0
    assert summary["verifier_net_gain"]["transitions"]["wrong_to_right"] == 1

    # Tampering with verifier_decision while keeping verifier_promoted_eids should fail closed
    d_bad = {**d_row, "verifier_decision": "keep_draft"}
    (run_dir / "multi_agent_verifier.jsonl").write_text(json.dumps(d_bad) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="pairing integrity failure"):
        score_run(cfg, "prom_run")
