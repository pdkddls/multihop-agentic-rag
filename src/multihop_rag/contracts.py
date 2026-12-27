from __future__ import annotations

import datetime
import re
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ABSTAIN_ANSWER = "Insufficient information."
LAX_CFG = ConfigDict(extra="forbid")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PLACEHOLDER_RE = re.compile(r"\{([^}]+)\}")


def _parse_iso_date(val: str, field_name: str) -> datetime.date:
    if not _DATE_RE.match(val):
        raise ValueError(f"{field_name} must be YYYY-MM-DD, got {val!r}")
    try:
        return datetime.date.fromisoformat(val)
    except ValueError as e:
        raise ValueError(f"{field_name} is not a valid calendar date: {val!r}") from e


# Retrieval / store contracts


class SearchFilters(BaseModel):
    model_config = LAX_CFG

    source_ids: list[str] = Field(default_factory=list, max_length=4)
    published_from: str | None = Field(default=None)
    published_to: str | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_dates(self) -> "SearchFilters":
        d_from = _parse_iso_date(self.published_from, "published_from") if self.published_from else None
        d_to = _parse_iso_date(self.published_to, "published_to") if self.published_to else None
        if d_from and d_to and d_from >= d_to:
            raise ValueError("published_from must be strictly earlier than published_to")
        return self


class Window(BaseModel):
    model_config = LAX_CFG

    window_id: str = Field(min_length=1)
    chunk_id: str = Field(default="")
    doc_id: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=1)
    text: str = Field(min_length=1)
    title: str
    source: str
    published_at: str
    url: str = ""
    is_expanded: bool = False

    @model_validator(mode="after")
    def _check_span(self) -> "Window":
        if self.end <= self.start:
            raise ValueError("window end must be greater than start")
        if not self.chunk_id:
            self.chunk_id = self.window_id
        return self


class SearchHit(BaseModel):
    model_config = LAX_CFG

    chunk_id: str = Field(min_length=1)
    rank: int = Field(ge=1)
    bm25: float | None = None
    dense_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    window: Window


class Evidence(BaseModel):
    model_config = LAX_CFG

    e_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=2200)
    title: str
    source: str
    published_at: str
    url: str = ""
    need_ids: list[str] = Field(default_factory=list)


# Planner contracts


class Need(BaseModel):
    model_config = LAX_CFG

    id: str = Field(min_length=1, max_length=16)
    requirement: str = Field(min_length=1, max_length=256)
    fallback_query: str = Field(min_length=1, max_length=256)


class PlannedSearch(BaseModel):
    model_config = LAX_CFG

    need_ids: list[str] = Field(min_length=1, max_length=4)
    query: str = Field(min_length=1, max_length=256)
    filters: SearchFilters | None = None


class DeferredSearch(BaseModel):
    model_config = LAX_CFG

    target_need_ids: list[str] = Field(min_length=1, max_length=4)
    bind_from: str = Field(min_length=1, max_length=16)
    query_template: str = Field(min_length=1, max_length=256)
    filters: SearchFilters | None = None

    @model_validator(mode="after")
    def _validate_placeholder(self) -> "DeferredSearch":
        placeholders = _PLACEHOLDER_RE.findall(self.query_template)
        if not placeholders or any(p != "anchor" for p in placeholders):
            raise ValueError("query_template must contain only the {anchor} placeholder")
        if self.query_template.count("{") != self.query_template.count("}"):
            raise ValueError("unbalanced braces in query_template")
        return self


class Plan(BaseModel):
    model_config = LAX_CFG

    needs: list[Need] = Field(min_length=1, max_length=4)
    first: list[PlannedSearch] = Field(min_length=1, max_length=2)
    deferred: DeferredSearch | None = None

    @model_validator(mode="after")
    def _validate_cross_refs(self) -> "Plan":
        need_ids = [n.id for n in self.needs]
        if len(need_ids) != len(set(need_ids)):
            raise ValueError("duplicate need ids in plan")
        need_set = set(need_ids)

        covered: set[str] = set()
        for s in self.first:
            for nid in s.need_ids:
                if nid not in need_set:
                    raise ValueError(f"first search references unknown need_id {nid!r}")
                covered.add(nid)

        if self.deferred is not None:
            if self.deferred.bind_from not in need_set:
                raise ValueError(f"deferred.bind_from unknown need_id {self.deferred.bind_from!r}")
            if self.deferred.bind_from not in covered:
                raise ValueError("deferred.bind_from must be covered by first-round searches")
            for nid in self.deferred.target_need_ids:
                if nid not in need_set:
                    raise ValueError(f"deferred target references unknown need_id {nid!r}")
                covered.add(nid)

        missing = need_set - covered
        if missing:
            raise ValueError(f"plan needs not covered by any search: {sorted(missing)}")
        return self


# Worker contracts


class QuotePick(BaseModel):
    model_config = LAX_CFG

    window_id: str = Field(min_length=1)
    quote: str = Field(min_length=1, max_length=1600)


class AnchorBinding(BaseModel):
    model_config = LAX_CFG

    quote_index: int = Field(ge=0, le=2)
    text: str = Field(min_length=1, max_length=128)


class NeedReport(BaseModel):
    model_config = LAX_CFG

    need_id: str = Field(min_length=1, max_length=16)
    status: Literal["found", "missing", "ambiguous"]
    quotes: list[QuotePick] = Field(default_factory=list, max_length=3)
    binding: AnchorBinding | None = None
    refined_query: str | None = Field(default=None, max_length=256)

    @model_validator(mode="after")
    def _validate_binding(self) -> "NeedReport":
        if self.binding is not None:
            if self.binding.quote_index >= len(self.quotes):
                raise ValueError("binding.quote_index out of range for quotes")
        return self


class WorkerOut(BaseModel):
    model_config = LAX_CFG

    reports: list[NeedReport] = Field(min_length=1, max_length=4)


# Evidence references, Writer, and final result contracts


class EvidenceRef(BaseModel):
    model_config = LAX_CFG

    e_id: str | None = None
    window_id: str | None = None
    quote: str | None = Field(default=None, max_length=1600)

    @model_validator(mode="after")
    def _validate_ref(self) -> "EvidenceRef":
        has_eid = bool(self.e_id and self.e_id.strip())
        has_win = bool(self.window_id and self.window_id.strip())
        has_q = bool(self.quote and self.quote.strip())
        if has_eid:
            if has_win or has_q:
                raise ValueError("EvidenceRef with e_id must not also set window_id or quote")
            self.e_id = self.e_id.strip()
            self.window_id = None
            self.quote = None
            return self
        if has_win and has_q:
            self.e_id = None
            self.window_id = self.window_id.strip()
            return self
        raise ValueError("EvidenceRef must specify either e_id or both window_id and quote")


class Claim(BaseModel):
    model_config = LAX_CFG

    text: str = Field(min_length=1, max_length=400)
    e_ids: list[str] = Field(min_length=1, max_length=4)


class Candidate(BaseModel):
    model_config = LAX_CFG

    answer: str = Field(min_length=1, max_length=120)
    claims: list[Claim] = Field(min_length=1, max_length=8)

    @field_validator("answer")
    @classmethod
    def _non_blank_answer(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("answer must not be blank")
        return s


class WriterClaim(BaseModel):
    model_config = LAX_CFG

    text: str = Field(min_length=1, max_length=400)
    refs: list[EvidenceRef] = Field(min_length=1, max_length=4)


class WriterCandidate(BaseModel):
    model_config = LAX_CFG

    answer: str = Field(min_length=1, max_length=120)
    claims: list[WriterClaim] = Field(min_length=1, max_length=8)

    @field_validator("answer")
    @classmethod
    def _non_blank_writer_answer(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("answer must not be blank")
        return s


class DraftCandidate(BaseModel):
    model_config = LAX_CFG

    status: Literal["candidate"] = "candidate"
    value: Candidate


class WriterDraftCandidate(BaseModel):
    model_config = LAX_CFG

    status: Literal["candidate"] = "candidate"
    value: WriterCandidate


class DraftNoCandidate(BaseModel):
    model_config = LAX_CFG

    status: Literal["no_candidate"] = "no_candidate"
    missing_need_ids: list[str] = Field(default_factory=list, max_length=4)


Draft = Annotated[Union[DraftCandidate, DraftNoCandidate], Field(discriminator="status")]
WriterDraft = Annotated[Union[WriterDraftCandidate, DraftNoCandidate], Field(discriminator="status")]


class WriterDraftEnvelope(BaseModel):
    model_config = LAX_CFG

    draft: WriterDraft


class Answered(BaseModel):
    model_config = LAX_CFG

    status: Literal["answered"] = "answered"
    answer: str = Field(min_length=1, max_length=120)
    claims: list[Claim] = Field(min_length=1, max_length=8)


class Abstained(BaseModel):
    model_config = LAX_CFG

    status: Literal["abstained"] = "abstained"
    answer: Literal["Insufficient information."] = ABSTAIN_ANSWER
    claims: list[Claim] = Field(default_factory=list)


class RunError(BaseModel):
    model_config = LAX_CFG

    status: Literal["error"] = "error"
    code: Literal["timeout", "api_error", "invalid_output", "budget_exhausted"]
    detail: str = ""


FinalResult = Annotated[Union[Answered, Abstained, RunError], Field(discriminator="status")]


# Verifier contracts

PremiseStatus = Literal["supported", "refuted", "unresolved"]
VerifierVerdict = Literal["keep", "replace", "abstain"]
DefectType = Literal[
    "none",
    "contradicted_by_evidence",
    "wrong_polarity_or_direction",
    "wrong_date_or_temporal_order",
    "wrong_entity_or_causal_attribution",
    "same_doc_conflation",
    "missing_required_premise",
    "wrongful_abstention",
]


class PremiseAudit(BaseModel):
    model_config = LAX_CFG

    need_id: str = Field(min_length=1, max_length=16)
    status: PremiseStatus
    refs: list[EvidenceRef] = Field(default_factory=list, max_length=4)


class DefectSpec(BaseModel):
    model_config = LAX_CFG

    defect_type: DefectType = "none"
    target_need_id: str | None = None
    target_claim_no: int | None = Field(default=None, ge=1, le=8)
    explanation: str = Field(default="", max_length=400)
    refs: list[EvidenceRef] = Field(default_factory=list, max_length=4)


class VerifierAlternative(BaseModel):
    model_config = LAX_CFG

    answer: str = Field(min_length=1, max_length=120)
    claims: list[WriterClaim] = Field(min_length=1, max_length=8)

    @field_validator("answer")
    @classmethod
    def _non_blank_alt_answer(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("alternative answer must not be blank")
        return s


class VerifierOut(BaseModel):
    model_config = LAX_CFG

    premises: list[PremiseAudit] = Field(min_length=1, max_length=4)
    verdict: VerifierVerdict
    defect: DefectSpec = Field(default_factory=DefectSpec)
    alternative: VerifierAlternative | None = None


# Single-agent action contracts


class SingleSearchAction(BaseModel):
    model_config = LAX_CFG

    action: Literal["search"]
    query: str = Field(min_length=1, max_length=256)
    top_k: int = Field(default=4, ge=1, le=4)
    filters: SearchFilters | None = None


class SingleReadWindowAction(BaseModel):
    model_config = LAX_CFG

    action: Literal["read_window"]
    chunk_id: str = Field(min_length=1)
    before: int = Field(default=300, ge=0, le=300)
    after: int = Field(default=300, ge=0, le=300)


class SingleClaimDraft(BaseModel):
    model_config = LAX_CFG

    text: str = Field(min_length=1, max_length=400)
    quotes: list[QuotePick] = Field(min_length=1, max_length=4)


class SingleAnswerAction(BaseModel):
    model_config = LAX_CFG

    action: Literal["answer"]
    answer: str = Field(min_length=1, max_length=120)
    claims: list[SingleClaimDraft] = Field(min_length=1, max_length=8)

    @field_validator("answer")
    @classmethod
    def _non_blank_single_answer(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("answer must not be blank")
        return s


class SingleAbstainAction(BaseModel):
    model_config = LAX_CFG

    action: Literal["abstain"]
    reason: str = Field(default="", max_length=256)


SingleAgentStep = Annotated[
    Union[SingleSearchAction, SingleReadWindowAction, SingleAnswerAction, SingleAbstainAction],
    Field(discriminator="action"),
]


class SingleAgentEnvelope(BaseModel):
    model_config = LAX_CFG

    step: SingleAgentStep
