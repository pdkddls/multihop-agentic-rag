from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_corpus: str = "data/raw/corpus.json"
    raw_qa: str = "data/raw/MultiHopRAG.json"
    kb_dir: str = "data/kb"
    kb_sqlite: str = "data/kb/kb.sqlite"
    kb_manifest: str = "data/kb/kb_manifest.json"
    embeddings_npy: str = "data/kb/embeddings.npy"
    chunk_ids_json: str = "data/kb/chunk_ids.json"
    splits_dir: str = "data/splits"
    runs_dir: str = "runs"
    reports_dir: str = "reports"


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = "deepseek-flash"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    timeout_seconds: float = Field(default=45.0, gt=0.0)
    max_concurrency: int = Field(default=4, ge=1, le=32)
    max_retries: int = Field(default=2, ge=0, le=5)
    disable_thinking: bool = True


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_target_words: int = Field(default=180, ge=30, le=1000)
    chunk_overlap_words: int = Field(default=30, ge=0, le=500)
    chunk_max_chars: int = Field(default=1600, ge=200, le=10000)
    bm25_weights: list[float] = Field(default_factory=lambda: [2.0, 0.5, 1.0])
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    bge_query_instruction: str = "Represent this sentence for searching relevant passages: "
    bm25_candidates: int = Field(default=40, ge=5, le=200)
    dense_candidates: int = Field(default=40, ge=5, le=200)
    rrf_k: int = Field(default=60, ge=1, le=500)
    rerank_candidates: int = Field(default=24, ge=4, le=100)
    max_chunks_per_doc_in_topk: int = Field(default=2, ge=1, le=12)
    device: str = "auto"
    batch_size: int = Field(default=64, ge=1, le=512)

    @model_validator(mode="after")
    def _validate_retrieval(self) -> "RetrievalConfig":
        if len(self.bm25_weights) != 3 or any(w < 0 for w in self.bm25_weights):
            raise ValueError("bm25_weights must be 3 non-negative floats [title, source, body]")
        if self.chunk_overlap_words >= self.chunk_target_words:
            raise ValueError("chunk_overlap_words must be strictly less than chunk_target_words")
        return self


class BudgetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_searches: int = Field(default=4, ge=1, le=10)
    max_chunks: int = Field(default=16, ge=1, le=60)
    max_window_reads: int = Field(default=1, ge=0, le=5)
    max_evidence: int = Field(default=16, ge=1, le=30)
    max_llm_calls: int = Field(default=7, ge=4, le=20)
    max_wall_time_seconds: float = Field(default=90.0, gt=5.0)
    per_search_k_cap: int = Field(default=4, ge=1, le=12)
    first_round_per_worker_k: int = Field(default=4, ge=1, le=12)
    followup_k: int = Field(default=4, ge=1, le=12)
    single_agent_default_k: int = Field(default=4, ge=1, le=12)
    max_visible_windows: int = Field(default=6, ge=1, le=12)
    max_evidence_context_tokens: int = Field(default=2400, ge=400, le=8000)


class VerifierConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allow_alternative: bool = True


class EvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    sample_dev_per_type: int = Field(default=15, ge=1)
    sample_diag_per_type: int = Field(default=30, ge=1)
    sample_test_per_type: int = Field(default=50, ge=1)
    bootstrap_samples: int = Field(default=2000, ge=100)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paths: PathsConfig = Field(default_factory=PathsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    project_root: Path = Field(default_factory=lambda: Path.cwd())

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.project_root / p)

    @property
    def api_key(self) -> str:
        key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY is missing in environment or .env")
        return key

    @property
    def base_url(self) -> str:
        return os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()


def load_config(config_path: str | Path | None = None, project_root: str | Path | None = None) -> AppConfig:
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[2]
    load_dotenv(root / ".env", override=False)
    if config_path is not None:
        cfg_file = Path(config_path)
        if not cfg_file.exists():
            raise FileNotFoundError(f"Explicit config file not found: {cfg_file}")
    else:
        cfg_file = root / "config" / "default.yaml"
    data: dict = {}
    if cfg_file.exists():
        with open(cfg_file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    data["project_root"] = root
    return AppConfig.model_validate(data)
