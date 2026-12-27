from __future__ import annotations

import argparse
import asyncio
import json

from multihop_rag.config import load_config

from .metrics import score_run
from .runs import run_ablation
from .split import build_splits


def main() -> None:
    parser = argparse.ArgumentParser(prog="multihop_eval")
    parser.add_argument("--config", default=None, help="Path to YAML config")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_split = sub.add_parser("split", help="Build leak-free dev (60q) and held-out test (200q) splits")
    p_split.set_defaults(
        func=lambda a: print(json.dumps(build_splits(load_config(a.config)), indent=2, ensure_ascii=False))
    )

    p_run = sub.add_parser("run", help="Run 3-way ablation: Single Agent vs Multi-Agent vs Multi-Agent+Verifier")
    p_run.add_argument("--split", default="dev", help="Split name without .jsonl (e.g. dev, test)")
    p_run.add_argument("--run-id", required=True, help="Unique experiment run ID")
    p_run.add_argument("--limit", type=int, default=None, help="Optional cap on number of questions")
    p_run.add_argument("--concurrency", type=int, default=2, help="Concurrent questions")
    p_run.add_argument("--model", default=None, help="Override DeepSeek model")

    def _run(a: argparse.Namespace) -> None:
        cfg = load_config(a.config)
        if a.model:
            cfg.llm.model = a.model
        out_dir = asyncio.run(run_ablation(cfg, a.split, a.run_id, limit=a.limit, question_concurrency=a.concurrency))
        print(f"Run completed -> {out_dir}")

    p_run.set_defaults(func=_run)

    p_score = sub.add_parser("score", help="Score a completed run and compute paired bootstrap CI")
    p_score.add_argument("--run-id", required=True, help="Experiment run ID")
    p_score.set_defaults(
        func=lambda a: print(json.dumps(score_run(load_config(a.config), a.run_id), indent=2, ensure_ascii=False))
    )

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
