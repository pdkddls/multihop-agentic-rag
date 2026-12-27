from __future__ import annotations

import argparse
import asyncio
import json

from .config import load_config
from .llm import DeepSeekJSONClient
from .pipeline import run_multi_agent, run_single_agent, run_verifier_on_multi_agent
from .store import LocalHybridStore


def cmd_build_kb(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    store = LocalHybridStore(cfg, load_models=False, load_existing=False)
    stats = store.build_from_corpus(encode_dense=not args.no_dense)
    print(json.dumps(stats.__dict__, indent=2, ensure_ascii=False))
    store.close()


async def _ask_async(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.model:
        cfg.llm.model = args.model
    store = LocalHybridStore(cfg, load_models=True)
    llm = DeepSeekJSONClient(cfg)
    try:
        if args.mode == "single_agent":
            rec = await run_single_agent(args.question, store, llm, cfg)
        elif args.mode == "multi_agent":
            rec = await run_multi_agent(args.question, store, llm, cfg)
        else:
            ma_rec = await run_multi_agent(args.question, store, llm, cfg)
            rec = await run_verifier_on_multi_agent(ma_rec, store, llm, cfg)
        print(json.dumps(rec.to_dict(cfg.llm.model), indent=2, ensure_ascii=False))
    finally:
        await llm.close()
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="multihop_rag")
    parser.add_argument("--config", default=None, help="Path to YAML config")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-kb", help="Build local SQLite FTS5 + BGE dense index")
    p_build.add_argument("--no-dense", action="store_true", help="Skip dense embedding generation")
    p_build.set_defaults(func=cmd_build_kb)

    p_ask = sub.add_parser("ask", help="Answer a single question")
    p_ask.add_argument("question", help="User question text")
    p_ask.add_argument(
        "--mode",
        choices=["single_agent", "multi_agent", "multi_agent_verifier"],
        default="multi_agent_verifier",
    )
    p_ask.add_argument("--model", default=None, help="Override DeepSeek model name")
    p_ask.set_defaults(func=lambda a: asyncio.run(_ask_async(a)))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
