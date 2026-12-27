from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from multihop_rag.config import AppConfig

QUESTION_TYPES = ("inference_query", "comparison_query", "temporal_query", "null_query")
_WS_RE = re.compile(r"\s+")


def _norm_url(url: str) -> str:
    return (url or "").strip().rstrip("/").lower()


def _canonical_url(url: str) -> str:
    u = (url or "").strip()
    if not u:
        return ""
    p = urlsplit(u)
    host = p.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = p.path.rstrip("/").lower()
    return f"{host}{path}"


def _canonical_title(title: str) -> str:
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9\s]", "", (title or "").lower())).strip()


def _norm_query(q: str) -> str:
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9\s]", "", (q or "").lower())).strip()


def _question_group_key(q: str) -> str:
    """Group exact duplicates and inverse-pair phrasings (before/after, consistent/changed, negation)."""
    s = re.sub(r"[^a-z0-9\s]", " ", (q or "").lower())
    s = re.sub(r"\b(before|after)\b", "<ORD>", s)
    s = re.sub(r"\b(consistent|changed|change|remained)\b", "<CHG>", s)
    s = re.sub(r"\b(does not|did not|fails to|fail to|not)\b", "<NEG>", s)
    return _WS_RE.sub(" ", s).strip()


def _build_dev_and_exclusion_sets(
    raw_items: list[dict[str, Any]], cfg: AppConfig
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build hop-balanced dev split (60q) and internal exclusion pool (120q) with zero shared gold URLs."""
    seen_q_norms: set[str] = set()
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        qn = _norm_query(item["query"])
        if qn in seen_q_norms:
            continue
        seen_q_norms.add(qn)
        urls = list(dict.fromkeys(_norm_url(ev.get("url", "")) for ev in item.get("evidence_list", []) if ev.get("url")))
        records.append(
            {
                "qid": f"q_{idx:04d}",
                "query": item["query"],
                "answer": item["answer"],
                "question_type": item["question_type"],
                "evidence_list": item.get("evidence_list", []),
                "_norm_urls": urls,
            }
        )

    url_neighbors: dict[str, Counter[str]] = defaultdict(Counter)
    url_q_count: Counter[str] = Counter()
    all_urls_set: set[str] = set()
    for r in records:
        urls = r["_norm_urls"]
        for u in urls:
            all_urls_set.add(u)
            url_q_count[u] += 1
        for i in range(len(urls)):
            for j in range(i + 1, len(urls)):
                url_neighbors[urls[i]][urls[j]] += 1
                url_neighbors[urls[j]][urls[i]] += 1

    all_urls = sorted(all_urls_set)
    ranked_hubs = sorted(all_urls, key=lambda u: (-url_q_count[u], u))
    url_4hop_count: Counter[str] = Counter(
        u for r in records if len(r["_norm_urls"]) == 4 for u in r["_norm_urls"]
    )
    top_hub = ranked_hubs[0]
    forbidden_top = {top_hub} | {nb for nb, cnt in url_neighbors[top_hub].items() if cnt >= 20}
    cand_4hop = [u for u, _ in url_4hop_count.most_common() if u not in forbidden_top]
    seed_url = cand_4hop[0] if cand_4hop else ranked_hubs[-1]

    target_dev_urls = int(round(len(all_urls) * 0.42))
    dev_urls: set[str] = {seed_url}
    for r in records:
        if len(r["_norm_urls"]) == 4 and seed_url in r["_norm_urls"] and not (set(r["_norm_urls"]) & forbidden_top):
            dev_urls.update(r["_norm_urls"])

    while len(dev_urls) < target_dev_urls:
        best_u = None
        best_score = (-10**9, -1)
        for u in all_urls:
            if u in dev_urls or u in forbidden_top:
                continue
            in_links = sum(cnt for nb, cnt in url_neighbors[u].items() if nb in dev_urls)
            out_links = sum(cnt for nb, cnt in url_neighbors[u].items() if nb not in dev_urls)
            score = (in_links - out_links, in_links)
            if best_u is None or score > best_score:
                best_score = score
                best_u = u
        if best_u is None:
            break
        dev_urls.add(best_u)

    diag_urls = set(all_urls) - dev_urls
    assert len(dev_urls & diag_urls) == 0

    dev_pool: list[dict[str, Any]] = []
    diag_pool: list[dict[str, Any]] = []
    null_records: list[dict[str, Any]] = []

    for r in records:
        clean_r = {k: v for k, v in r.items() if not k.startswith("_")}
        if r["question_type"] == "null_query":
            null_records.append(clean_r)
            continue
        urls = set(r["_norm_urls"])
        if urls and urls.issubset(dev_urls):
            dev_pool.append(clean_r)
        elif urls and urls.issubset(diag_urls):
            diag_pool.append(clean_r)

    rng = random.Random(cfg.eval.seed + 2026)
    rng.shuffle(null_records)
    n_dev_null = int(round(len(null_records) * 0.35))
    dev_pool.extend(null_records[:n_dev_null])
    diag_pool.extend(null_records[n_dev_null:])

    dev_per = cfg.eval.sample_dev_per_type
    diag_per = cfg.eval.sample_diag_per_type
    dev_sample: list[dict[str, Any]] = []
    diag_sample: list[dict[str, Any]] = []

    for qt in QUESTION_TYPES:
        d_by_hop: dict[int, list[dict[str, Any]]] = defaultdict(list)
        t_by_hop: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in dev_pool:
            if r["question_type"] == qt:
                d_by_hop[len(r["evidence_list"])].append(r)
        for r in diag_pool:
            if r["question_type"] == qt:
                t_by_hop[len(r["evidence_list"])].append(r)
        for h in d_by_hop:
            rng.shuffle(d_by_hop[h])
        for h in t_by_hop:
            rng.shuffle(t_by_hop[h])

        hops = sorted(set(d_by_hop.keys()) | set(t_by_hop.keys()))
        if qt == "null_query":
            dev_sample.extend(d_by_hop[0][:dev_per])
            diag_sample.extend(t_by_hop[0][:diag_per])
            continue

        d_chosen: list[dict[str, Any]] = []
        t_chosen: list[dict[str, Any]] = []
        shared_hops = [h for h in hops if d_by_hop[h] and t_by_hop[h]]
        total_shared_cap = sum(min(len(d_by_hop[h]), len(t_by_hop[h]) // 2) for h in shared_hops)
        d_quotas: dict[int, int] = {h: 0 for h in hops}
        if shared_hops and total_shared_cap > 0:
            for h in shared_hops:
                cap_h = min(len(d_by_hop[h]), len(t_by_hop[h]) // 2)
                d_quotas[h] = max(1, min(cap_h, int(round(dev_per * (cap_h / total_shared_cap)))))
            while sum(d_quotas.values()) > dev_per:
                h_max = max(shared_hops, key=lambda h: d_quotas[h])
                d_quotas[h_max] -= 1
            while sum(d_quotas.values()) < dev_per:
                candidates = [h for h in shared_hops if d_quotas[h] < min(len(d_by_hop[h]), len(t_by_hop[h]) // 2)]
                if not candidates:
                    break
                h_pick = max(candidates, key=lambda h: len(d_by_hop[h]) - d_quotas[h])
                d_quotas[h_pick] += 1

        for h in hops:
            dq = d_quotas[h]
            tq = min(len(t_by_hop[h]), dq * 2)
            d_chosen.extend(d_by_hop[h][:dq])
            t_chosen.extend(t_by_hop[h][:tq])

        d_ids = {r["qid"] for r in d_chosen}
        t_ids = {r["qid"] for r in t_chosen}
        if len(d_chosen) < dev_per:
            left = [r for h in hops for r in d_by_hop[h] if r["qid"] not in d_ids]
            d_chosen.extend(left[: dev_per - len(d_chosen)])
        if len(t_chosen) < diag_per:
            left = [r for h in hops for r in t_by_hop[h] if r["qid"] not in t_ids]
            t_chosen.extend(left[: diag_per - len(t_chosen)])

        dev_sample.extend(d_chosen[:dev_per])
        diag_sample.extend(t_chosen[:diag_per])

    dev_sample.sort(key=lambda x: x["qid"])
    diag_sample.sort(key=lambda x: x["qid"])
    return dev_sample, diag_sample


def build_splits(cfg: AppConfig, fallback_per_type: int = 40) -> dict[str, Any]:
    """Build deterministic, zero-leakage `dev.jsonl` (60q) and held-out `test.jsonl` (200q) splits.

    Guarantees ZERO overlap between development/diagnostic splits and held-out `test.jsonl` across:
      1. QID
      2. Question duplicate / inverse-pair group key
      3. Canonical gold article URL
      4. Canonical gold article title (>= 20 chars, excluding syndicated/near-duplicate articles)
    """
    qa_path = cfg.resolve_path(cfg.paths.raw_qa)
    splits_dir = cfg.resolve_path(cfg.paths.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    qa_bytes = qa_path.read_bytes()
    qa_sha = hashlib.sha256(qa_bytes).hexdigest()
    raw_items = json.loads(qa_bytes.decode("utf-8"))

    dev_rows, diag_rows = _build_dev_and_exclusion_sets(raw_items, cfg)
    disclosed_rows = dev_rows + diag_rows

    excl_qids = {r["qid"] for r in disclosed_rows}
    excl_groups = {_question_group_key(r["query"]) for r in disclosed_rows}
    excl_urls: set[str] = set()
    excl_titles: set[str] = set()
    for r in disclosed_rows:
        for ev in r.get("evidence_list", []):
            cu = _canonical_url(ev.get("url", ""))
            if cu:
                excl_urls.add(cu)
            ct = _canonical_title(ev.get("title", ""))
            if len(ct) >= 20:
                excl_titles.add(ct)

    seen_exact_q: set[str] = set()
    eligible_by_type_hop: dict[str, dict[int, list[dict[str, Any]]]] = {qt: defaultdict(list) for qt in QUESTION_TYPES}
    group_members: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for idx, item in enumerate(raw_items):
        qid = f"q_{idx:04d}"
        qtext = item["query"]
        qtype = item["question_type"]
        evs = item.get("evidence_list", [])
        gk = _question_group_key(qtext)
        nq = _norm_query(qtext)
        if qid in excl_qids or gk in excl_groups or nq in seen_exact_q:
            continue
        urls = {_canonical_url(ev.get("url", "")) for ev in evs if _canonical_url(ev.get("url", ""))}
        titles = {_canonical_title(ev.get("title", "")) for ev in evs if len(_canonical_title(ev.get("title", ""))) >= 20}
        if (urls & excl_urls) or (titles & excl_titles):
            continue
        seen_exact_q.add(nq)
        rec = {
            "qid": qid,
            "query": qtext,
            "answer": item["answer"],
            "question_type": qtype,
            "evidence_list": evs,
            "group_key": gk,
        }
        group_members[gk].append(rec)

    groups_by_type_hop: dict[str, dict[int, list[list[dict[str, Any]]]]] = {qt: defaultdict(list) for qt in QUESTION_TYPES}
    for gk, members in sorted(group_members.items()):
        qt = members[0]["question_type"]
        hop = len(members[0]["evidence_list"])
        if all(m["question_type"] == qt for m in members):
            groups_by_type_hop[qt][hop].append(members)
            for m in members:
                eligible_by_type_hop[qt][len(m["evidence_list"])].append(m)

    eligible_totals = {qt: sum(len(v) for v in eligible_by_type_hop[qt].values()) for qt in QUESTION_TYPES}
    target_per_type = cfg.eval.sample_test_per_type
    per_type = target_per_type if all(eligible_totals[qt] >= target_per_type for qt in QUESTION_TYPES) else fallback_per_type
    if any(eligible_totals[qt] < per_type for qt in QUESTION_TYPES):
        raise RuntimeError(f"Insufficient eligible questions for fallback_per_type={per_type}: {eligible_totals}")

    rng = random.Random(cfg.eval.seed + 3030)
    chosen: list[dict[str, Any]] = []

    for qt in QUESTION_TYPES:
        by_hop = groups_by_type_hop[qt]
        for h in by_hop:
            rng.shuffle(by_hop[h])

        if qt == "null_query":
            picked: list[dict[str, Any]] = []
            for grp in by_hop[0]:
                if len(picked) + len(grp) <= per_type:
                    picked.extend(grp)
                if len(picked) == per_type:
                    break
            chosen.extend(picked)
            continue

        hops = sorted(by_hop.keys())
        avail_by_hop = {h: sum(len(g) for g in by_hop[h]) for h in hops}
        total_avail = sum(avail_by_hop.values())

        quotas: dict[int, int] = {}
        for h in hops:
            prop = int(round(per_type * (avail_by_hop[h] / total_avail)))
            floor_h = min(avail_by_hop[h], 12) if h >= 3 else min(avail_by_hop[h], 10)
            quotas[h] = min(avail_by_hop[h], max(floor_h, prop))

        while sum(quotas.values()) > per_type:
            h_max = max(hops, key=lambda h: (quotas[h], h))
            quotas[h_max] -= 1
        while sum(quotas.values()) < per_type:
            cands = [h for h in hops if quotas[h] < avail_by_hop[h]]
            if not cands:
                break
            h_pick = max(cands, key=lambda h: avail_by_hop[h] - quotas[h])
            quotas[h_pick] += 1

        qt_picked: list[dict[str, Any]] = []
        picked_qids: set[str] = set()
        for h in hops:
            q_h = quotas[h]
            got = 0
            for grp in by_hop[h]:
                if got + len(grp) <= q_h:
                    qt_picked.extend(grp)
                    picked_qids.update(m["qid"] for m in grp)
                    got += len(grp)
                if got == q_h:
                    break

        if len(qt_picked) < per_type:
            for h in hops:
                for grp in by_hop[h]:
                    if any(m["qid"] in picked_qids for m in grp):
                        continue
                    if len(qt_picked) + len(grp) <= per_type:
                        qt_picked.extend(grp)
                        picked_qids.update(m["qid"] for m in grp)
                    if len(qt_picked) == per_type:
                        break
                if len(qt_picked) == per_type:
                    break

        if len(qt_picked) != per_type:
            raise RuntimeError(f"Failed to pack exact {per_type} items for {qt}, got {len(qt_picked)}")
        chosen.extend(qt_picked)

    chosen.sort(key=lambda x: x["qid"])

    # Hard zero-leakage assertions
    chosen_qids = {r["qid"] for r in chosen}
    chosen_groups = {r["group_key"] for r in chosen}
    chosen_urls = {_canonical_url(ev.get("url", "")) for r in chosen for ev in r["evidence_list"] if _canonical_url(ev.get("url", ""))}
    chosen_titles = {
        _canonical_title(ev.get("title", ""))
        for r in chosen
        for ev in r["evidence_list"]
        if len(_canonical_title(ev.get("title", ""))) >= 20
    }
    assert len(chosen_qids & excl_qids) == 0, "QID overlap detected"
    assert len(chosen_groups & excl_groups) == 0, "Question group overlap detected"
    assert len(chosen_urls & excl_urls) == 0, "Gold URL overlap detected"
    assert len(chosen_titles & excl_titles) == 0, "Gold article title overlap detected"

    test_rows = [{k: v for k, v in r.items() if k != "group_key"} for r in chosen]

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        canon = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows)
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]

    dev_sha = _write_jsonl(splits_dir / "dev.jsonl", dev_rows)
    test_sha = _write_jsonl(splits_dir / "test.jsonl", test_rows)

    manifest = {
        "qa_sha256": qa_sha,
        "seed": cfg.eval.seed,
        "dev": {
            "path": "data/splits/dev.jsonl",
            "split_sha256": dev_sha,
            "total_questions": len(dev_rows),
            "by_type_hop": {
                f"{qt}|hop={h}": c
                for (qt, h), c in sorted(Counter((r["question_type"], len(r["evidence_list"])) for r in dev_rows).items())
            },
        },
        "test": {
            "path": "data/splits/test.jsonl",
            "split_sha256": test_sha,
            "total_questions": len(test_rows),
            "unique_question_groups": len(chosen_groups),
            "overlap_qids": 0,
            "overlap_question_groups": 0,
            "overlap_canonical_urls": 0,
            "overlap_canonical_titles": 0,
            "by_type_hop": {
                f"{qt}|hop={h}": c
                for (qt, h), c in sorted(Counter((r["question_type"], len(r["evidence_list"])) for r in test_rows).items())
            },
        },
    }
    (splits_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
