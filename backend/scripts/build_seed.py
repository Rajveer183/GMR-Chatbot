"""Build the deploy seed (backend/seed/) so a new server answers from its first second.

What it writes (gmr_agents/ops/seed.py installs these at startup when missing):
    seed/catalog/mdm_catalog.json, seed/catalog/wfm_catalog.json   this machine's schema catalog
    seed/knowledge.json   every retrieval index with its embedding vectors, the data skeleton
                          and the schema dictionary -- re-indexed here exactly as a fresh server
                          sees them (shipped past questions only, no local question log), so the
                          server has nothing left to embed

Personal data: the data skeleton's old sample rows (real consumers' names, mobile numbers,
addresses) are stripped, and the result is scanned -- any mobile-number-like value that is
not already in the tracked YAML/JSON training files stops the build.

    cd backend
    .venv\\Scripts\\python.exe scripts\\build_seed.py

Run it after the catalog / skeleton / training data changed and commit seed/.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)

from shared import config  # noqa: E402

SEED = os.path.join(BACKEND, "seed")
_MOBILE = re.compile(r"(?<![\d.])[6-9]\d{9}(?![\d.])")


def _known_numbers() -> set[str]:
    """Numbers already in the tracked training files (e.g. example consumer numbers)."""
    data_dir = os.path.join(BACKEND, "gmr_agents", "catalog", "data")
    found: set[str] = set()
    for name in os.listdir(data_dir):
        with open(os.path.join(data_dir, name), encoding="utf-8") as fh:
            found.update(_MOBILE.findall(fh.read()))
    return found


def _strip_personal(knowledge: dict) -> None:
    arts = knowledge.get("artifacts") or {}
    for t in ((arts.get("data_skeleton") or {}).get("body") or {}).get("tables") or []:
        t.pop("sample", None)
    for t in (((arts.get("schema_dictionary") or {}).get("body") or {}).get("tables") or {}).values():
        t.pop("sample_rows", None)


def _scan(label: str, text: str, allowed: set[str]) -> list[str]:
    bad = sorted(set(_MOBILE.findall(text)) - allowed)
    if bad:
        print(f"  !! {label}: {len(bad)} mobile-like number(s), e.g. {bad[:3]}")
    return bad


def main() -> int:
    work = tempfile.mkdtemp(prefix="gmr_seed_")
    try:
        # 1. A working copy of this machine's knowledge store, without personal data.
        src = os.path.join(config.OUTPUT_DIR, config.KNOWLEDGE_FILE)
        with open(src, encoding="utf-8") as fh:
            knowledge = json.load(fh)
        _strip_personal(knowledge)
        work_knowledge = os.path.join(work, "knowledge.json")
        with open(work_knowledge, "w", encoding="utf-8") as fh:
            json.dump(knowledge, fh)

        # 2. Re-index as a fresh server would: this catalog cache (no live refresh), the shipped
        #    past questions only (an empty question log), into the working copy.
        from gmr_agents.retrieval import knowledge_store
        from gmr_agents.catalog.catalog import get_catalog
        from gmr_agents.catalog import business_rules

        knowledge_store.PATH = work_knowledge
        knowledge_store._CACHE.clear()
        config.LOG_DIR = os.path.join(work, "logs")
        os.makedirs(config.LOG_DIR)
        for domain in ("mdm", "wfm"):
            get_catalog(domain).warm_start()
            print(f"catalog {domain}: {len(get_catalog(domain).list_tables())} tables")
        business_rules.warm_retrieval()
        knowledge_store._CACHE.clear()
        with open(work_knowledge, encoding="utf-8") as fh:
            knowledge = json.load(fh)
        _strip_personal(knowledge)  # a skeleton rebuilt meanwhile carries none, but be sure

        # 3. Refuse personal data.
        allowed = _known_numbers()
        bad = _scan("artifacts", json.dumps(knowledge.get("artifacts"), ensure_ascii=False), allowed)
        for name, ix in (knowledge.get("indexes") or {}).items():
            bad += _scan(f"index {name}", "\n".join(str(r.get("text", "")) for r in ix.get("rows") or []), allowed)
        catalogs = {d: os.path.join(str(get_catalog(d)._cache_path)) for d in ("mdm", "wfm")}
        for d, path in catalogs.items():
            with open(path, encoding="utf-8") as fh:
                bad += _scan(f"{d} catalog", fh.read(), allowed)
        if bad:
            print("seed NOT written: remove the personal data above first")
            return 1

        # 4. Write seed/.
        os.makedirs(os.path.join(SEED, "catalog"), exist_ok=True)
        for d, path in catalogs.items():
            shutil.copyfile(path, os.path.join(SEED, "catalog", f"{d}_catalog.json"))
        out = os.path.join(SEED, "knowledge.json")
        with open(out + ".tmp", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(knowledge, fh, ensure_ascii=False, separators=(",", ":"))
        os.replace(out + ".tmp", out)
        sizes = {n: len(ix.get("rows") or []) for n, ix in knowledge["indexes"].items()}
        print(f"seed written: {out} ({os.path.getsize(out) // 1024} KB) indexes {sizes}, "
              f"artifacts {sorted(knowledge.get('artifacts') or {})}")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
