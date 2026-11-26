"""Deploy seed: the pre-built knowledge a new server needs, so it answers from its first
second -- no catalog build, no embedding, no data-skeleton scan at startup.

    seed/catalog/<domain>_catalog.json   schema catalog (tables, columns, real values)
    seed/knowledge.json                  every retrieval index WITH its embedding vectors,
                                         the data skeleton and the schema dictionary

scripts/build_seed.py writes it from a running machine (refusing anything that looks like
personal data). At startup install() copies each file into place ONLY when it is missing,
so a server's own, newer files are never overwritten. The usual background refreshes
(catalog hourly, skeleton when older than DATA_SKELETON_MAX_AGE) then keep them current
without blocking a question.
"""

from __future__ import annotations

import logging
import os
import shutil

from shared import config

log = logging.getLogger(__name__)

SEED_DIR = os.path.join(config.PROJECT_ROOT, "seed")


def _catalog_dir() -> str:
    from gmr_agents.catalog import catalog

    return str(catalog._CACHE_DIR)


def targets() -> list[tuple[str, str]]:
    """(seed file, where the app reads it)."""
    from gmr_agents.retrieval import knowledge_store

    return [(os.path.join(SEED_DIR, "catalog", f"{d}_catalog.json"), os.path.join(_catalog_dir(), f"{d}_catalog.json"))
            for d in ("mdm", "wfm")] + [(os.path.join(SEED_DIR, "knowledge.json"), knowledge_store.PATH)]


def install() -> list[str]:
    """Copy every seed file whose target is missing. Returns the targets installed."""
    installed = []
    for src, dst in targets():
        if os.path.exists(dst) or not os.path.exists(src):
            continue
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = f"{dst}.seed.tmp"
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
            installed.append(dst)
        except OSError:
            log.warning("seed: could not install %s -> %s", src, dst, exc_info=True)
    if installed:
        # Anything already read before the copy must re-read the seeded files.
        from gmr_agents.retrieval import knowledge_store

        knowledge_store._CACHE.pop(knowledge_store.PATH, None)
        log.info("seed: installed %s", ", ".join(os.path.basename(p) for p in installed))
    return installed
