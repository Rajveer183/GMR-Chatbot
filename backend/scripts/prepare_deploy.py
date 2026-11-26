"""Check (and optionally clean) an outputs/ folder before the backend serves other users.

outputs/ holds per-machine runtime state that must NOT carry over from a developer machine
to a server: every chat (no owner -- all users would see them), the answer cache, the
past-question index, LLM cooldowns (a model parked on your laptop stays parked), the
prewarm store and the logs (every question ever asked). The server must start with an
empty outputs/; the app recreates what it needs. Past-question hints ship with the code
instead (gmr_agents/catalog/data/past_questions.json, scripts/export_past_questions.py).

    python scripts/prepare_deploy.py                          # check backend/outputs, change nothing
    python scripts/prepare_deploy.py --outputs /srv/gmr/outputs
    python scripts/prepare_deploy.py --outputs /srv/gmr/outputs --reset
          # moves everything in it to <outputs>_backup_<time>/ (nothing is deleted);
          # keeps only catalog_cache/ (the schema catalog, rebuilt from the DB if absent)

Exit code 0 = clean, 1 = something needs attention.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from datetime import datetime

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Safe to keep: rebuilt from the database, holds no user data.
KEEP = {"catalog_cache"}

# What each known item is, for the report.
KNOWN = {
    "gmr_chat_sessions.json": "every chat -- no owner, every user would see them",
    "answer_cache.json": "cached answers from this machine's testing",
    "knowledge.json": "retrieval index built here (rebuilt at startup)",
    "sql_results.json": "cached query results",
    "llm_cooldowns.json": "LLM models parked on this machine",
    "prewarm_sessions.json": "prewarm store (prewarm is off)",
    "logs": "every question asked here, LLM calls, feedback",
    "digests": "daily digests built from this machine's logs",
    "models": "embedding model downloads (the Docker image ships its own)",
}
# (knowledge.json here would be kept by the app over the shipped seed -- so it is reported
# like everything else: a server must start from the seed, not a developer's copy.)


def _env_values(path: str) -> dict[str, str]:
    out = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    out[k.strip()] = v.strip()
    except OSError:
        pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs", default=os.path.join(BACKEND, "outputs"))
    ap.add_argument("--env", default=os.path.join(BACKEND, ".env"))
    ap.add_argument("--reset", action="store_true", help="move everything except catalog_cache/ to a backup folder")
    args = ap.parse_args()
    outputs = os.path.abspath(args.outputs)
    problems = 0

    print(f"outputs folder: {outputs}")
    leftovers = sorted(n for n in os.listdir(outputs) if n not in KEEP) if os.path.isdir(outputs) else []
    if not leftovers:
        print("  OK  empty (the app creates what it needs on first start)")
    for name in leftovers:
        print(f"  !!  {name:24} {KNOWN.get(name, 'runtime file from another run')}")
    problems += bool(leftovers)

    if leftovers and args.reset:
        backup = f"{outputs.rstrip(os.sep)}_backup_{datetime.now():%Y%m%d_%H%M%S}"
        os.makedirs(backup)
        for name in leftovers:
            shutil.move(os.path.join(outputs, name), os.path.join(backup, name))
        print(f"  moved {len(leftovers)} item(s) to {backup}")
        problems -= 1

    print(f"settings: {args.env}")
    env = _env_values(args.env)
    if not env:
        print("  !!  .env not found -- the server needs one (copy .env.example and fill in secrets)")
        problems += 1
    else:
        if env.get("PREWARM_ENABLED", "0") not in ("0", "", "false"):
            print("  !!  PREWARM_ENABLED is on -- it spends LLM quota answering old questions (docker-compose forces 0)")
            problems += 1
        model = env.get("RETRIEVAL_EMBED_MODEL", "")
        with open(os.path.join(BACKEND, "Dockerfile"), encoding="utf-8") as fh:
            baked = next((l.split("=", 1)[1].strip() for l in fh if l.startswith("ARG EMBED_MODEL=")), "")
        if model and baked and model != baked:
            print(f"  !!  RETRIEVAL_EMBED_MODEL={model} but the Docker image bakes in {baked} -- "
                  "set EMBED_MODEL in docker-compose.yml to match")
            problems += 1
        else:
            print(f"  OK  embedding model {model or '(unset)'} is baked into the image")

    shipped = os.path.join(BACKEND, "gmr_agents", "catalog", "data", "past_questions.json")
    if os.path.exists(shipped):
        print(f"  OK  past-question hints ship with the code ({os.path.getsize(shipped) // 1024} KB)")
    else:
        print("  !!  past_questions.json missing -- run scripts/export_past_questions.py")
        problems += 1

    seed = os.path.join(BACKEND, "seed")
    missing = [p for p in ("knowledge.json", os.path.join("catalog", "mdm_catalog.json"),
                           os.path.join("catalog", "wfm_catalog.json")) if not os.path.exists(os.path.join(seed, p))]
    if missing:
        print(f"  !!  seed/ incomplete ({', '.join(missing)}) -- run scripts/build_seed.py, or the first start builds for minutes")
        problems += 1
    else:
        print("  OK  deploy seed present: the server answers at once, nothing built at startup")

    print("ready" if problems <= 0 else "needs attention (see !! above)")
    return 0 if problems <= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
