"""Export the past answered questions (question -> SQL hints) into a file shipped with the code.

The SQL writer is shown similar past questions with the SQL that answered them
(retrieval/knowledge.py question_items). On a developer machine those come from
outputs/logs/questions.jsonl, which is never deployed -- so a fresh server would start
without them. This script writes the same set to gmr_agents/catalog/data/past_questions.json,
which the app reads before its own log.

The set is exactly what the app uses today: the newest PAST_QUESTIONS_MAX log lines,
keeping only questions answered with SQL that returned rows (no refusals, errors or empty
results), minus every trace_id in rejected_answers.yaml. A question asked several times
keeps its latest answer.

    cd backend
    .venv\\Scripts\\python.exe scripts\\export_past_questions.py            # default log, .env window
    .venv\\Scripts\\python.exe scripts\\export_past_questions.py --all      # the whole log
    .venv\\Scripts\\python.exe scripts\\export_past_questions.py --log path\\to\\questions.jsonl

Re-run it (and commit the file) when you want to ship newer hints. A wrong answer found
later: add its trace_id to rejected_answers.yaml -- it is then skipped here AND at runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)

from shared import config  # noqa: E402
from gmr_agents.retrieval import knowledge  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", default=os.path.join(config.OUTPUT_DIR, "logs", "questions.jsonl"),
                    help="questions.jsonl to read (default: outputs/logs/questions.jsonl)")
    ap.add_argument("--all", action="store_true", help="read the whole log, not just the newest PAST_QUESTIONS_MAX lines")
    ap.add_argument("--out", default=knowledge.SHIPPED_PAST_QUESTIONS_PATH)
    args = ap.parse_args()

    with open(args.log, encoding="utf-8") as fh:
        lines = fh.readlines()
    if not args.all:
        lines = lines[-config.PAST_QUESTIONS_MAX:]
    rejected = knowledge.rejected_trace_ids()
    past = knowledge.past_questions_from_log(lines, rejected)

    questions = [{"question": v["question"], "resolved": v["resolved"], "sql": v["sql"],
                  "extra": v["extra"], "trace_id": v["trace_id"], "at": v["at"]} for v in past.values()]
    payload = {
        "about": "Past answered questions offered to the SQL writer as hints. "
                 "Written by scripts/export_past_questions.py -- do not edit by hand; "
                 "reject a wrong one via rejected_answers.yaml.",
        "source_lines": len(lines),
        "questions": questions,
    }
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    os.replace(tmp, args.out)
    print(f"{len(questions)} past questions from {len(lines)} log lines "
          f"({len(rejected)} rejected trace ids skipped) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
