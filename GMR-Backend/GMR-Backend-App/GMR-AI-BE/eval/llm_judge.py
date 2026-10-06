"""LLM-as-judge: a second, independent evaluation signal alongside RAGAS,
deliberately built separately from it rather than through ragas's own
rubric-metric machinery (DiscreteMetric/RubricsScore in ragas.metrics) --
using this app's OWN transport (backend/openai_llm.py) means this grader
has no dependency on ragas or the langchain family at all, so it still
works even in an environment where the ragas install was skipped or broke.

Scores every case on a plain 1-5 rubric for CORRECTNESS (does the answer
state the right facts) and COMPLETENESS (does it address everything the
question actually asked -- catches an answer that names the right meter
but drops a second part of a compound question), plus a one-sentence
reason -- deliberately requiring the reason, not just the numbers, so a
suspicious score is checkable by reading, not just trusted.
"""

from __future__ import annotations

from dataclasses import dataclass

from shared import openai_llm

_JUDGE_SYSTEM = (
    "You are a strict, impartial grader for a data-analytics Q&A system. "
    "You are given a question, a verified ground-truth reference answer, and "
    "the system's actual answer. Grade the actual answer against the "
    "reference -- not against your own outside knowledge, since the "
    "reference is the source of truth for this specific dataset. "
    "Always reply with one JSON object."
)

_JUDGE_PROMPT_TEMPLATE = """QUESTION:
{question}

REFERENCE (ground truth):
{reference}

ACTUAL ANSWER (from the system being evaluated):
{answer}

Grade the ACTUAL ANSWER against the REFERENCE on two axes, each 1-5:

CORRECTNESS (1-5): Does the actual answer state the same core fact(s) as the
reference (the right entity, the right number, within reasonable rounding)?
  5 = fully correct, no discrepancy.
  3 = partially correct (right entity, wrong number, or vice versa).
  1 = wrong or contradicts the reference.

COMPLETENESS (1-5): Does the actual answer address everything the question
asked (e.g. a compound question with two parts must answer both)?
  5 = fully complete.
  3 = partially complete, missing one part of a multi-part question.
  1 = does not address the question asked.

Reply with exactly this JSON object:
{{
  "correctness": <1-5 integer>,
  "completeness": <1-5 integer>,
  "reason": "<one sentence: what specifically matched or didn't>"
}}"""


@dataclass
class JudgeVerdict:
    correctness: int | None
    completeness: int | None
    reason: str
    error: str | None = None


def judge_case(question: str, reference: str, answer: str) -> JudgeVerdict:
    prompt = _JUDGE_PROMPT_TEMPLATE.format(question=question, reference=reference, answer=answer)
    result = openai_llm.chat_json(prompt, system=_JUDGE_SYSTEM, temperature=0.0)
    if not isinstance(result, dict):
        return JudgeVerdict(None, None, "", error="Judge LLM returned no usable JSON.")
    try:
        return JudgeVerdict(
            correctness=int(result["correctness"]),
            completeness=int(result["completeness"]),
            reason=str(result.get("reason", "")).strip(),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return JudgeVerdict(None, None, "", error=f"Malformed judge response: {exc}")
