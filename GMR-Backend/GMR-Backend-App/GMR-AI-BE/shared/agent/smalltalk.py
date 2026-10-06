"""Recognising messages that are not data questions at all.

"thanks", "Hello", "ok", "bye" are not unanswerable data questions -- they
have no column or measure to fail to match in the first place. Running them
through route/plan/execute produces the planner's genuine, correct-for-a-real-
question refusal ("I could not match this question to a numeric column...
Available measures: none"), which is honest but reads as broken for a plain
greeting. This module catches that narrow class of message before it ever
reaches the planner, so it gets an on-topic, friendly reply instead.

Deliberately conservative: every check matches the WHOLE message (after light
punctuation/whitespace normalization), never a substring, so a real question
that happens to contain "ok" or "hi" inside a longer sentence is never
misclassified. Anything that doesn't fully match one of these fixed phrasings
falls through to `None` and runs the normal pipeline.
"""

from __future__ import annotations

import re
from typing import Any

GREETING_WORDS = {
    "hi", "hii", "hiii", "hello", "hey", "heya", "yo", "hola", "namaste",
    "good morning", "good afternoon", "good evening", "greetings",
}
THANKS_WORDS = {
    "thanks", "thank you", "thankyou", "thx", "ty", "much appreciated",
    "appreciate it", "appreciated", "cheers",
}
FAREWELL_WORDS = {"bye", "goodbye", "see you", "see ya", "later", "take care"}
ACK_WORDS = {
    "ok", "okay", "k", "kk", "sure", "cool", "nice", "great", "got it",
    "alright", "fine", "good", "perfect", "awesome", "understood",
}
HELP_WORDS = {
    "help", "what can you do", "what can i ask", "how does this work",
    "what should i ask", "how do i use this", "what do you do",
}

_GREETING_RE = re.compile(r"(hi|hello|hey|yo)\s*(there|guys|team)?")
_THANKS_RE = re.compile(r"thanks?( you)?( so much| a lot| very much)?")
_FAREWELL_RE = re.compile(r"(bye|goodbye)( for now| then)?")

_PUNCT_RE = re.compile(r"[^a-z0-9 ]+")


def _normalize(text: str) -> str:
    text = _PUNCT_RE.sub(" ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def classify(question: str) -> str | None:
    """Return "greeting" | "thanks" | "farewell" | "ack" | "help" for a
    message that is purely conversational, or None if it looks like an actual
    data question (including a short one -- "unit", "revenue" -- which must
    keep reaching the planner, not be swallowed here)."""
    text = _normalize(question)
    if not text:
        return None
    if text in GREETING_WORDS or _GREETING_RE.fullmatch(text):
        return "greeting"
    if text in THANKS_WORDS or _THANKS_RE.fullmatch(text):
        return "thanks"
    if text in FAREWELL_WORDS or _FAREWELL_RE.fullmatch(text):
        return "farewell"
    if text in ACK_WORDS:
        return "ack"
    if text in HELP_WORDS:
        return "help"
    return None


def _example_questions(datasets: list[Any]) -> list[str]:
    """A couple of real questions this data can actually answer, built the
    same way `node_refuse` builds its follow-ups -- from the most recently
    loaded file's real measures/dimensions, never invented column names."""
    if not datasets:
        return []
    profile = datasets[-1].profile
    dimension = profile.default_dimension()
    out: list[str] = []
    for measure in profile.measures[:2]:
        label = profile.label(measure)
        if dimension:
            out.append(f"What is the total {label} by {profile.label(dimension)}?")
        else:
            out.append(f"What is the total {label}?")
    return out[:3]


def respond(kind: str, datasets: list[Any]) -> tuple[str, list[str]]:
    """Returns (summary, followups) for a classified small-talk message."""
    has_data = bool(datasets)
    examples = _example_questions(datasets)

    if kind == "greeting":
        summary = (
            "Hello! Ask me anything about your uploaded data."
            if has_data
            else "Hello! Upload a spreadsheet and ask me questions about it in plain English."
        )
        return summary, examples

    if kind == "help":
        summary = (
            "I can answer questions about the spreadsheets you've uploaded -- "
            "totals, rankings, breakdowns and lookups. Try one of these, or "
            "ask about any column in your file."
            if has_data
            else "Upload a spreadsheet first, then ask me questions about it in plain English."
        )
        return summary, examples

    if kind == "thanks":
        return "You're welcome! Let me know if you have more questions about your data.", []

    if kind == "farewell":
        return "Goodbye! Come back anytime you have questions about your data.", []

    # "ack" -- a bare "ok"/"got it"/"cool" with nothing else to answer.
    return "Got it! Let me know if there's anything else you'd like to know about your data.", []
