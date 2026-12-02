"""Ambiguous meter wording answered with a clarifying question by code -- before triage, so no LLM call, no
retrieval, no SQL (P0-2, 2 Dec 2026).

'Show lagging meters' / 'Which meters are lagging?' has no agreed business meaning. The project knowledge only
defines 'lagging' for two other things:
  * a PLACE lagging behind (business_rules.yaml sat_progress: 'Lagging/behind = lowest % SAT vs MI'; the global
    rule 'lowest/lagging/behind = ASC'; domain_knowledge.yaml installed_meters) -- a ranking of projects / zones,
    not a set of meters;
  * a lagging POWER FACTOR (business_rules.yaml mdm_power_factor keywords 'lagging pf', 'lagging power factor';
    triage _TECHNICAL_RES only with reactive / kvar / current / load).
glossary.yaml, kpi_definitions.yaml, semantic_layer.yaml and table_metadata.yaml have no entry. Live 2 Dec (R12
benchmark pf-12) the bare wording was answered as the SAT rate by project -- a guess. So a meter-level 'lagging'
with no measure named is asked back, offering only the meter sets the data has a card for.

Mid-conversation the message is left to the pipeline when it points at the earlier answer ('which meters are
lagging there?'); a self-contained 'show lagging meters' is still asked back.
"""

from __future__ import annotations
import re
from gmr_agents.agents.common import _METER_SERIAL_RE
from gmr_agents.agents.router.triage import _MEASURE_RE

# 'lagging' / 'laggard(s)' / Hinglish 'pichhde' / Hindi 'पिछड़े'. Never bare 'lag' / 'lage' / 'lagaa': in Hinglish
# 'meter lag gaya' = installed. 'pichhle' (= previous, a period) is a different word from 'pichhde'.
_LAG_RE = re.compile(r"\blagg(?:ing|ards?)\b|\bpichh?a?d(?:e|a|i|ey)\b|पिछड़", re.I)
_METER_RE = re.compile(r"\bmeters?\b|\bmetar\w*|मीटर", re.I)
# A measure the electrical sense names without the words in triage._MEASURE_RE ('lagging current', 'reactive').
_EXTRA_MEASURE_RE = re.compile(r"\breactive\b|\bkvar\w*|\blagging (?:current|load)\b", re.I)
# Words that point at an earlier answer -- mid-conversation those are resolved from the context instead.
_BACK_REF_RE = re.compile(
    r"\b(?:there|these|those|that|this|it|its|them|their|same|above|wahan|wahaan|yahan|inme|unme|isme|usme|inmein|"
    r"unmein|ismein|usmein)\b|वहाँ|वहां|इनमें|उनमें|इसमें|उसमें", re.I)

REPLY = ("Could you tell me which meters you mean by 'lagging'? For example: Low power factor (Low PF) meters, "
         "eligible meters still pending SAT, meters supplied but not yet installed (stock), or meters not "
         "communicating (never comm / not in communication).")


def match(question: str, prior_turns: list[dict] | None = None) -> str | None:
    """The clarifying reply (English) when the message asks for 'lagging' meters without naming a measure; else
    None."""
    q = " ".join(str(question or "").split())
    if not q or len(q) > 140 or not _LAG_RE.search(q) or not _METER_RE.search(q):
        return None
    if _MEASURE_RE.search(q) or _EXTRA_MEASURE_RE.search(q) or _METER_SERIAL_RE.search(q):
        return None  # 'lagging PF meters', 'meters lagging on SAT', one named meter: the measure is stated
    if prior_turns and _BACK_REF_RE.search(q):
        return None
    return REPLY
