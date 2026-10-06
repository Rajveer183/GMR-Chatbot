"""Intent router: decides MDM vs WFM vs "unclear" for a question, before
either domain's planner ever runs. By explicit instruction there is no
"both" outcome -- a question that genuinely needs both domains is
"unclear" too, same as any other case not confidently resolved to one.
Two signals, combined:

1. Keyword/entity signals built from each domain's REAL schema (table and
   column names in gmr_agents/schema_catalog.py's MDM_TABLES/WFM_TABLES) --
   never a hand-maintained wordlist that goes stale as tables change.
   Words shared by both domains' schemas (verified: zone, circle, division,
   sub_division, discom_code, feeder_code, dtr_code, meter_type,
   sub_station, sub_station_code, meter_serial_number, smart_meter_type --
   the common geo-hierarchy/meter-identity columns both domains happen to
   carry) are excluded from each domain's signal vocabulary, since matching
   one of those proves nothing about which domain a question belongs to.
2. An LLM tiebreaker (gmr_agents/prompts.py::build_router_prompt), used
   whenever the keyword signal is weak or the two domains' scores are close
   -- given a compact description of what each domain's tables can actually
   answer, not just a keyword count.

Every decision is logged with the request's trace ID (backend/
logging_config.py's new_trace_id, same pattern backend/agent/graph.py
already uses) so a misrouted question is debuggable from the server log
alone: which keywords matched, what the LLM said, and why.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from shared import openai_llm
from gmr_agents import prompts
from gmr_agents.schema_catalog import get_catalog

log = logging.getLogger(__name__)

_VALID_DOMAINS = {"mdm", "wfm", "unclear"}
_VALID_CONFIDENCE = {"high", "low"}

# A keyword-score gap of at least this much (out of each domain's own
# matched-term count) is treated as "clear enough to skip the LLM call" --
# below it, the two domains are close enough that only the LLM's actual
# understanding of the question (not a term count) should decide.
_CLEAR_WIN_MARGIN = 2

MDM_SUMMARY = (
    "energy theft/loss suspects and area-level theft risk scores; voltage "
    "and current quality (imbalance, low-voltage pockets, deviation/drop/"
    "fluctuation from nominal); power factor (low power factor meters and "
    "deterioration trends); load and network loss (DTR/feeder loss, load "
    "diversion/violation, overload breaches); outage and reliability "
    "(hidden outages, outage rankings, reliability indices and improvement "
    "trends, power outage events); anomaly detection (consumption spikes/"
    "drops, repeat anomalies, reverse flow); data quality issues; device/"
    "meter communication failures; the meter master and installation "
    "dimension (identity, feeder/DTR/substation mapping, meter-level "
    "energy); and per-meter ENERGY billing and consumption -- the actual "
    "kWh/usage-based utility bill and daily/block-level energy usage "
    "readings for a meter (NOT WFM's revenue-collection/SAT-invoice "
    "billing below -- if a question just says \"billing\" with no other "
    "context, it usually means this energy bill)."
)
WFM_SUMMARY = (
    "consumer complaints and their ticket status (open/active, resolution, "
    "technician/agency assignment, ageing, non-QC/unverified complaints); "
    "service installations (new connections, meter change-outs, pending "
    "stages, day/month trends), meter indexing, decommissioned meters, and "
    "discom-owned meter assets; SAT (site acceptance test) tracking -- "
    "meter-to-SAT mappings and SAT milestones; field technician/agency "
    "productivity (day/month, productivity trends); smart-meter asset and "
    "inventory records (serials, activation, warehouse/agency custody, "
    "monthly stock balance, unutilized stock); meter defect events; meter "
    "journey/lifecycle stage tracking; and revenue COLLECTION (SAT invoice "
    "snapshots -- invoices raised for completed installation work, "
    "revenue-pending stages, revenue/receivables ageing, dashboard KPI "
    "stats) -- NOT the per-meter energy/kWh utility bill (that's MDM's "
    "billing table above); this is billing for installation/service work."
)


@dataclass
class KeywordSignal:
    mdm_score: int
    wfm_score: int
    mdm_terms: list[str] = field(default_factory=list)
    wfm_terms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"mdm_score": self.mdm_score, "wfm_score": self.wfm_score,
                "mdm_terms": self.mdm_terms, "wfm_terms": self.wfm_terms}


def _domain_vocabulary(domain: str) -> set[str]:
    words: set[str] = set()
    for t in get_catalog(domain).list_tables():
        words.add(t.table_name)
        words.update(c.column_name for c in t.columns)
    # Split snake_case into individual words too -- "old_meter_serial_number"
    # as a whole phrase rarely appears verbatim in a question, but "meter"
    # and "serial" inside it are real signal words on their own.
    split_words: set[str] = set()
    for w in words:
        split_words.update(part for part in w.split("_") if len(part) > 2)
    return (words | split_words) - _STOPWORDS


_STOPWORDS = {
    # Generic words that appear inside real column names (e.g. "pf_for_
    # billing_period", "old_meter_serial_number") but carry no domain
    # signal on their own -- also excludes columns' own common structural
    # suffixes (id/no/code/key/status/number/count/total/name/date/time)
    # which, like the geo-hierarchy columns already excluded above, are
    # common vocabulary across BOTH domains' tables and prove nothing
    # about which one a question means.
    "for", "and", "the", "new", "old", "is", "are", "was", "were", "in", "on",
    "at", "by", "of", "to", "id", "no", "date", "time", "type", "name",
    "code", "key", "status", "number", "count", "total",
    # "current" is genuinely ambiguous, not just noisy inside a compound
    # name: it's the common English adjective ("current status", "at the
    # current time") AND, in this domain, a real electrical-measurement
    # term (current_imbalance/current_unbalance -- present in hes_gold's
    # full 60-table set, just not in MDM_TABLES' curated shortlist right
    # now). Verified directly this ambiguity produces a real false
    # positive: "What is the current status?" -- no real domain term at
    # all -- matched WFM's own gold_meter_installation_pending_stage_
    # snapshot.current_stage column via this word alone, and got
    # confidently routed to WFM instead of "unclear". If a
    # current_imbalance-shaped table is ever added to MDM_TABLES, revisit
    # this exclusion rather than assuming it's still the right call. (It
    # has now been added -- current_imbalance/current_unbalance are both in
    # MDM_TABLES as of the hes_gold expansion below -- and this exclusion
    # was re-confirmed still correct: "current" stays ambiguous regardless
    # of which table it lives in.)
    "current",
    # Found via the SAME kind of live-observed false positive as "current"
    # above, after expanding MDM_TABLES from 6 to 53 hes_gold tables:
    # generic English words that happen to be a whole table name or a
    # split-by-underscore fragment of one (e.g. "low_power_factor_meters"
    # -> "meters", "power_factor_deterioration" -> "deterioration") aren't
    # reliable domain signal just because SOME table happens to be named
    # that -- confirmed directly: "What is the average customer
    # satisfaction score for meters?" and "...credit score for consumers?"
    # (both genuinely no-domain-match questions, correctly "unclear" before
    # the expansion) started matching MDM via "score"+"meters" and
    # "score"+"consumers" alone, decisively enough to skip the LLM
    # tiebreaker entirely and wrongly route to "mdm". These are also
    # exactly the kind of word a genuinely unrelated question is likely to
    # contain by coincidence (a "score" of some kind, a count of "events"),
    # unlike a genuinely technical term (imbalance/deviation/fluctuation/
    # deterioration/anomaly/violation), which stays real signal.
    "score", "meters", "consumers", "daily", "summary", "index", "indices",
    "events", "detected", "tracking", "trend", "trends", "improvement",
    "quality", "issues", "ranking", "capacity", "peak", "loading", "loss",
    "out", "pct", "band", "drop", "spike", "breach",
}

_MDM_VOCAB: set[str] | None = None
_WFM_VOCAB: set[str] | None = None
_SHARED_VOCAB: set[str] | None = None


def _vocabularies() -> tuple[set[str], set[str]]:
    global _MDM_VOCAB, _WFM_VOCAB, _SHARED_VOCAB
    if _MDM_VOCAB is None or _WFM_VOCAB is None:
        raw_mdm, raw_wfm = _domain_vocabulary("mdm"), _domain_vocabulary("wfm")
        shared = raw_mdm & raw_wfm
        _SHARED_VOCAB = shared
        _MDM_VOCAB, _WFM_VOCAB = raw_mdm - shared, raw_wfm - shared
    return _MDM_VOCAB, _WFM_VOCAB


def _score(question: str, vocabulary: set[str]) -> tuple[int, list[str]]:
    tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    matched = sorted(tokens & vocabulary)
    return len(matched), matched


def _shared_terms(question: str) -> list[str]:
    """Terms the question uses that ARE real domain vocabulary but happen
    to be shared by both domains (e.g. "billing" -- a real hes_silver.
    billing table, AND a fragment of WFM's own rms_billing_date/total_
    lumpsum_billing_done_meters column names) -- excluded from each
    domain's OWN keyword_signal score (a shared term must never decide a
    winner on its own), but still real evidence the question is about
    something in scope, just not clearly which domain. Checked ONLY to
    keep the zero-signal shortcut below from misfiring on exactly this
    shape: verified live that "What is the total billing amount for zone
    AZAMGARH?" -- a genuinely answerable MDM question once hes_silver.
    billing was added -- scored 0/0 (since "billing" is shared, hence
    invisible to both per-domain vocabularies) and got routed straight to
    "unclear" with no LLM call at all, exactly the failure mode the
    zero-signal shortcut exists to AVOID for a truly signal-less question."""
    _vocabularies()  # ensures _SHARED_VOCAB is populated
    tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    return sorted(tokens & (_SHARED_VOCAB or set()))


def keyword_signal(question: str) -> KeywordSignal:
    mdm_vocab, wfm_vocab = _vocabularies()
    mdm_score, mdm_terms = _score(question, mdm_vocab)
    wfm_score, wfm_terms = _score(question, wfm_vocab)
    return KeywordSignal(mdm_score=mdm_score, wfm_score=wfm_score, mdm_terms=mdm_terms, wfm_terms=wfm_terms)


def classify_intent(
    question: str,
    prior_questions: list[str] | None = None,
    *,
    trace_id: str = "",
) -> dict:
    """Returns {"domain": "mdm"|"wfm"|"unclear", "reason": str,
    "confidence": "high"|"low", "signal_source": "keyword"|"llm"|
    "llm_unavailable", "keyword_signal": {...}}."""
    signal = keyword_signal(question)
    margin = abs(signal.mdm_score - signal.wfm_score)
    clear_winner = signal.mdm_score > 0 or signal.wfm_score > 0
    if clear_winner and margin >= _CLEAR_WIN_MARGIN:
        domain = "mdm" if signal.mdm_score > signal.wfm_score else "wfm"
        log.info(
            "[%s] router: keyword signal decisive -- domain=%s mdm=%d wfm=%d mdm_terms=%s wfm_terms=%s",
            trace_id, domain, signal.mdm_score, signal.wfm_score, signal.mdm_terms, signal.wfm_terms,
        )
        return {
            "domain": domain,
            "reason": f"Matched domain-specific terms: {signal.mdm_terms if domain == 'mdm' else signal.wfm_terms}.",
            "confidence": "high",
            "signal_source": "keyword", "keyword_signal": signal.to_dict(),
        }

    # Zero signal on BOTH sides -- not weak/tied, genuinely NOTHING in the
    # question matched either domain's real vocabulary at all -- skips the
    # LLM call entirely rather than asking it to invent a reason to pick
    # one. Verified this matters, not a hypothetical: "What is the current
    # status?" (literally no domain term after "status" is stripped as a
    # stopword) was still confidently routed to "wfm" by the LLM tiebreaker
    # despite build_router_prompt's own instruction to prefer "unclear"
    # here -- there is nothing for the model to reason from in this exact
    # shape, so this case never reaches it now.
    if signal.mdm_score == 0 and signal.wfm_score == 0:
        shared = _shared_terms(question)
        if not shared:
            log.info("[%s] router: zero keyword signal on both sides -- unclear, no LLM call.", trace_id)
            return {
                "domain": "unclear",
                "reason": "This question contains no term matching either domain's real tables or "
                          "columns. Try naming what you're asking about more specifically (a meter "
                          "reading/quality/billing concept for MDM, or a complaint/installation/asset "
                          "concept for WFM).",
                "confidence": "high", "signal_source": "keyword", "keyword_signal": signal.to_dict(),
            }
        log.info(
            "[%s] router: zero per-domain signal but shared/ambiguous term(s) %s present -- "
            "still asking the LLM tiebreaker rather than assuming unclear.",
            trace_id, shared,
        )

    if not openai_llm.available():
        log.info(
            "[%s] router: keyword signal weak/tied (mdm=%d wfm=%d) and no LLM available -- unclear.",
            trace_id, signal.mdm_score, signal.wfm_score,
        )
        return {
            "domain": "unclear",
            "reason": "This question doesn't clearly match either domain's terms, and the AI "
                      "tiebreaker isn't available right now to decide with more understanding. "
                      "Try naming what you're asking about more specifically (a meter reading/"
                      "quality/billing concept for MDM, or a complaint/installation/asset concept for WFM).",
            "confidence": "low", "signal_source": "llm_unavailable", "keyword_signal": signal.to_dict(),
        }

    prompt = prompts.build_router_prompt(
        question, MDM_SUMMARY, WFM_SUMMARY,
        prior_questions=prior_questions, keyword_signal=signal.to_dict(),
    )
    raw = openai_llm.chat_json(prompt, system=prompts.ROUTER_SYSTEM, temperature=0.0)
    if not isinstance(raw, dict) or raw.get("domain") not in _VALID_DOMAINS:
        log.info("[%s] router: LLM tiebreaker returned no usable verdict -- unclear.", trace_id)
        return {
            "domain": "unclear",
            "reason": "Could not confidently determine which domain this question belongs to.",
            "confidence": "low", "signal_source": "llm", "keyword_signal": signal.to_dict(),
        }

    domain = raw["domain"]
    confidence = str(raw.get("confidence") or "").strip().lower()
    if confidence not in _VALID_CONFIDENCE:
        confidence = "low"
    log.info(
        "[%s] router: LLM tiebreaker -- domain=%s confidence=%s reason=%r (mdm=%d wfm=%d)",
        trace_id, domain, confidence, str(raw.get("reason"))[:150], signal.mdm_score, signal.wfm_score,
    )
    return {
        "domain": domain, "reason": str(raw.get("reason") or "").strip() or "Routed by the AI tiebreaker.",
        "confidence": confidence, "signal_source": "llm",
        "keyword_signal": signal.to_dict(),
    }
