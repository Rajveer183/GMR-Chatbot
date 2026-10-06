"""Domain-bound agent objects: MDMAgent and WFMAgent.

gmr_agents/graph.py's plan/execute/verify nodes used to call
sql_planner.create_sql_plan / athena_executor.execute_sql /
athena_verifier.verify_sql directly, threading a `domain` string and a
`schema_catalog.get_catalog(domain)` lookup through every call site --
"which agent" was an implicit parameter, not a real object. This module
gives each domain its own object instead, so "the MDM agent" and "the WFM
agent" are genuinely separate, independently-referenceable things (clearer
ownership, easier to mock in a test, free to diverge from each other later)
rather than a domain string passed around.

This is a structural change only, not a behavior change: each method below
is a thin pass-through to the exact same module-level function with the
exact same arguments as before -- sql_planner.py / athena_executor.py /
athena_verifier.py are untouched. Those modules never actually branched on
domain in code; the only difference between MDM and WFM was always the
schema data each catalog returns (which tables/columns exist, which engine
they need), so there was never domain-specific logic to duplicate into two
subclasses -- just a domain-specific catalog to bind once.
"""

from __future__ import annotations

from typing import ClassVar

from gmr_agents import athena_executor, athena_verifier, sql_planner
from gmr_agents.schema_catalog import AthenaCatalog, get_catalog


class DomainAgent:
    """Base class -- never instantiated directly. See MDMAgent / WFMAgent."""

    domain: ClassVar[str]

    def __init__(self) -> None:
        self.catalog: AthenaCatalog = get_catalog(self.domain)

    def plan(
        self,
        question: str,
        prior_questions: list[str] | None = None,
        *,
        retry_hint: str | None = None,
    ) -> dict:
        return sql_planner.create_sql_plan(
            question, self.domain, self.catalog, prior_questions or [], retry_hint=retry_hint,
        )

    def execute(self, plan: dict) -> dict:
        return athena_executor.execute_sql(plan, self.catalog)

    def verify(self, plan: dict, result: dict) -> dict:
        return athena_verifier.verify_sql(plan, result, self.catalog)

    def build_profile(self, plan: dict):
        return athena_executor.build_profile_for_plan(plan, self.catalog)


class MDMAgent(DomainAgent):
    """Meter Data Management: theft/loss, voltage quality, meter master,
    billing/usage, device status -- hes_gold only (Athena)."""

    domain = "mdm"


class WFMAgent(DomainAgent):
    """Workforce Management: complaints, installations, technician/agency
    activity, smart-meter assets -- Athena gmr_wfm_silver + Postgres
    gold_* tables."""

    domain = "wfm"


_AGENTS: dict[str, DomainAgent] = {}


def get_agent(domain: str) -> DomainAgent:
    """MDMAgent for "mdm", WFMAgent for "wfm" -- memoized, one instance per
    domain per process (mirrors schema_catalog.get_catalog's own per-domain
    singleton, which each agent wraps)."""
    if domain not in _AGENTS:
        if domain == "mdm":
            _AGENTS[domain] = MDMAgent()
        elif domain == "wfm":
            _AGENTS[domain] = WFMAgent()
        else:
            raise ValueError(f"No agent for domain {domain!r} -- only 'mdm' and 'wfm' have agents.")
    return _AGENTS[domain]
