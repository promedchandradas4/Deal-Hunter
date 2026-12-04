"""Planning agent: scan, price, critique, then hand the survivors to a human.

  scan RSS deals → price each with the ensemble → discount = estimate - price
     → below threshold: remembered, ignored
     → critic sanity-check → not genuine: FLAGGED (human can still override)
                           → genuine: PENDING REVIEW (or auto-alert if AUTO_ALERT and very strong)
  human approves → Messaging agent alerts · human rejects → remembered, never shown again
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from .agent import Agent
from .config import Settings, get_settings
from .deals import Deal
from .memory import REVIEW_STATUSES, DealMemory


@dataclass
class RunSummary:
    scanned: int = 0
    evaluated: int = 0
    queued: int = 0
    flagged: int = 0
    alerted: int = 0
    best_discount: float | None = None
    opportunity_ids: list[int] = field(default_factory=list)


class PlanningAgent(Agent):
    name = "Planning Agent"
    color = Agent.GREEN

    def __init__(self, settings: Settings | None = None, scanner=None, ensemble=None, critic=None,
                 messenger=None, memory: DealMemory | None = None, collection=None):
        self.log("Planning Agent is initializing")
        self.settings = settings or get_settings()
        if scanner is None:
            from .scanner_agent import ScannerAgent

            scanner = ScannerAgent(self.settings)
        if ensemble is None:
            from .ensemble_agent import EnsembleAgent

            ensemble = EnsembleAgent(collection, self.settings)
        if critic is None:
            from .critic_agent import CriticAgent

            critic = CriticAgent(self.settings)
        if messenger is None:
            from .messaging_agent import MessagingAgent

            messenger = MessagingAgent(self.settings)
        self.scanner, self.ensemble, self.critic, self.messenger = scanner, ensemble, critic, messenger
        self.memory = memory or DealMemory(self.settings.db_path)
        self._decision_lock = threading.Lock()  # one human decision at a time: no double alerts
        self.log("Planning Agent is ready")

    def evaluate(self, deal: Deal) -> int | None:
        s = self.settings
        est = self.ensemble.price(deal.product_description)
        discount = round(est.estimate - deal.price, 2)
        record = dict(url=deal.url, description=deal.product_description, price=deal.price, estimate=est.estimate,
                      discount=discount, confidence=est.confidence, members=est.members, score=0.0)
        if discount < s.deal_threshold:
            self.log(f"Discount ${discount:.0f} below threshold - remembering and moving on")
            return self.memory.add(**record, status="below_threshold")

        try:
            verdict = self.critic.review(deal, est.estimate, est.members)
            genuine, critic_conf, flags, reason = verdict.is_genuine, verdict.confidence, verdict.red_flags, verdict.reason
        except Exception as error:
            # An unreviewed deal must not look verified: flag it so a human takes a closer look.
            self.log(f"Critic failed: {error}")
            genuine, critic_conf, flags, reason = False, 0.0, ["critic unavailable"], "The critic could not review this deal."
        confidence = round(min(est.confidence, critic_conf), 2)
        score = round(discount * confidence, 2)
        record.update(critic_genuine=int(genuine), critic_confidence=critic_conf, red_flags=flags,
                      critic_reason=reason, confidence=confidence, score=score)

        if not genuine:
            self.log(f"Critic flagged the deal: {flags}")
            return self.memory.add(**record, status="flagged")
        if s.auto_alert and discount >= s.auto_alert_min_discount and confidence >= max(s.min_confidence, 0.75):
            text = self.messenger.notify(deal.product_description, deal.price, est.estimate, deal.url)
            return self.memory.add(**record, status="alerted", decision_note="auto-alert", alert_text=text)
        status = "pending_review" if confidence >= s.min_confidence else "flagged"
        if status == "flagged":
            record["red_flags"] = flags + ["low confidence"]
        return self.memory.add(**record, status=status)

    def plan(self) -> RunSummary:
        self.log("Planning Agent is kicking off a run")
        summary = RunSummary()
        try:
            selection = self.scanner.scan(memory=self.memory.seen_urls())
            deals = selection.deals[:5] if selection else []
            summary.scanned = len(deals)
            for deal in deals:
                try:
                    oid = self.evaluate(deal)
                except Exception as error:
                    self.log(f"Could not evaluate {deal.url}: {error}")
                    continue
                summary.evaluated += 1
                if oid is None:
                    continue
                summary.opportunity_ids.append(oid)
                o = self.memory.get(oid)
                if summary.best_discount is None or o["discount"] > summary.best_discount:
                    summary.best_discount = o["discount"]
                summary.queued += o["status"] == "pending_review"
                summary.flagged += o["status"] == "flagged"
                summary.alerted += o["status"] == "alerted"
            self.memory.log_run(summary.scanned, summary.queued, summary.flagged, summary.alerted, summary.best_discount)
        except Exception as error:
            self.memory.log_run(summary.scanned, summary.queued, summary.flagged, summary.alerted,
                                summary.best_discount, str(error))
            raise
        self.log(f"Planning Agent finished: {summary}")
        return summary

    # ------------------------------------------------------------------ human decisions

    def _waiting(self, opportunity_id: int) -> dict:
        o = self.memory.get(opportunity_id)
        if not o or o["status"] not in REVIEW_STATUSES:
            raise ValueError(f"Opportunity #{opportunity_id} is not waiting for review")
        return o

    def approve(self, opportunity_id: int, note: str = "") -> str:
        with self._decision_lock:
            o = self._waiting(opportunity_id)
            text = self.messenger.notify(o["description"], o["price"], o["estimate"], o["url"])
            self.memory.decide(opportunity_id, "alerted", note or "approved", text)
        return text

    def reject(self, opportunity_id: int, note: str = "") -> None:
        with self._decision_lock:
            self._waiting(opportunity_id)
            self.memory.decide(opportunity_id, "rejected", note)
