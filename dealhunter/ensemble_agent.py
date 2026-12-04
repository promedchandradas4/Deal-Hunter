"""Ensemble pricer:
- uses whichever pricers are available (frontier RAG always; fine-tuned specialist and neural network if set up),
  re-normalising the weights,
- returns every member's estimate plus a confidence score from how much they agree,
- a failing member is dropped for that call instead of crashing the run.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass, field

from .agent import Agent
from .config import Settings, get_settings

log = logging.getLogger(__name__)


@dataclass
class Estimate:
    estimate: float
    members: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.5  # 0..1

    @property
    def spread(self) -> float:
        values = list(self.members.values())
        return (max(values) - min(values)) if len(values) > 1 else 0.0


class EnsembleAgent(Agent):
    name = "Ensemble Agent"
    color = Agent.YELLOW

    def __init__(self, collection=None, settings: Settings | None = None, members: dict | None = None,
                 weights: dict | None = None, preprocessor=None):
        """members: {"name": object with .price(text) -> float}. Built automatically if not given."""
        self.settings = settings or get_settings()
        self.log("Initializing Ensemble Agent")
        if members is None:
            members, weights = self._build_members(collection)
        self.members = members
        self.weights = weights or {name: 1.0 for name in members}
        self.preprocessor = preprocessor
        if preprocessor is None and self.settings.preprocess:
            from .preprocessor import Preprocessor

            self.preprocessor = Preprocessor(self.settings)
        self.log(f"Ensemble Agent is ready with: {', '.join(self.members)}")

    def _build_members(self, collection):
        from .frontier_agent import FrontierAgent

        s = self.settings
        members = {"frontier": FrontierAgent(collection, s)}
        weights = {"frontier": s.weight_frontier}
        if s.use_specialist:
            try:
                from .specialist_agent import SpecialistAgent

                members["specialist"] = SpecialistAgent(s)
                weights["specialist"] = s.weight_specialist
            except Exception as error:
                log.warning("Specialist unavailable (%s) - continuing without it", error)
        if s.nn_weights.exists():
            try:
                from .neural_network_agent import NeuralNetworkAgent

                members["neural_network"] = NeuralNetworkAgent(s)
                weights["neural_network"] = s.weight_neural_network
            except Exception as error:
                log.warning("Neural network unavailable (%s) - continuing without it", error)
        return members, weights

    def price(self, description: str) -> Estimate:
        text = description
        if self.preprocessor is not None:
            try:
                text = self.preprocessor.preprocess(description)
            except Exception as error:
                log.warning("Preprocessing failed, using the raw description: %s", error)
        results: dict[str, float] = {}
        for name, member in self.members.items():
            try:
                value = float(member.price(text))
                if value > 0:
                    results[name] = value
            except Exception as error:
                log.warning("%s failed: %s", name, error)
        if not results:
            raise RuntimeError("No pricing model produced an estimate")
        weights = {name: self.weights.get(name, 1.0) for name in results}
        if sum(weights.values()) <= 0:  # every available member has weight 0: fall back to a plain average
            weights = {name: 1.0 for name in results}
        combined = sum(value * weights[name] for name, value in results.items()) / sum(weights.values())
        if len(results) > 1:
            dispersion = statistics.pstdev(results.values()) / max(statistics.mean(results.values()), 1e-6)
            confidence = max(0.0, min(1.0, 1 - dispersion))
        else:
            confidence = 0.6  # a single model: moderate confidence
        self.log(f"Ensemble Agent complete - ${combined:.2f} (confidence {confidence:.2f}) from {results}")
        return Estimate(round(combined, 2), results, round(confidence, 2))
