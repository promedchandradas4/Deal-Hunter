"""The fine-tuned specialist (weeks 6-7): a QLoRA fine-tune of Llama 3.2 served on Modal
(see llm_engineering/week8/pricer_service2.py). Only used when USE_SPECIALIST=true."""

from .agent import Agent
from .config import Settings, get_settings


class SpecialistAgent(Agent):
    name = "Specialist Agent"
    color = Agent.RED

    def __init__(self, settings: Settings | None = None):
        import modal

        self.settings = settings or get_settings()
        self.log("Specialist Agent is initializing - connecting to modal")
        Pricer = modal.Cls.from_name(self.settings.modal_app, "Pricer")
        self.pricer = Pricer()

    def price(self, description: str) -> float:
        self.log("Specialist Agent is calling remote fine-tuned model")
        result = self.pricer.price.remote(description)
        self.log(f"Specialist Agent completed - predicting ${result:.2f}")
        return result
