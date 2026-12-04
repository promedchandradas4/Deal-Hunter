"""A critic that sanity-checks each promising deal before a human sees it.
Catches the classic false positives of price-gap deal finders: the deal is for an accessory or a part
while the estimate is for the full product, refurbished/used items, prices that need a subscription or
mail-in rebate, multi-packs, or estimates that are simply implausible."""

from __future__ import annotations

from pydantic import BaseModel, Field

from .agent import Agent
from .config import Settings, get_settings, openai_client
from .deals import Deal


class Verdict(BaseModel):
    is_genuine: bool = Field(description="True if this looks like a real bargain on the described product")
    confidence: float = Field(description="0 to 1: how confident you are in the verdict")
    red_flags: list[str] = Field(default_factory=list, description="Short labels for any problems")
    reason: str = Field(description="One or two sentences explaining the verdict")


PROMPT = """You are a sceptical deal analyst. A pricing model thinks this deal is underpriced.
Decide whether it's a genuine bargain.

Deal description: {description}
Offered price: ${price:.2f}
Model's estimate of true value: ${estimate:.2f} (individual models: {members})
URL: {url}

Red flags to look for: accessory or part priced as if it were the full product; refurbished/used/open-box;
subscription, membership or rebate needed for the price; multi-pack vs single unit; estimate implausible
for this product; description too vague to judge.

Respond ONLY with JSON: {{"is_genuine": bool, "confidence": 0-1, "red_flags": [..], "reason": "..."}}"""


class CriticAgent(Agent):
    name = "Critic Agent"
    color = Agent.RED

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.client = openai_client(self.settings)
        self.log("Critic Agent is ready")

    def review(self, deal: Deal, estimate: float, members: dict) -> Verdict:
        prompt = PROMPT.format(description=deal.product_description, price=deal.price, estimate=estimate,
                               members={k: round(v) for k, v in members.items()}, url=deal.url)
        response = self.client.chat.completions.create(
            model=self.settings.critic_model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("The critic model returned an empty reply")
        verdict = Verdict.model_validate_json(content)
        self.log(f"Critic Agent: genuine={verdict.is_genuine} ({verdict.confidence:.2f}) {verdict.red_flags}")
        return verdict
