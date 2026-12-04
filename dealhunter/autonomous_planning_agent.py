"""Autonomous planning agent: an LLM decides which tools to call.
Its final tool puts the deal into the same human review queue as the regular planner,
so nothing is ever sent to a phone without a person approving it."""

import json

from .agent import Agent
from .config import Settings, get_settings, openai_client
from .deals import Deal, Opportunity
from .ensemble_agent import EnsembleAgent
from .memory import DealMemory
from .scanner_agent import ScannerAgent

MAX_TURNS = 10  # hard stop so a confused model can't loop (and bill) forever


class AutonomousPlanningAgent(Agent):
    name = "Autonomous Planning Agent"
    color = Agent.GREEN

    def __init__(self, collection=None, settings: Settings | None = None, scanner=None, ensemble=None,
                 memory: DealMemory | None = None):
        self.log("Autonomous Planning Agent is initializing")
        self.settings = settings or get_settings()
        self.MODEL = self.settings.scanner_model
        self.scanner = scanner or ScannerAgent(self.settings)
        self.ensemble = ensemble or EnsembleAgent(collection, self.settings)
        self.memory_store = memory or DealMemory(self.settings.db_path)
        self.openai = openai_client(self.settings)
        self.memory = None
        self.opportunity = None
        self.log("Autonomous Planning Agent is ready")

    def scan_the_internet_for_bargains(self) -> str:
        self.log("Autonomous Planning agent is calling scanner")
        results = self.scanner.scan(memory=self.memory)
        return results.model_dump_json() if results else "No deals found"

    def estimate_true_value(self, description: str) -> str:
        self.log("Autonomous Planning agent is estimating value via Ensemble Agent")
        estimate = self.ensemble.price(description)
        return f"The estimated true value of {description} is {estimate.estimate} (confidence {estimate.confidence})"

    def notify_user_of_deal(self, description: str, deal_price: float, estimated_true_value: float, url: str) -> str:
        if self.opportunity:
            self.log("Autonomous Planning agent is trying to propose a 2nd deal; ignoring")
        else:
            self.log("Autonomous Planning agent is proposing a deal for human review")
            deal = Deal(product_description=description, price=deal_price, url=url)
            discount = estimated_true_value - deal_price
            self.opportunity = Opportunity(deal=deal, estimate=estimated_true_value, discount=discount)
            self.memory_store.add(url=url, description=description, price=deal_price, estimate=estimated_true_value,
                                  discount=round(discount, 2), confidence=0.6, score=round(discount * 0.6, 2),
                                  critic_reason="Proposed by the autonomous planner", status="pending_review")
        return "Deal queued for human review ok"

    scan_function = {
        "name": "scan_the_internet_for_bargains",
        "description": "Returns top bargains scraped from the internet along with the price each item is being offered for",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    }

    estimate_function = {
        "name": "estimate_true_value",
        "description": "Given the description of an item, estimate how much it is actually worth",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "The description of the item to be estimated",
                },
            },
            "required": ["description"],
            "additionalProperties": False,
        },
    }

    notify_function = {
        "name": "notify_user_of_deal",
        "description": "Propose the single most compelling deal to the user (it goes to their review queue); only call this one time",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "The description of the item itself scraped from the internet",
                },
                "deal_price": {
                    "type": "number",
                    "description": "The price offered by this deal scraped from the internet",
                },
                "estimated_true_value": {
                    "type": "number",
                    "description": "The estimated actual value that this is worth",
                },
                "url": {
                    "type": "string",
                    "description": "The URL of this deal as scraped from the internet",
                },
            },
            "required": ["description", "deal_price", "estimated_true_value", "url"],
            "additionalProperties": False,
        },
    }

    def get_tools(self):
        return [
            {"type": "function", "function": self.scan_function},
            {"type": "function", "function": self.estimate_function},
            {"type": "function", "function": self.notify_function},
        ]

    def handle_tool_call(self, message):
        mapping = {
            "scan_the_internet_for_bargains": self.scan_the_internet_for_bargains,
            "estimate_true_value": self.estimate_true_value,
            "notify_user_of_deal": self.notify_user_of_deal,
        }
        results = []
        for tool_call in message.tool_calls:
            tool = mapping.get(tool_call.function.name)
            try:
                result = tool(**json.loads(tool_call.function.arguments)) if tool else "Unknown tool"
            except Exception as error:  # report the failure to the model instead of crashing the run
                self.log(f"Tool {tool_call.function.name} failed: {error}")
                result = f"Tool failed: {error}"
            results.append({"role": "tool", "content": str(result), "tool_call_id": tool_call.id})
        return results

    system_message = "You find great deals on bargain products using your tools, and notify the user of the best bargain."
    user_message = """
    First, use your tool to scan the internet for bargain deals. Then for each deal, use your tool to estimate its true value.
    Then pick the single most compelling deal where the price is much lower than the estimated true value, and use your tool to notify the user.
    Then just reply OK to indicate success.
    """

    def plan(self, memory: list[str] | None = None) -> Opportunity | None:
        """Let the model drive the tools. memory holds URLs that were surfaced before.
        Returns the proposed Opportunity, or None if the model found nothing."""
        self.log("Autonomous Planning Agent is kicking off a run")
        self.memory = memory or []
        self.opportunity = None
        messages = [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": self.user_message},
        ]
        reply = None
        for _ in range(MAX_TURNS):
            response = self.openai.chat.completions.create(model=self.MODEL, messages=messages, tools=self.get_tools())
            choice = response.choices[0]
            if choice.finish_reason != "tool_calls":
                reply = choice.message.content
                break
            messages.append(choice.message)
            messages.extend(self.handle_tool_call(choice.message))
        else:
            self.log(f"Autonomous Planning Agent stopped after {MAX_TURNS} turns")
        self.log(f"Autonomous Planning Agent completed with: {reply}")
        return self.opportunity
