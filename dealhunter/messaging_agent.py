"""Writes a short alert for an approved deal and sends it through Pushover.
Without Pushover credentials the alert is only logged, never an error."""

import requests

from .agent import Agent
from .config import Settings, get_settings, openai_client
from .deals import Opportunity, is_web_url

PUSHOVER_URL = "https://api.pushover.net/1/messages.json"
MAX_TEXT = 200


class MessagingAgent(Agent):
    name = "Messaging Agent"
    color = Agent.WHITE

    def __init__(self, settings: Settings | None = None):
        self.log("Messaging Agent is initializing")
        self.settings = settings or get_settings()
        self.client = openai_client(self.settings)
        self.log("Messaging Agent is ready")

    def push(self, text: str, url: str = "") -> bool:
        """Send a push notification. Returns False when Pushover isn't configured and raises if it rejects us."""
        if not (self.settings.pushover_user and self.settings.pushover_token):
            self.log(f"(Pushover not configured) Alert: {text} {url}".strip())
            return False
        self.log("Messaging Agent is sending a push notification")
        payload = {
            "user": self.settings.pushover_user,
            "token": self.settings.pushover_token,
            "message": text,
            "sound": "cashregister",
        }
        if is_web_url(url):
            payload.update(url=url, url_title="Open the deal")
        response = requests.post(PUSHOVER_URL, data=payload, timeout=10)
        response.raise_for_status()
        return True

    def craft_message(self, description: str, deal_price: float, estimated_true_value: float) -> str:
        user_prompt = (
            "Please summarize this great deal in 2-3 sentences to be sent as an exciting push notification "
            "alerting the user about this deal.\n"
            f"Item Description: {description}\nOffered Price: {deal_price}\nEstimated true value: {estimated_true_value}"
            "\n\nRespond only with the 2-3 sentence message which will be used to alert & excite the user about this deal"
        )
        response = self.client.chat.completions.create(
            model=self.settings.message_model, messages=[{"role": "user", "content": user_prompt}]
        )
        return response.choices[0].message.content or ""

    def alert(self, opportunity: Opportunity) -> str:
        """Plain alert without an LLM call."""
        deal = opportunity.deal
        text = (f"Deal Alert! Price=${deal.price:.2f}, Estimate=${opportunity.estimate:.2f}, "
                f"Discount=${opportunity.discount:.2f} : {deal.product_description[:60]}...")
        self.push(text, deal.url)
        return f"{text} {deal.url}"

    def notify(self, description: str, deal_price: float, estimated_true_value: float, url: str) -> str:
        self.log("Messaging Agent is crafting the message")
        try:
            text = self.craft_message(description, deal_price, estimated_true_value)
        except Exception as error:
            self.log(f"Message model failed ({error}); using a plain message")
            text = f"Deal: {description[:120]} for ${deal_price:.0f} (worth ~${estimated_true_value:.0f})"
        if len(text) > MAX_TEXT:
            text = text[:MAX_TEXT].rstrip() + "..."
        self.push(text, url)
        self.log("Messaging Agent has completed")
        return f"{text} {url}"
