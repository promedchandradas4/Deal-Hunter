"""Frontier model + RAG pricer. It finds the 5 most similar products with known prices in the
Chroma vector store and asks a frontier model to estimate the price with them as context.
Without a vector store it still works, zero-shot."""

import re

from .agent import Agent
from .config import Settings, get_settings, openai_client


class FrontierAgent(Agent):
    name = "Frontier Agent"
    color = Agent.BLUE

    def __init__(self, collection=None, settings: Settings | None = None):
        self.log("Initializing Frontier Agent")
        self.settings = settings or get_settings()
        self.client = openai_client(self.settings)
        self.MODEL = self.settings.frontier_model
        self.collection = collection
        self.model = None
        if collection is not None and collection.count() > 0:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.settings.encoder_model)
            self.log(f"Frontier Agent is using RAG over {collection.count():,} products")
        else:
            self.log("Frontier Agent has no vector store - pricing zero-shot (run `python -m dealhunter.vectorstore`)")
        self.log("Frontier Agent is ready")

    @property
    def uses_rag(self) -> bool:
        return self.model is not None

    def make_context(self, similars: list[str], prices: list[float]) -> str:
        message = "To provide some context, here are some other items that might be similar to the item you need to estimate.\n\n"
        for similar, price in zip(similars, prices):
            message += f"Potentially related product:\n{similar}\nPrice is ${price:.2f}\n\n"
        return message

    def messages_for(self, description: str, similars: list[str], prices: list[float]) -> list[dict[str, str]]:
        message = f"Estimate the price of this product. Respond with the price, no explanation\n\n{description}\n\n"
        if similars:
            message += self.make_context(similars, prices)
        return [{"role": "user", "content": message}]

    def find_similars(self, description: str):
        """Return items similar to the given one, with their prices, from the Chroma datastore"""
        if not self.uses_rag:
            return [], []
        self.log("Frontier Agent is performing a RAG search of the Chroma datastore to find 5 similar products")
        vector = self.model.encode([description])
        results = self.collection.query(query_embeddings=vector.astype(float).tolist(), n_results=5)
        documents = results["documents"][0][:]
        prices = [m["price"] for m in results["metadatas"][0][:]]
        return documents, prices

    @staticmethod
    def get_price(text: str) -> float:
        """Pluck the first number out of a model reply such as "$1,299.00"."""
        match = re.search(r"\d*\.\d+|\d+", text.replace("$", "").replace(",", ""))
        return float(match.group()) if match else 0.0

    def price(self, description: str) -> float:
        documents, prices = self.find_similars(description)
        self.log(f"Frontier Agent is calling {self.MODEL} with {len(documents)} similar products as context")
        response = self.client.chat.completions.create(
            model=self.MODEL, messages=self.messages_for(description, documents, prices), seed=42
        )
        result = self.get_price(response.choices[0].message.content or "")
        self.log(f"Frontier Agent completed - predicting ${result:.2f}")
        return result
