"""Rewrites a product description into the compact format the pricing models were trained on.
Any OpenAI-compatible endpoint works, for example a local Ollama server (set PREPROCESSOR_BASE_URL
and PREPROCESSOR_MODEL=llama3.2)."""

from .config import Settings, get_settings, openai_client

SYSTEM_PROMPT = """Create a concise description of a product. Respond only in this format. Do not include part numbers.
Title: Rewritten short precise title
Category: eg Electronics
Brand: Brand name
Description: 1 sentence description
Details: 1 sentence on features"""


class Preprocessor:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.model_name = self.settings.preprocessor_model
        self.client = openai_client(self.settings, self.settings.preprocessor_base_url)
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def messages_for(self, text: str) -> list[dict]:
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]

    def preprocess(self, text: str) -> str:
        response = self.client.chat.completions.create(model=self.model_name, messages=self.messages_for(text))
        if response.usage:
            self.total_input_tokens += response.usage.prompt_tokens
            self.total_output_tokens += response.usage.completion_tokens
        return response.choices[0].message.content or text
