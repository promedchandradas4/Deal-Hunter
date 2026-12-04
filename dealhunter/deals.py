import logging
import time
from typing import Self
from urllib.parse import urlparse

import feedparser
import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from .config import DEFAULT_FEEDS

log = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; DealHunter/1.0)"}
REQUEST_TIMEOUT = 15


def is_web_url(url: str) -> bool:
    """True for plain http(s) links. Anything else (javascript:, file:, data:) is never followed or rendered."""
    return urlparse(url).scheme in ("http", "https")


def http_get(url: str) -> bytes:
    response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.content


def extract(html_snippet: str) -> str:
    """Pull the readable text out of a feed entry's HTML summary."""
    soup = BeautifulSoup(html_snippet, "html.parser")
    snippet = soup.find("div", class_="snippet summary")
    text = snippet.get_text(" ", strip=True) if snippet else html_snippet
    return text.replace("\n", " ").strip()


class ScrapedDeal:
    """A deal taken from an RSS feed, enriched with the text of its detail page."""

    def __init__(self, entry: dict):
        self.title = entry["title"]
        self.summary = extract(entry["summary"])
        self.url = entry["links"][0]["href"]
        if not is_web_url(self.url):
            raise ValueError(f"Unsupported deal link: {self.url!r}")

        page = BeautifulSoup(http_get(self.url), "html.parser")
        section = page.find("div", class_="content-section")
        content = section.get_text() if section else self.summary
        content = content.replace("\nmore", "").replace("\n", " ")
        self.details, _, self.features = content.partition("Features")
        self.truncate()

    def truncate(self):
        """Keep the prompt small: the model only needs the gist of each deal."""
        self.title = self.title[:100]
        self.details = self.details[:500]
        self.features = self.features[:500]

    def __repr__(self):
        return f"<{self.title}>"

    def describe(self) -> str:
        return f"Title: {self.title}\nDetails: {self.details.strip()}\nFeatures: {self.features.strip()}\nURL: {self.url}"

    @classmethod
    def fetch(cls, feed_urls: list[str] | None = None, per_feed: int = 10, skip_urls: set[str] | None = None) -> list[Self]:
        """Read the feeds. A broken feed or page is logged and skipped, never fatal.
        Deals whose URL is in skip_urls (already seen) are not downloaded again."""
        deals = []
        skip_urls = skip_urls or set()
        for feed_url in feed_urls or DEFAULT_FEEDS:
            try:
                feed = feedparser.parse(http_get(feed_url))
            except Exception as error:
                log.warning("Feed failed %s: %s", feed_url, error)
                continue
            for entry in feed.entries[:per_feed]:
                try:
                    if entry["links"][0]["href"] in skip_urls:
                        continue
                    deals.append(cls(entry))
                except Exception as error:
                    log.warning("Skipping a deal from %s: %s", feed_url, error)
                time.sleep(0.05)
        return deals


class Deal(BaseModel):
    """A deal with a clean product description and the price actually being asked."""

    product_description: str = Field(
        description="Your clearly expressed summary of the product in 3-4 sentences. Details of the item are much more important than why it's a good deal. Avoid mentioning discounts and coupons; focus on the item itself. There should be a short paragraph of text for each item you choose."
    )
    price: float = Field(
        description="The actual price of this product, as advertised in the deal. Be sure to give the actual price; for example, if a deal is described as $100 off the usual $300 price, you should respond with $200"
    )
    url: str = Field(description="The URL of the deal, as provided in the input")


class DealSelection(BaseModel):
    deals: list[Deal] = Field(
        description="Your selection of the 5 deals that have the most detailed, high quality description and the most clear price. You should be confident that the price reflects the deal, that it is a good deal, with a clear description"
    )


class Opportunity(BaseModel):
    """A deal we think is worth more than its asking price."""

    deal: Deal
    estimate: float
    discount: float
