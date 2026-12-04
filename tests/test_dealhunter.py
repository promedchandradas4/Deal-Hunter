"""Offline tests with fake scanner / pricers / critic / messenger."""

from types import SimpleNamespace as NS

import pytest
import requests

from dealhunter.config import Settings
from dealhunter.critic_agent import Verdict
from dealhunter.deals import Deal, DealSelection, extract, is_web_url
from dealhunter.ensemble_agent import EnsembleAgent, Estimate
from dealhunter.frontier_agent import FrontierAgent
from dealhunter.memory import DealMemory
from dealhunter.messaging_agent import MessagingAgent
from dealhunter.planning_agent import PlanningAgent


class Fixed:
    def __init__(self, value, fail=False):
        self.value, self.fail = value, fail

    def price(self, text):
        if self.fail:
            raise RuntimeError("down")
        return self.value


class FakeScanner:
    def __init__(self, deals):
        self.deals = deals
        self.memory_seen = None

    def scan(self, memory):
        self.memory_seen = memory
        return DealSelection(deals=[d for d in self.deals if d.url not in memory])


class FakeEnsemble:
    def __init__(self, prices):
        self.prices = prices

    def price(self, description):
        return Estimate(self.prices[description], {"frontier": self.prices[description]}, 0.9)


class FakeCritic:
    def __init__(self, verdicts):
        self.verdicts = verdicts

    def review(self, deal, estimate, members):
        return self.verdicts[deal.url]


class FakeMessenger:
    def __init__(self):
        self.sent = []

    def notify(self, description, price, estimate, url):
        self.sent.append(url)
        return f"ALERT {url}"


def deal(name, price):
    return Deal(product_description=name, price=price, url=f"https://deals.example/{name}")


@pytest.fixture
def settings(tmp_path):
    return Settings(DEALS_DB=tmp_path / "d.sqlite", DEAL_THRESHOLD=50, MIN_CONFIDENCE=0.5, OPENAI_API_KEY="x")


def make_planner(settings, deals, prices, verdicts, **kw):
    messenger = FakeMessenger()
    planner = PlanningAgent(settings, scanner=FakeScanner(deals), ensemble=FakeEnsemble(prices),
                            critic=FakeCritic(verdicts), messenger=messenger, memory=DealMemory(settings.db_path), **kw)
    return planner, messenger


GOOD = Verdict(is_genuine=True, confidence=0.8, red_flags=[], reason="Looks right")
BAD = Verdict(is_genuine=False, confidence=0.9, red_flags=["accessory not full product"], reason="It's a case")


def test_ensemble_weights_failures_and_confidence(settings):
    e = EnsembleAgent(settings=settings, members={"a": Fixed(100), "b": Fixed(200), "c": Fixed(0, fail=True)},
                      weights={"a": 0.75, "b": 0.25, "c": 1})
    est = e.price("thing")
    assert est.estimate == 125.0  # c failed and was dropped; weights renormalised
    assert set(est.members) == {"a", "b"} and 0 < est.confidence < 1
    agree = EnsembleAgent(settings=settings, members={"a": Fixed(100), "b": Fixed(101)}).price("x")
    assert agree.confidence > est.confidence
    with pytest.raises(RuntimeError):
        EnsembleAgent(settings=settings, members={"a": Fixed(1, fail=True)}).price("x")


def test_planner_routes_deals(settings):
    deals = [deal("tv", 300), deal("case", 20), deal("cable", 10)]
    prices = {"tv": 600, "case": 150, "cable": 15}
    verdicts = {deals[0].url: GOOD, deals[1].url: BAD}
    planner, messenger = make_planner(settings, deals, prices, verdicts)
    summary = planner.plan()
    assert summary.scanned == 3 and summary.queued == 1 and summary.flagged == 1 and summary.alerted == 0
    statuses = {o["url"].rsplit("/", 1)[1]: o["status"] for o in planner.memory.list()}
    assert statuses == {"tv": "pending_review", "case": "flagged", "cable": "below_threshold"}
    assert messenger.sent == []  # nothing goes out without a human
    tv = next(o for o in planner.memory.list() if o["url"].endswith("tv"))
    assert tv["discount"] == 300 and tv["confidence"] == 0.8 and tv["score"] == 240


def test_seen_deals_are_not_rescanned(settings):
    deals = [deal("tv", 300)]
    planner, _ = make_planner(settings, deals, {"tv": 600}, {deals[0].url: GOOD})
    planner.plan()
    second = planner.plan()
    assert second.scanned == 0
    assert deals[0].url in planner.scanner.memory_seen


def test_human_approve_sends_alert_and_reject_does_not(settings):
    deals = [deal("tv", 300), deal("laptop", 400)]
    prices = {"tv": 600, "laptop": 800}
    planner, messenger = make_planner(settings, deals, prices, {d.url: GOOD for d in deals})
    planner.plan()
    pending = planner.memory.list(("pending_review",))
    tv = next(o for o in pending if o["url"].endswith("tv"))
    laptop = next(o for o in pending if o["url"].endswith("laptop"))
    assert planner.approve(tv["id"], "great price").startswith("ALERT")
    planner.reject(laptop["id"], "already have one")
    assert messenger.sent == [tv["url"]]
    assert planner.memory.get(tv["id"])["status"] == "alerted"
    assert planner.memory.get(laptop["id"])["status"] == "rejected"
    with pytest.raises(ValueError):
        planner.approve(tv["id"])  # no double alerts


def test_flagged_deal_can_be_overridden_by_human(settings):
    deals = [deal("case", 20)]
    planner, messenger = make_planner(settings, deals, {"case": 150}, {deals[0].url: BAD})
    planner.plan()
    flagged = planner.memory.list(("flagged",))[0]
    planner.approve(flagged["id"], "it's actually the full bundle")
    assert messenger.sent == [flagged["url"]]


def test_auto_alert_only_for_very_strong_deals(settings):
    settings.auto_alert = True
    settings.auto_alert_min_discount = 200
    deals = [deal("tv", 300), deal("mouse", 20)]
    planner, messenger = make_planner(settings, deals, {"tv": 900, "mouse": 90}, {d.url: GOOD for d in deals})
    summary = planner.plan()
    assert summary.alerted == 1 and messenger.sent == [deals[0].url]
    assert planner.memory.list(("pending_review",))[0]["url"] == deals[1].url


def test_low_confidence_goes_to_flagged(settings):
    weak = Verdict(is_genuine=True, confidence=0.3, red_flags=[], reason="unsure")
    deals = [deal("tv", 300)]
    planner, _ = make_planner(settings, deals, {"tv": 600}, {deals[0].url: weak})
    planner.plan()
    o = planner.memory.list()[0]
    assert o["status"] == "flagged" and "low confidence" in o["red_flags"]


def test_frontier_zero_shot_without_vector_store(settings):
    agent = FrontierAgent(collection=None, settings=settings)
    assert not agent.uses_rag
    msgs = agent.messages_for("A 55 inch TV", [], [])
    assert "similar" not in msgs[0]["content"]
    agent.client = NS(chat=NS(completions=NS(create=lambda **kw: NS(choices=[NS(message=NS(content="$349.99"))]))))
    assert agent.price("A 55 inch TV") == 349.99
    assert FrontierAgent.get_price("about $1,299.00") == 1299.0


def test_extract_cleans_rss_html():
    html = '<div class="snippet summary">Great <b>TV</b> deal</div><p>other</p>'
    assert extract(html) == "Great TV deal"


class BrokenCritic:
    def review(self, deal, estimate, members):
        raise RuntimeError("model down")


def test_unreviewed_deal_is_flagged_not_marked_genuine(settings):
    deals = [deal("tv", 300)]
    planner = PlanningAgent(settings, scanner=FakeScanner(deals), ensemble=FakeEnsemble({"tv": 600}),
                            critic=BrokenCritic(), messenger=FakeMessenger(), memory=DealMemory(settings.db_path))
    planner.plan()
    o = planner.memory.list()[0]
    assert o["status"] == "flagged" and "critic unavailable" in o["red_flags"] and not o["critic_genuine"]


def test_best_discount_tracks_the_largest(settings):
    deals = [deal("a", 100), deal("b", 100)]
    planner, _ = make_planner(settings, deals, {"a": 400, "b": 250}, {d.url: GOOD for d in deals})
    assert planner.plan().best_discount == 300


def test_ensemble_with_all_zero_weights_falls_back_to_average(settings):
    e = EnsembleAgent(settings=settings, members={"a": Fixed(100), "b": Fixed(200)}, weights={"a": 0, "b": 0})
    assert e.price("x").estimate == 150.0


def test_memory_rejects_unknown_columns_and_duplicate_urls(settings):
    memory = DealMemory(settings.db_path)
    with pytest.raises(ValueError):
        memory.add(url="https://deals.example/x", evil="1); DROP TABLE opportunities; --")
    first = memory.add(url="https://deals.example/x", description="d", status="pending_review", score=1.0)
    assert first is not None
    assert memory.add(url="https://deals.example/x", description="again", status="pending_review") is None


def test_memory_connections_are_closed(settings):
    import sqlite3

    memory = DealMemory(settings.db_path)
    seen = []
    real_connect = sqlite3.connect

    class Tracked(sqlite3.Connection):
        def close(self):
            seen.append("closed")
            super().close()

    memory_connect = lambda *a, **kw: real_connect(*a, factory=Tracked, **kw)  # noqa: E731
    sqlite3.connect = memory_connect
    try:
        memory.list()
        memory.seen_urls()
    finally:
        sqlite3.connect = real_connect
    assert seen == ["closed", "closed"]


def test_only_web_links_are_accepted():
    assert is_web_url("https://shop.example/item") and is_web_url("http://shop.example/item")
    assert not any(is_web_url(u) for u in ("javascript:alert(1)", "file:///etc/passwd", "data:text/html,hi", ""))


def test_pushover_failure_is_raised_and_unconfigured_is_quiet(settings, monkeypatch):
    messenger = MessagingAgent.__new__(MessagingAgent)
    messenger.settings = settings
    assert messenger.push("hello") is False  # no credentials: logged, not an error

    settings.pushover_user, settings.pushover_token = "u" * 30, "t" * 30

    def fail(*args, **kwargs):
        return NS(raise_for_status=lambda: (_ for _ in ()).throw(requests.HTTPError("400")))

    monkeypatch.setattr(requests, "post", fail)
    with pytest.raises(requests.HTTPError):
        messenger.push("hello", "https://deals.example/tv")


def test_alert_text_is_only_truncated_when_long(settings):
    messenger = MessagingAgent.__new__(MessagingAgent)
    messenger.settings = settings
    messenger.log = lambda message: None
    messenger.craft_message = lambda *args: "Short and sweet"
    assert messenger.notify("tv", 300, 600, "https://deals.example/tv") == "Short and sweet https://deals.example/tv"
    messenger.craft_message = lambda *args: "x" * 500
    assert messenger.notify("tv", 300, 600, "https://deals.example/tv").startswith("x" * 200 + "... https://")
