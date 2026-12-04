"""The web layer: landing page, health check, security headers and the helpers that sanitise output."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os

    os.environ["DEALS_DB"] = str(tmp_path_factory.mktemp("db") / "web.sqlite")
    from dealhunter.config import get_settings

    get_settings.cache_clear()
    import app as web

    return TestClient(web.app)


def test_health_check(client):
    response = client.get("/healthz")
    assert response.status_code == 200 and response.json() == {"status": "ok"}


def test_landing_page_is_served_with_a_strict_csp(client):
    response = client.get("/")
    assert response.status_code == 200 and "Skip to content" in response.text
    assert "script-src 'self'" in response.headers["content-security-policy"]
    assert "connect-src 'self' https://d-hunter.duckdns.org" in response.headers["content-security-policy"]
    assert client.get("/static/styles.css").status_code == 200


def test_security_headers_and_hsts_only_over_https(client):
    plain = client.get("/healthz")
    assert plain.headers["x-content-type-options"] == "nosniff"
    assert plain.headers["x-frame-options"] == "SAMEORIGIN"
    assert "strict-transport-security" not in plain.headers
    secure = TestClient(client.app, base_url="https://testserver").get("/healthz")
    assert "max-age=" in secure.headers["strict-transport-security"]


def test_api_docs_are_not_exposed(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_dashboard_is_mounted(client):
    assert client.get("/app/", follow_redirects=True).status_code == 200


def test_markdown_helper_neutralises_untrusted_text():
    from dashboard import link, plain

    assert "<script>" not in plain("<script>alert(1)</script>")
    assert "\\[" in plain("[click](https://evil.example)")
    assert link("javascript:alert(1)") == "No valid link for this deal."
    assert link("https://shop.example/a(b)").endswith("a%28b%29)")


def test_secrets_never_reach_the_log_panel_or_error_messages():
    from dashboard import friendly_error, redact, settings

    settings.openai_api_key = "sk-test-1234567890abcdef"
    assert "1234567890" not in redact("Incorrect API key provided: sk-test-1234567890abcdef")
    assert "1234567890" not in redact("Incorrect API key: sk-proj-abcdefghijklmnop")
    assert "unexpected" not in friendly_error(KeyError("unexpected internal detail")).lower()


def test_landing_page_is_lean_and_links_to_real_targets(client):
    page = client.get("/").text
    assert 'href="/app/"' in page and 'href="/healthz"' in page
    assert page.count('class="btn btn--primary btn--sm nav__cta"') == 1  # one header button, not a desktop and a mobile copy
    for removed in ('class="trust"', 'id="use-cases"', 'class="cta"', 'class="stats"'):
        assert removed not in page
    for anchor in ("#how", "#features", "#faq"):
        assert f'id="{anchor[1:]}"' in page


def test_responses_are_compressed_and_static_files_cached(client):
    css = client.get("/static/styles.css", headers={"Accept-Encoding": "gzip"})
    assert css.headers["content-encoding"] == "gzip"
    assert css.headers["cache-control"] == "public, max-age=3600"
