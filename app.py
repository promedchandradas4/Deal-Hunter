"""Deal Hunter web server.

    /          public landing page
    /app/      the dashboard (behind a login when APP_USERNAME and APP_PASSWORD are set)
    /healthz   liveness probe for load balancers and container platforms

Run it with `python app.py`. In production it sits behind an AWS load balancer that terminates HTTPS.
"""

import logging
from pathlib import Path

import gradio as gr
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import MutableHeaders

from dashboard import ui
from dealhunter.config import get_settings
from ui_theme import CSS, THEME

log = logging.getLogger("deal-hunter")
settings = get_settings()

LANDING_DIR = Path(__file__).resolve().parent / "landing"

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "SAMEORIGIN",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
HSTS = "max-age=31536000; includeSubDomains"

# The landing page is plain HTML with no inline code, so it can run under a strict policy.
# (The Gradio dashboard needs inline scripts and styles, so this only applies to "/".)
LANDING_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self' https://d-hunter.duckdns.org; "
    "base-uri 'self'; form-action 'self'; frame-ancestors 'self'"
)


class SecurityHeaders:
    """Adds the baseline security headers to every response, and HSTS when the request came in over HTTPS."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers.setdefault(name, value)
                if scope.get("scheme") == "https":
                    headers.setdefault("Strict-Transport-Security", HSTS)
            await send(message)

        await self.app(scope, receive, send_with_headers)


class CachedStaticFiles(StaticFiles):
    """Static files the browser may keep for an hour (the dashboard's own assets manage their caching)."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=3600"
        return response


app = FastAPI(title="Deal Hunter", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1024)  # event streams are excluded automatically
app.add_middleware(SecurityHeaders)


@app.api_route("/healthz", methods=["GET", "HEAD"], include_in_schema=False)
def healthz():
    return JSONResponse({"status": "ok"}, headers={"Cache-Control": "no-store"})


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def landing():
    return FileResponse(
        LANDING_DIR / "index.html",
        headers={"Content-Security-Policy": LANDING_CSP, "Cache-Control": "no-cache"},
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(LANDING_DIR / "assets" / "favicon.svg", media_type="image/svg+xml")


app.mount("/static", CachedStaticFiles(directory=LANDING_DIR / "assets"), name="static")

app = gr.mount_gradio_app(
    app,
    ui,
    path="/app",
    theme=THEME,
    css=CSS,
    auth=(settings.app_username, settings.app_password) if settings.auth_enabled else None,
    footer_links=[],
    show_error=False,
    ssr_mode=False,
)


if __name__ == "__main__":
    if not settings.auth_enabled:
        log.warning("APP_USERNAME / APP_PASSWORD are not set: the dashboard is open to anyone who can reach it.")
    # proxy_headers makes the app see https when the load balancer forwards X-Forwarded-Proto
    uvicorn.run(app, host="0.0.0.0", port=settings.port, proxy_headers=True, forwarded_allow_ips="*")
