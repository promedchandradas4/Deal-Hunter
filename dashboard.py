"""The Deal Hunter dashboard: hunt for deals, review the queue, price any product."""

import collections
import html
import logging
import re
import threading
import time

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from dealhunter.config import get_settings
from dealhunter.deals import is_web_url
from dealhunter.memory import REVIEW_STATUSES, DealMemory
from ui_theme import empty_state, header, status

settings = get_settings()
memory = DealMemory(settings.db_path)

MIN_DESCRIPTION = 10
MAX_DESCRIPTION = 2000
MAX_NOTE = 500

# ------------------------------------------------------------------ live log panel

LOG_LINES: collections.deque = collections.deque(maxlen=200)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def redact(text: str) -> str:
    """Keep credentials out of anything that reaches the browser."""
    for secret in (settings.openai_api_key, settings.pushover_token, settings.pushover_user, settings.app_password):
        if len(secret) >= 6:
            text = text.replace(secret, "***")
    return re.sub(r"sk-[\w*-]{8,}", "sk-***", text)


class ListHandler(logging.Handler):
    def emit(self, record):
        LOG_LINES.append(f"[{time.strftime('%H:%M:%S')}] {redact(ANSI.sub('', record.getMessage()))}")


logging.basicConfig(level=logging.INFO)
logging.getLogger().addHandler(ListHandler())
for noisy in ("httpx", "chromadb", "openai", "sentence_transformers", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

log = logging.getLogger(__name__)


def log_html() -> str:
    lines = "<br>".join(html.escape(line) for line in list(LOG_LINES)[-30:])
    return f'<div class="log-panel" role="log" aria-live="off" tabindex="0">{lines or "Agents are idle."}</div>'


# ------------------------------------------------------------------ helpers

FRIENDLY_ERRORS = {
    "AuthenticationError": "The AI provider rejected the API key. Check OPENAI_API_KEY in your .env file.",
    "PermissionDeniedError": "The AI provider denied access for this key or model.",
    "RateLimitError": "The AI provider is rate limiting requests. Wait a minute and try again.",
    "APIConnectionError": "Could not reach the AI provider. Check the network connection.",
    "APITimeoutError": "The AI provider took too long to answer. Try again.",
}


def friendly_error(error: Exception) -> str:
    """A message that is safe to show: details go to the (redacted) log, not to the page."""
    log.warning("%s: %s", type(error).__name__, error)
    if type(error) in (ValueError, RuntimeError):  # raised by our own code with readable messages
        return redact(str(error))[:300]
    return FRIENDLY_ERRORS.get(type(error).__name__, "Something went wrong. Open Agent activity for details.")


def plain(text: str) -> str:
    """Make untrusted text (scraped or model-written) safe to drop into Markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+!|~])", r"\\\1", html.escape(text or "", quote=False))


def link(url: str) -> str:
    if not is_web_url(url):
        return "No valid link for this deal."
    return f"[Open the deal]({url.replace('(', '%28').replace(')', '%29').replace(' ', '%20')})"


# ------------------------------------------------------------------ the agent system (built on first use)

_planner = None
_planner_lock = threading.Lock()


def planner():
    global _planner
    with _planner_lock:
        if _planner is None:
            from dealhunter.planning_agent import PlanningAgent
            from dealhunter.vectorstore import get_collection

            _planner = PlanningAgent(settings, memory=memory, collection=get_collection(settings))
        return _planner


def pricers_html() -> str:
    from dealhunter.vectorstore import get_collection

    try:
        collection = get_collection(settings)
        products = collection.count() if collection is not None else 0
    except Exception as error:
        log.warning("Vector store unavailable: %s", error)
        products = 0
    chips = [
        (f"Frontier: {settings.frontier_model}" + (f" with RAG over {products:,} products" if products else " (zero-shot)"), True),
        ("Fine-tuned specialist on Modal" if settings.use_specialist else "Specialist: off", settings.use_specialist),
        ("Neural network" if settings.nn_weights.exists() else "Neural network: no weights", settings.nn_weights.exists()),
        ("Test mode: sample deals" if settings.test_mode else f"{len(settings.feeds)} RSS feeds", True),
    ]
    items = "".join(f'<li class="chip{" chip--on" if on else ""}">{html.escape(text)}</li>' for text, on in chips)
    return f'<ul class="chips" aria-label="Active pricing models and sources">{items}</ul>'


# ------------------------------------------------------------------ views

REVIEW_COLUMNS = ["ID", "Status", "Score", "Price $", "Value $", "Discount $", "Conf. %", "Deal", "Red flags"]
ALL_COLUMNS = ["ID", "Found", "Status", "Price $", "Value $", "Discount $", "Conf. %", "Description", "URL"]

EMPTY_REVIEW = empty_state(
    "Nothing is waiting for review",
    "Run a hunt to scan the deal feeds. Deals that beat your discount threshold land here for your decision.",
)
EMPTY_ALL = empty_state("No deals yet", "Every deal the agents look at is remembered here, including the ones they ignore.")


def review_view():
    rows = memory.list(REVIEW_STATUSES)
    frame = pd.DataFrame(
        [[o["id"], o["status"].replace("_", " "), o["score"], o["price"], o["estimate"], o["discount"],
          round((o["confidence"] or 0) * 100), o["description"][:90], ", ".join(o["red_flags"])] for o in rows],
        columns=REVIEW_COLUMNS,
    )
    choices = [
        (f"#{o['id']} {'(flagged) ' if o['status'] == 'flagged' else ''}${o['discount']:,.0f} off - {o['description'][:50]}", o["id"])
        for o in rows
    ]
    return (
        gr.update(value=frame, visible=bool(rows)),
        gr.update(choices=choices, value=choices[0][1] if choices else None),
        gr.update(visible=not rows),
    )


def all_view():
    rows = memory.list(limit=300)
    frame = pd.DataFrame(
        [[o["id"], o["created_at"], o["status"].replace("_", " "), o["price"], o["estimate"], o["discount"],
          round((o["confidence"] or 0) * 100), o["description"], o["url"]] for o in rows],
        columns=ALL_COLUMNS,
    )
    return gr.update(value=frame, visible=bool(rows)), gr.update(visible=not rows)


def refresh():
    return (*review_view(), *all_view())


def detail(opportunity_id):
    if not opportunity_id:
        return "Select a deal to see how it was priced and what the critic thought."
    o = memory.get(int(opportunity_id))
    if o is None:
        return "That deal no longer exists. Refresh the list."
    models = "\n".join(f"- {plain(name)}: **${value:,.2f}**" for name, value in o["members"].items()) or "- none recorded"
    verdict = "Looks genuine" if o["critic_genuine"] else "Doubtful"
    flags = plain(", ".join(o["red_flags"])) or "none"
    return (
        f"### Deal #{o['id']}\n\n{plain(o['description'])}\n\n"
        f"| Offered | Estimated value | Discount | Confidence | Score |\n|---|---|---|---|---|\n"
        f"| ${o['price']:,.2f} | ${o['estimate']:,.2f} | ${o['discount']:,.2f} | {o['confidence']:.0%} | {o['score']:,.0f} |\n\n"
        f"**Pricing models**\n{models}\n\n"
        f"**Critic:** {verdict}. Red flags: {flags}.\n\n> {plain(o['critic_reason'])}\n\n{link(o['url'])}"
    )


# ------------------------------------------------------------------ actions

_hunt_lock = threading.Lock()
_last_hunt = 0.0
NO_CHANGE = tuple(gr.update() for _ in range(6))


def hunt(progress=gr.Progress()):
    global _last_hunt
    if not _hunt_lock.acquire(blocking=False):
        return (status("warn", "A hunt is already running. The tables update when it finishes."), *refresh())
    try:
        _last_hunt = time.time()
        progress(0, desc="Scanning feeds and pricing deals")
        s = planner().plan()
        if s.scanned == 0:
            message = status("ok", "No new deals found. Everything in the feeds has been seen already.")
        else:
            best = f", best discount ${s.best_discount:,.0f}" if s.best_discount is not None else ""
            message = status(
                "ok",
                f"Scanned {s.scanned} deals: {s.queued} queued for review, {s.flagged} flagged, {s.alerted} auto-alerted{best}.",
            )
    except Exception as error:
        message = status("bad", friendly_error(error))
    finally:
        _hunt_lock.release()
    return (message, *refresh())


def maybe_auto_hunt(enabled, every_minutes, progress=gr.Progress()):
    interval = max(float(every_minutes or 60), 5) * 60
    if enabled and time.time() - _last_hunt >= interval:
        return hunt(progress)
    return NO_CHANGE


def decide(opportunity_id, note, approve):
    if not opportunity_id:
        gr.Warning("Pick a deal first.")
        return (status("warn", "Pick a deal from the list first."), note, *refresh())
    note = (note or "").strip()[:MAX_NOTE]
    try:
        if approve:
            text = planner().approve(int(opportunity_id), note)
            sent = bool(settings.pushover_user and settings.pushover_token)
            message = status("ok", ("Alert sent to your phone: " if sent else "Approved. Pushover is not configured, so the alert was only logged: ") + text)
        else:
            planner().reject(int(opportunity_id), note)
            message = status("ok", "Rejected. You will not see this deal again.")
        note = ""
    except Exception as error:
        message = status("bad", friendly_error(error))
    return (message, note, *refresh())


def price_check(description):
    description = (description or "").strip()
    if len(description) < MIN_DESCRIPTION:
        gr.Warning("Describe the product in a little more detail.")
        return status("warn", f"Describe the product in at least {MIN_DESCRIPTION} characters: brand, model and key specs work best.")
    if len(description) > MAX_DESCRIPTION:
        gr.Warning(f"Description shortened to {MAX_DESCRIPTION:,} characters.")
        description = description[:MAX_DESCRIPTION]
    try:
        estimate = planner().ensemble.price(description)
    except Exception as error:
        return status("bad", friendly_error(error))
    models = " &middot; ".join(f"{html.escape(name)} ${value:,.0f}" for name, value in estimate.members.items())
    return (
        f'<div class="estimate"><div class="value">${estimate.estimate:,.2f}</div>'
        f'<div class="meta">Confidence {estimate.confidence:.0%} &middot; {models}</div></div>'
    )


def message_figure(text: str) -> go.Figure:
    fig = go.Figure().add_annotation(text=text, showarrow=False, font=dict(size=14))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=0, b=0))
    return fig


def product_map():
    try:
        from dealhunter.vectorstore import plot_data

        data = plot_data(settings=settings)
    except ImportError:
        return message_figure("The map needs the ML extras: uv sync --extra ml")
    except Exception as error:
        log.warning("Product map failed: %s", error)
        return message_figure("The map could not be drawn. See Agent activity for details.")
    if data is None:
        return message_figure("Build the vector store first: python -m dealhunter.vectorstore")
    documents, vectors, colors = data
    fig = go.Figure(go.Scatter3d(
        x=vectors[:, 0], y=vectors[:, 1], z=vectors[:, 2], mode="markers",
        marker=dict(size=2, color=colors, opacity=0.7), text=[d[:80] for d in documents], hoverinfo="text",
    ))
    fig.update_layout(height=600, margin=dict(l=0, r=0, t=0, b=0))
    return fig


# ------------------------------------------------------------------ layout

with gr.Blocks(title="Deal Hunter dashboard", fill_width=True) as ui:
    gr.HTML(header(
        "Deal Hunter",
        "Agents scan deal feeds and price every product with an ensemble of models. A critic checks for traps, "
        "and you approve before any alert is sent.",
        ["Ensemble pricing", "Critic agent", "Human review"],
    ))
    gr.HTML(pricers_html)

    with gr.Tab("Review queue"):
        with gr.Row():
            hunt_btn = gr.Button("Hunt for deals now", variant="primary", scale=2)
            auto = gr.Checkbox(label="Auto-hunt", value=False, scale=1)
            every = gr.Number(label="Every (minutes)", value=60, minimum=5, maximum=1440, precision=0, scale=1)
        hunt_msg = gr.HTML()
        review_empty = gr.HTML(EMPTY_REVIEW)
        review_df = gr.Dataframe(
            interactive=False, wrap=True, visible=False, label="Waiting for your review (best first)",
            column_widths=["5%", "11%", "7%", "8%", "8%", "10%", "8%", "28%", "15%"],
        )
        with gr.Row():
            with gr.Column(scale=1):
                pick = gr.Dropdown(label="Deal", info="Choose a deal to inspect", choices=[])
                note = gr.Textbox(label="Note (optional)", max_lines=3, max_length=MAX_NOTE)
                with gr.Row():
                    approve_btn = gr.Button("Approve and alert me", variant="primary")
                    reject_btn = gr.Button("Reject", variant="stop")
                decision_msg = gr.HTML()
            with gr.Column(scale=2):
                deal_detail = gr.Markdown(detail(None))
        with gr.Accordion("Agent activity", open=False):
            logs = gr.HTML(log_html)

    with gr.Tab("Price check"):
        product = gr.Textbox(
            label="Describe any product", lines=3, max_length=MAX_DESCRIPTION,
            placeholder="e.g. Sony WH-1000XM5 wireless noise cancelling headphones, black",
        )
        check_btn = gr.Button("Estimate value", variant="primary")
        estimate_out = gr.HTML()

    with gr.Tab("All deals"):
        refresh_btn = gr.Button("Refresh")
        all_empty = gr.HTML(EMPTY_ALL)
        everything = gr.Dataframe(interactive=False, wrap=True, visible=False, label="Every deal seen, newest first")

    with gr.Tab("Product map"):
        gr.Markdown("Products in the RAG vector store, projected to 3D with t-SNE and coloured by category.")
        map_btn = gr.Button("Draw the map")
        map_plot = gr.Plot()

    tables = [review_df, pick, review_empty, everything, all_empty]
    hunt_outputs = [hunt_msg, *tables]
    timer = gr.Timer(60, active=False)

    ui.load(refresh, None, tables)
    hunt_btn.click(lambda: gr.update(value="Hunting...", interactive=False), None, hunt_btn, queue=False) \
        .then(hunt, None, hunt_outputs) \
        .then(lambda: gr.update(value="Hunt for deals now", interactive=True), None, hunt_btn, queue=False)
    auto.change(lambda on: gr.Timer(active=bool(on)), auto, timer)
    timer.tick(maybe_auto_hunt, [auto, every], hunt_outputs)
    gr.Timer(3).tick(log_html, None, logs, show_progress="hidden")
    pick.change(detail, pick, deal_detail)
    approve_btn.click(lambda i, n: decide(i, n, True), [pick, note], [decision_msg, note, *tables])
    reject_btn.click(lambda i, n: decide(i, n, False), [pick, note], [decision_msg, note, *tables])
    check_btn.click(price_check, product, estimate_out)
    refresh_btn.click(all_view, None, [everything, all_empty])
    map_btn.click(product_map, None, map_plot)
