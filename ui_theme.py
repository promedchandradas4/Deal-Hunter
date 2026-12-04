"""Look and feel of the dashboard: one theme, one header, one set of component styles.
The public landing page (landing/assets/styles.css) uses the same colour tokens."""

import html

import gradio as gr

ACCENT = "#4f46e5"
ACCENT_HOVER = "#4338ca"

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill="#f8fafc",
    block_background_fill="white",
    block_border_width="1px",
    block_border_color="#e2e8f0",
    block_shadow="none",
    block_label_background_fill="transparent",
    button_primary_background_fill=ACCENT,
    button_primary_background_fill_hover=ACCENT_HOVER,
    button_primary_text_color="white",
    button_secondary_background_fill="white",
    button_secondary_border_color="#cbd5e1",
    input_border_color="#cbd5e1",
    input_background_fill="white",
)

CSS = f"""
.gradio-container {{ max-width: 1280px !important; margin: 0 auto; }}
footer {{ display: none !important; }}

.app-header {{
  background: linear-gradient(135deg, #312e81 0%, {ACCENT} 60%, #6366f1 100%);
  color: #fff; border-radius: 14px; padding: 24px 28px; margin-bottom: 16px;
}}
.app-header h1 {{ margin: 6px 0 4px; font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em; color: #fff; }}
.app-header p {{ margin: 0; color: #e0e7ff; font-size: 0.98rem; max-width: 72ch; line-height: 1.5; }}
.app-header .back {{ color: #c7d2fe; font-size: 0.85rem; text-decoration: none; }}
.app-header .back:hover, .app-header .back:focus-visible {{ color: #fff; text-decoration: underline; }}
.app-header .tags {{ margin: 14px 0 0; padding: 0; display: flex; gap: 6px; flex-wrap: wrap; list-style: none; }}
.app-header .tag {{ color: #fff; font-size: 0.78rem; background: rgba(255,255,255,.16); border-radius: 999px; padding: 2px 10px; }}

.chips {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 0 0 4px; padding: 0; list-style: none; }}
.chip {{ font-size: 0.82rem; padding: 4px 12px; border-radius: 999px; border: 1px solid #e2e8f0; background: #fff; color: #334155; }}
.chip--on {{ border-color: #c7d2fe; background: #eef2ff; color: #3730a3; }}

.status {{ padding: 10px 14px; border-radius: 8px; border-left: 4px solid; font-size: 0.95rem; }}
.status-ok {{ border-color: #059669; background: #ecfdf5; color: #064e3b; }}
.status-warn {{ border-color: #d97706; background: #fffbeb; color: #78350f; }}
.status-bad {{ border-color: #dc2626; background: #fef2f2; color: #7f1d1d; }}

.empty-state {{ text-align: center; padding: 36px 16px; border: 1px dashed #cbd5e1; border-radius: 12px; background: #fff; color: #475569; }}
.empty-state strong {{ display: block; color: #0f172a; font-size: 1.05rem; margin-bottom: 4px; }}
.empty-state p {{ margin: 0 auto; max-width: 52ch; }}

.estimate {{ padding: 16px 20px; border: 1px solid #e2e8f0; border-radius: 12px; background: #fff; }}
.estimate .value {{ font-size: 2rem; font-weight: 700; letter-spacing: -0.02em; color: #0f172a; }}
.estimate .meta {{ color: #475569; font-size: 0.92rem; }}

.log-panel {{
  height: 280px; overflow-y: auto; background: #0f172a; color: #e2e8f0; padding: 12px 14px;
  border-radius: 8px; font-family: ui-monospace, "JetBrains Mono", monospace; font-size: 12px; line-height: 1.6;
}}

.table-wrap, .table-wrap * {{ font-family: var(--font) !important; font-size: 0.9rem; }}
button[role=tab] {{ font-weight: 600; }}
button[role=tab][aria-selected=true] {{ color: {ACCENT}; border-bottom-color: {ACCENT}; }}
:focus-visible {{ outline: 2px solid {ACCENT}; outline-offset: 2px; }}

.dark .chip {{ background: #1e293b; border-color: #334155; color: #cbd5e1; }}
.dark .chip--on {{ background: #312e81; border-color: #4338ca; color: #e0e7ff; }}
.dark .status-ok {{ background: #064e3b; color: #d1fae5; }}
.dark .status-warn {{ background: #78350f; color: #fef3c7; }}
.dark .status-bad {{ background: #7f1d1d; color: #fee2e2; }}
.dark .empty-state, .dark .estimate {{ background: #1e293b; border-color: #334155; color: #cbd5e1; }}
.dark .empty-state strong, .dark .estimate .value {{ color: #f8fafc; }}

@media (max-width: 768px) {{
  .app-header {{ padding: 18px 16px; }}
  .app-header h1 {{ font-size: 1.35rem; }}
  .log-panel {{ height: 220px; }}
  .table-wrap table {{ min-width: 760px; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; transition: none !important; }} }}
"""


def header(title: str, subtitle: str, tags: list[str] | None = None) -> str:
    chips = "".join(f'<li class="tag">{html.escape(tag)}</li>' for tag in tags or [])
    return (
        '<header class="app-header">'
        '<a class="back" href="/">&larr; Back to home</a>'
        f"<h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p>"
        f'<ul class="tags" aria-label="Highlights">{chips}</ul></header>'
    )


def status(kind: str, message: str) -> str:
    """A coloured status banner. kind is ok, warn or bad; the message is escaped."""
    return f'<div class="status status-{kind}" role="status">{html.escape(message)}</div>'


def empty_state(title: str, hint: str) -> str:
    return f'<div class="empty-state"><strong>{html.escape(title)}</strong><p>{html.escape(hint)}</p></div>'
