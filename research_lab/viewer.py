"""Render a run's agent message trace as a self-contained HTML timeline (no JavaScript, no CDN)."""
from __future__ import annotations

import html
import json

from .agents import Blackboard

COLORS = {"planner": "#6f42c1", "researcher": "#0b7285", "coder": "#1971c2", "executor": "#2b8a3e",
          "judge": "#e67700", "analyst": "#5c940d", "critic": "#c92a2a", "writer": "#495057",
          "orchestrator": "#868e96"}


def _preview(content) -> str:
    text = content if isinstance(content, str) else json.dumps(content, indent=1, default=str)
    return html.escape(text[:1500] + ("\n…" if len(text) > 1500 else ""))


def render_html(bb: Blackboard) -> str:
    t0 = bb.log[0].ts if bb.log else 0
    usage = bb.state.get("usage", {})
    rows = []
    for m in bb.log:
        if m.kind in ("report", "usage", "usage_md"):
            continue
        c = COLORS.get(m.sender, "#343a40")
        rows.append(f'<div class="ev"><div class="dot" style="background:{c}"></div>'
                    f'<div class="meta"><b style="color:{c}">{html.escape(m.sender)}</b> · {html.escape(m.kind)}'
                    f' · +{m.ts - t0:.2f}s</div><pre>{_preview(m.content)}</pre></div>')
    verdict = bb.state.get("review", {}).get("verdict", "?")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Research trace: {html.escape(bb.problem)}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#212529}}
h1{{font-size:1.3rem}} .sum{{background:#f1f3f5;padding:.6rem 1rem;border-radius:8px}}
.ev{{position:relative;padding:0 0 1rem 1.6rem;border-left:2px solid #dee2e6;margin-left:.5rem}}
.dot{{position:absolute;left:-.45rem;top:.2rem;width:.8rem;height:.8rem;border-radius:50%}}
.meta{{font-size:.85rem;margin-bottom:.25rem}} pre{{background:#f8f9fa;padding:.5rem;border-radius:6px;
white-space:pre-wrap;font-size:.78rem;max-height:18rem;overflow:auto;margin:0}}
</style></head><body>
<h1>{html.escape(bb.problem)}</h1>
<p class="sum">Verdict: <b>{html.escape(verdict)}</b> · iterations: {bb.state.get('iterations', 0)} ·
messages: {len(rows)} · tokens: {usage.get('total_tokens', 0):,} · cost: ${usage.get('total_usd', 0):.4f}</p>
{''.join(rows)}
</body></html>
"""
