"""Token and cost accounting per agent, with hard budgets.

``MeteredLLM`` wraps any backend. It records calls, prompt/completion tokens
(from the API's ``usage`` when reported, otherwise estimated at ~4 characters per
token and flagged as an estimate), wall time and cost per agent role, and raises
``BudgetExceeded`` before a call that would start beyond the token or dollar budget.

Prices are **not** hard-coded (they change): pass ``prices`` or set ``LAB_PRICES`` to
JSON such as ``{"gpt-4o-mini": [0.15, 0.60]}`` (USD per 1M input, output tokens).
Unknown models, including local Ollama models, cost 0.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict

from .llm import LLM


class BudgetExceeded(RuntimeError):
    pass


def _estimate(text: str) -> int:
    return max(1, len(text) // 4)


class MeteredLLM(LLM):
    def __init__(self, inner: LLM, max_tokens: int | None = None, max_usd: float | None = None,
                 prices: dict | None = None):
        self.inner = inner
        self.name = inner.name
        self.model = getattr(inner, "model", "offline")
        self.max_tokens, self.max_usd = max_tokens, max_usd
        self.prices = prices if prices is not None else json.loads(os.environ.get("LAB_PRICES", "{}"))
        self._lock = threading.Lock()
        self.by_role: dict = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                                  "seconds": 0.0, "usd": 0.0, "estimated": False})

    @property
    def total_tokens(self) -> int:
        return sum(r["prompt_tokens"] + r["completion_tokens"] for r in self.by_role.values())

    @property
    def total_usd(self) -> float:
        return sum(r["usd"] for r in self.by_role.values())

    def _check(self):
        if self.max_tokens is not None and self.total_tokens >= self.max_tokens:
            raise BudgetExceeded(f"token budget exhausted ({self.total_tokens} >= {self.max_tokens})")
        if self.max_usd is not None and self.total_usd >= self.max_usd:
            raise BudgetExceeded(f"cost budget exhausted (${self.total_usd:.4f} >= ${self.max_usd})")

    def complete(self, system: str, prompt: str) -> str:
        role = system.split(":", 1)[0].strip().lower() or "unknown"
        with self._lock:
            self._check()
        t0 = time.perf_counter()
        self.inner.last_usage = None
        out = self.inner.complete(system, prompt)
        dt = time.perf_counter() - t0
        usage = self.inner.last_usage or {}
        p_tok = usage.get("prompt_tokens") or _estimate(system + prompt)
        c_tok = usage.get("completion_tokens") or _estimate(out)
        pin, pout = self.prices.get(self.model, (0.0, 0.0))
        with self._lock:
            r = self.by_role[role]
            r["calls"] += 1
            r["prompt_tokens"] += p_tok
            r["completion_tokens"] += c_tok
            r["seconds"] += dt
            r["usd"] += (p_tok * pin + c_tok * pout) / 1e6
            r["estimated"] = r["estimated"] or not usage
        return out

    def report(self) -> dict:
        return {"model": self.model, "total_tokens": self.total_tokens, "total_usd": round(self.total_usd, 6),
                "by_role": {k: dict(v) for k, v in sorted(self.by_role.items())}}

    def markdown(self) -> str:
        rows = ["| agent | calls | prompt tok | completion tok | time | cost |", "|---|---|---|---|---|---|"]
        for role, r in sorted(self.by_role.items()):
            est = "~" if r["estimated"] else ""
            rows.append(f"| {role} | {r['calls']} | {est}{r['prompt_tokens']:,} | {est}{r['completion_tokens']:,} | "
                        f"{r['seconds']:.2f}s | ${r['usd']:.4f} |")
        rows.append(f"| **total** | | | **{self.total_tokens:,}** | | **${self.total_usd:.4f}** |")
        note = ("\n_~ = estimated (backend did not report usage)_\n"
                if any(r["estimated"] for r in self.by_role.values()) else "")
        return "\n".join(rows) + "\n" + note
