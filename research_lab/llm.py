"""LLM backends. Agents depend only on ``LLM.complete(system, prompt) -> str``.

* ``OpenAICompatibleLLM`` - any /v1/chat/completions server (OpenAI, Ollama, vLLM, LM Studio...).
* ``OfflineLLM``          - deterministic, dependency-free backend so the whole lab runs and is
                            testable with no API key. It answers from a small skill library.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request


class LLMUnavailable(RuntimeError):
    """The backend kept failing after retries; the orchestrator stops gracefully."""


class LLM:
    name = "llm"
    model = "offline"
    last_usage: dict | None = None  # {"prompt_tokens", "completion_tokens"} when the backend reports it

    def complete(self, system: str, prompt: str) -> str:
        raise NotImplementedError


class OpenAICompatibleLLM(LLM):
    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, temperature: float = 0.2, timeout: float = 300,
                 retries: int = 2, backoff: float = 2.0):
        self.model = model or os.getenv("LAB_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("LAB_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("LAB_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        self.temperature, self.timeout = temperature, timeout
        self.retries, self.backoff = retries, backoff
        self.name = f"openai-compatible:{self.model}"

    def complete(self, system, prompt):
        body = json.dumps({"model": self.model, "temperature": self.temperature,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(f"{self.base_url}/chat/completions", body,
                                     {"Content-Type": "application/json",
                                      "Authorization": f"Bearer {self.api_key}"})
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                self.last_usage = data.get("usage")
                return data["choices"][0]["message"]["content"]
            except (OSError, TimeoutError) as exc:  # includes URLError, HTTPError and socket timeouts
                last = exc
                if attempt < self.retries:
                    time.sleep(self.backoff * 2 ** attempt)
        raise LLMUnavailable(f"{self.name}: {type(last).__name__}: {last}") from last


# ---------------------------------------------------------------- offline skills
SORT_EXPERIMENT = r'''
import json, random, time

def insertion_sort(a):
    a = a[:]
    for i in range(1, len(a)):
        k, j = a[i], i - 1
        while j >= 0 and a[j] > k:
            a[j + 1] = a[j]; j -= 1
        a[j + 1] = k
    return a

def merge_sort(a):
    if len(a) <= 1: return a[:]
    m = len(a) // 2
    l, r = merge_sort(a[:m]), merge_sort(a[m:])
    out, i, j = [], 0, 0
    while i < len(l) and j < len(r):
        if l[i] <= r[j]: out.append(l[i]); i += 1
        else: out.append(r[j]); j += 1
    return out + l[i:] + r[j:]

def quick_sort(a):
    if len(a) <= 1: return a[:]
    p = a[len(a) // 2]
    return quick_sort([x for x in a if x < p]) + [x for x in a if x == p] + quick_sort([x for x in a if x > p])

def nearly_sorted(n, swaps, rng):
    a = list(range(n))
    for _ in range(swaps):
        i, j = rng.randrange(n), rng.randrange(n); a[i], a[j] = a[j], a[i]
    return a

rng = random.Random(0)
results = {}
for disorder in (0.0, 0.01, 0.05, 0.25):
    data = nearly_sorted(2000, int(2000 * disorder), rng)
    row = {}
    for name, fn in (("insertion", insertion_sort), ("merge", merge_sort), ("quick", quick_sort), ("timsort", sorted)):
        t0 = time.perf_counter()
        for _ in range(3): out = fn(data)
        assert out == sorted(data)
        row[name] = (time.perf_counter() - t0) / 3 * 1000
    results[str(disorder)] = row
print(json.dumps({"metric": "ms_per_sort", "results": results}))
'''

GD_EXPERIMENT = r'''
import json

def gd(lr, steps=2000, curvature=4.0, x0=10.0):
    x, hist = x0, []
    for _ in range(steps):
        x -= lr * curvature * x
        hist.append(abs(x))
        if abs(x) > 1e12: return {"converged": False, "steps": None, "final": float("inf")}
    conv = next((i + 1 for i, v in enumerate(hist) if v < 1e-6), None)
    return {"converged": conv is not None, "steps": conv, "final": hist[-1]}

results = {str(lr): gd(lr) for lr in (0.01, 0.05, 0.1, 0.25, 0.4, 0.49, 0.6)}
print(json.dumps({"metric": "steps_to_1e-6", "theory_lr_max": 2 / 4.0, "results": results}))
'''

SKILLS: dict[str, dict[str, str]] = {
    "sort": {
        "keywords": r"sort",
        "plan": json.dumps({"hypothesis": "Adaptive algorithms (insertion sort, Timsort) beat "
                            "O(n log n) comparison sorts on nearly-sorted data, but the advantage "
                            "vanishes as disorder grows.",
                            "experiments": ["Time insertion, merge, quick and Timsort on n=2000 "
                                            "arrays at 0%, 1%, 5% and 25% random swaps"],
                            "success_metric": "ms_per_sort"}),
        "background": "Insertion sort is O(n + d) where d is the number of inversions, so it is "
                      "near-linear on nearly-sorted input. Timsort detects natural runs and merges "
                      "them, giving O(n) best case. Merge sort and quicksort are O(n log n) "
                      "regardless of presortedness.",
        "code": SORT_EXPERIMENT,
    },
    "gd": {
        "keywords": r"gradient|learning rate|converge",
        "plan": json.dumps({"hypothesis": "On f(x)=2x^2 (curvature L=4), gradient descent converges "
                            "iff lr < 2/L = 0.5, fastest near lr = 1/L = 0.25, and diverges above 0.5.",
                            "experiments": ["Run GD from x0=10 for lr in {0.01..0.6} and count steps "
                                            "to |x|<1e-6"],
                            "success_metric": "steps_to_1e-6"}),
        "background": "For a quadratic with curvature L the GD update is x <- (1 - lr*L) x, so the "
                      "contraction factor |1 - lr*L| must be < 1. It is minimised at lr = 1/L.",
        "code": GD_EXPERIMENT,
    },
}


class OfflineLLM(LLM):
    name = "offline"

    def _skill(self, text: str) -> dict[str, str]:
        for s in SKILLS.values():
            if re.search(s["keywords"], text, re.I):
                return s
        return SKILLS["sort"]

    def complete(self, system, prompt):
        role = system.split(":", 1)[0].strip().lower()
        s = self._skill(prompt)
        if role == "planner":
            return s["plan"]
        if role == "researcher":
            return s["background"]
        if role == "coder":
            code = s["code"].strip()
            m = re.search(r"Variant (\d+) of (\d+)", prompt)
            if m:  # offline branches differ in problem size: 1x, 2x, 0.5x ...
                k = int(m[1])
                scale = [1, 2, 0.5, 4, 0.25][(k - 1) % 5]
                code = code.replace("2000", str(int(2000 * scale)))
            return "```python\n" + code + "\n```"
        if role == "critic":
            m = re.search(r"RESULTS:\s*(\{.*\})", prompt, re.S)
            ok = bool(m) and '"results"' in m[1]
            return json.dumps({"verdict": "accept" if ok else "revise",
                               "notes": "Results are complete and reproducible (fixed seed)." if ok
                               else "No parsable results: fix the script so it prints one JSON line."})
        return "Summary unavailable offline."
