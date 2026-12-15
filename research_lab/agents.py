"""Specialised agents. Each has one responsibility and talks only through the Blackboard."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

from .llm import LLM


@dataclass
class Message:
    sender: str
    kind: str
    content: Any
    ts: float = field(default_factory=time.time)


class Blackboard:
    """Shared memory + full audit trail of every agent message."""

    def __init__(self, problem: str):
        self.problem = problem
        self.state: Dict[str, Any] = {}
        self.log: List[Message] = []

    def post(self, sender: str, kind: str, content: Any):
        self.state[kind] = content
        self.log.append(Message(sender, kind, content))

    def dump_trace(self, path: str):
        with open(path, "w") as fh:
            for m in self.log:
                fh.write(json.dumps(m.__dict__, default=str) + "\n")


class Agent:
    role = "agent"
    system = ""

    def __init__(self, llm: LLM):
        self.llm = llm

    def ask(self, prompt: str) -> str:
        return self.llm.complete(f"{self.role}: {self.system}", prompt)

    def act(self, bb: Blackboard) -> None:  # pragma: no cover - interface
        raise NotImplementedError


def _json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON object in: {text[:200]}")
    return json.loads(m[0])


class Planner(Agent):
    role = "planner"
    system = ("Turn the research question into a falsifiable hypothesis and a minimal experiment plan. "
              'Reply with JSON: {"hypothesis": str, "experiments": [str], "success_metric": str}.')

    def act(self, bb):
        bb.post(self.role, "plan", _json(self.ask(bb.problem)))


class Researcher(Agent):
    role = "researcher"
    system = "Summarise the relevant theory and prior results in under 120 words, citing known results."

    def act(self, bb):
        bb.post(self.role, "background", self.ask(f"{bb.problem}\nPlan: {json.dumps(bb.state['plan'])}"))


class Coder(Agent):
    role = "coder"
    system = ("Write ONE self-contained Python 3 script (standard library only) that runs the experiment "
              "deterministically and prints exactly one JSON line with keys 'metric' and 'results'. "
              "Return it in a ```python block.")

    def act(self, bb):
        feedback = bb.state.get("review", {}).get("notes", "")
        prompt = (f"Question: {bb.problem}\nPlan: {json.dumps(bb.state['plan'])}\n"
                  f"Background: {bb.state.get('background', '')}\n"
                  + (f"Reviewer feedback on previous attempt: {feedback}\n" if feedback else ""))
        reply = self.ask(prompt)
        m = re.search(r"```(?:python)?\n(.*?)```", reply, re.S)
        bb.post(self.role, "code", (m[1] if m else reply).strip())


class Executor(Agent):
    """Runs generated code in an isolated interpreter (-I), a temp dir and a hard timeout.
    For untrusted models, run the whole lab inside the provided Docker image."""

    role = "executor"

    def __init__(self, llm: LLM, timeout: int = 60):
        super().__init__(llm)
        self.timeout = timeout

    def act(self, bb):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "experiment.py")
            open(path, "w").write(bb.state["code"])
            t0 = time.perf_counter()
            try:
                p = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True,
                                   text=True, timeout=self.timeout, env={"PATH": os.environ.get("PATH", "")})
                out, err, rc = p.stdout, p.stderr, p.returncode
            except subprocess.TimeoutExpired:
                out, err, rc = "", f"timeout after {self.timeout}s", 124
        result: Dict[str, Any] = {"returncode": rc, "seconds": round(time.perf_counter() - t0, 3),
                                  "stderr": err[-2000:]}
        for line in reversed(out.strip().splitlines()):
            try:
                result["data"] = json.loads(line)
                break
            except ValueError:
                continue
        bb.post(self.role, "execution", result)


class Analyst(Agent):
    """Deterministic, code-based analysis: numbers in the report come from here, not the LLM."""

    role = "analyst"

    def act(self, bb):
        data = bb.state["execution"].get("data", {})
        res = data.get("results", {})
        findings: List[str] = []
        for cond, row in res.items():
            if isinstance(row, dict) and "converged" in row:
                findings.append(f"{cond}: converged={row['converged']} steps={row['steps']}")
            elif isinstance(row, dict) and row and all(isinstance(v, (int, float)) for v in row.values()):
                best = min(row, key=row.get)
                worst = max(row, key=row.get)
                ratio = row[worst] / row[best] if row[best] else float("inf")
                findings.append(f"condition {cond}: best={best} ({row[best]:.3g}), "
                                f"worst={worst} ({row[worst]:.3g}), spread {ratio:.1f}x")
        bb.post(self.role, "findings", findings)


class Critic(Agent):
    role = "critic"
    system = ('Judge whether the results answer the question and support or refute the hypothesis. '
              'Reply JSON: {"verdict": "accept"|"revise", "notes": str}.')

    def act(self, bb):
        ex = bb.state["execution"]
        if ex["returncode"] != 0 or "data" not in ex:
            review = {"verdict": "revise",
                      "notes": f"Script failed (rc={ex['returncode']}): {ex['stderr'][-400:]}"}
        else:
            review = _json(self.ask(f"Question: {bb.problem}\nHypothesis: {bb.state['plan']['hypothesis']}\n"
                                    f"FINDINGS: {bb.state.get('findings')}\nRESULTS: {json.dumps(ex['data'])}"))
        bb.post(self.role, "review", review)


class Writer(Agent):
    role = "writer"

    def act(self, bb):
        s = bb.state
        ex = s["execution"]
        lines = [f"# Technical Report: {bb.problem}", "",
                 f"_Generated by the Multi-Agent Research Lab · backend `{self.llm.name}` · "
                 f"{s.get('iterations', 1)} iteration(s)_", "",
                 "## Hypothesis", s["plan"]["hypothesis"], "",
                 "## Background", s.get("background", ""), "",
                 "## Method"] + [f"- {e}" for e in s["plan"]["experiments"]] + [
                 f"- Metric: `{s['plan'].get('success_metric', '')}`",
                 f"- Execution: isolated subprocess, {ex['seconds']}s, return code {ex['returncode']}", "",
                 "## Results"]
        res = ex.get("data", {}).get("results", {})
        if res:
            first = next(iter(res.values()))
            if isinstance(first, dict):
                cols = list(first)
                lines += ["| condition | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
                for cond, row in res.items():
                    cells = [f"{row[c]:.3f}" if isinstance(row[c], float) else str(row[c]) for c in cols]
                    lines.append(f"| {cond} | " + " | ".join(cells) + " |")
        lines += ["", "## Findings (computed)"] + [f"- {f}" for f in s.get("findings", [])]
        lines += ["", "## Peer review", f"**{s['review']['verdict'].upper()}**: {s['review']['notes']}",
                  "", "## Reproducibility", "The exact experiment script is in `experiment.py` "
                  "and the full agent message trace is in `trace.jsonl`."]
        bb.post(self.role, "report", "\n".join(lines) + "\n")
