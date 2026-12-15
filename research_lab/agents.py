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
from typing import Any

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
        self.state: dict[str, Any] = {}
        self.log: list[Message] = []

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
    """Searches the literature with a tool, then summarises. References come from the
    tool's results, so the report can never cite a paper the model invented."""

    role = "researcher"
    system = ("Summarise the relevant theory and prior results in under 120 words. Use ONLY the papers "
              "provided; refer to them as [1], [2], ...")

    def __init__(self, llm: LLM, tool=None):
        super().__init__(llm)
        self.tool = tool

    def act(self, bb):
        papers = []
        if self.tool is not None:
            query = f"{bb.problem} {bb.state['plan'].get('hypothesis', '')}"
            papers = self.tool.search(query, max_results=3)
            bb.post(self.role, "references", [p.__dict__ for p in papers])
            bb.state["reference_source"] = getattr(self.tool, "name", "tool")
        listing = "\n".join(f"[{i}] {p.title} ({p.year}): {p.summary}" for i, p in enumerate(papers, 1))
        bb.post(self.role, "background", self.ask(f"{bb.problem}\nPlan: {json.dumps(bb.state['plan'])}\n"
                                                  f"Papers:\n{listing or '(none found)'}"))


class Coder(Agent):
    role = "coder"
    system = ("Write ONE self-contained Python 3 script that uses ONLY the standard library (no numpy, pandas, "
              "scipy or matplotlib: they are not installed). It must run the experiment deterministically and print "
              "exactly one JSON line with keys 'metric' and 'results', where 'results' maps each condition to a dict "
              "of numbers. Return it in a ```python block.")

    def write(self, bb, variant: int = 1, of: int = 1) -> str:
        feedback = bb.state.get("review", {}).get("notes", "")
        previous = bb.state.get("code") if feedback else None
        prompt = (f"Question: {bb.problem}\nPlan: {json.dumps(bb.state['plan'])}\n"
                  f"Background: {bb.state.get('background', '')}\n"
                  + (f"Your previous script:\n```python\n{previous[:3000]}\n```\n" if previous else "")
                  + (f"It failed review: {feedback}\nFix exactly this problem.\n" if feedback else "")
                  + (f"Variant {variant} of {of}: design this experiment differently from the other variants "
                     f"(e.g. other problem sizes or parameter grid).\n" if of > 1 else ""))
        reply = self.ask(prompt)
        m = re.search(r"```(?:python)?\n(.*?)```", reply, re.S)
        return (m[1] if m else reply).strip()

    def act(self, bb):
        bb.post(self.role, "code", self.write(bb))


def non_stdlib_imports(code: str) -> list[str]:
    """Top-level modules imported by ``code`` that are not in the standard library.
    Raises SyntaxError for code that does not parse (also reported before execution)."""
    import ast
    names = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return sorted(n for n in names if n not in sys.stdlib_module_names)


_NET_ISOLATION: bool | None = None


def network_isolation_available() -> bool:
    """Probe once whether `unshare -rn` (unprivileged user + network namespace) works here."""
    global _NET_ISOLATION
    if _NET_ISOLATION is None:
        try:
            _NET_ISOLATION = subprocess.run(["unshare", "-rn", "true"], capture_output=True,
                                            timeout=5).returncode == 0
        except (OSError, subprocess.SubprocessError):
            _NET_ISOLATION = False
    return _NET_ISOLATION


def _limits(mem_mb: int, cpu_s: int):
    def apply():  # runs in the child just before exec
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 2**20, mem_mb * 2**20))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 2**20, 16 * 2**20))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


class Executor(Agent):
    """Runs generated code in a sandbox: an isolated interpreter (-I) in a temp dir with an empty
    environment (no API keys), a wall-clock timeout, rlimits on memory / CPU / file size / open
    files, and no network when the kernel allows unprivileged network namespaces.
    For untrusted models, also run the whole lab in the Docker image with --network none."""

    role = "executor"

    def __init__(self, llm: LLM, timeout: int = 60, mem_mb: int = 512, isolate_network: bool = True):
        super().__init__(llm)
        self.timeout, self.mem_mb = timeout, mem_mb
        self.isolate_network = isolate_network and network_isolation_available()

    def preflight(self, code: str) -> str | None:
        """Static checks before running: fast, specific feedback a small model can act on."""
        try:
            bad = non_stdlib_imports(code)
        except SyntaxError as e:
            return f"SyntaxError on line {e.lineno}: {e.msg}. Return valid Python 3 code."
        if bad:
            return (f"The sandbox has only the Python standard library; these imports are unavailable: "
                    f"{', '.join(bad)}. Rewrite WITHOUT them (use math, random, statistics, time, json).")
        return None

    def run(self, code: str) -> dict[str, Any]:
        problem = self.preflight(code)
        if problem:
            return {"returncode": 2, "seconds": 0.0, "stderr": f"preflight: {problem}",
                    "network_isolated": self.isolate_network}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "experiment.py")
            open(path, "w").write(code)
            cmd = [sys.executable, "-I", path]
            if self.isolate_network:
                cmd = ["unshare", "-rn", *cmd]
            t0 = time.perf_counter()
            try:
                p = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=self.timeout,
                                   env={"PATH": os.environ.get("PATH", "")},
                                   preexec_fn=_limits(self.mem_mb, self.timeout))
                out, err, rc = p.stdout, p.stderr, p.returncode
            except subprocess.TimeoutExpired:
                out, err, rc = "", f"timeout after {self.timeout}s", 124
        result: dict[str, Any] = {"returncode": rc, "seconds": round(time.perf_counter() - t0, 3),
                                  "stderr": err[-2000:], "network_isolated": self.isolate_network}
        for line in reversed(out.strip().splitlines()):
            try:
                result["data"] = json.loads(line)
                break
            except ValueError:
                continue
        return result

    def act(self, bb):
        bb.post(self.role, "execution", self.run(bb.state["code"]))


class Judge(Agent):
    """Picks the best of several experiment branches, deterministically (an LLM can't pick a broken run).

    1. Validity: the run succeeded and printed parsable results.
    2. Coverage: more experimental conditions.
    3. **Consensus**: per condition, which method won (lowest numeric value). The branch whose
       winners agree with the majority of valid branches is preferred: a conclusion reproduced
       across independent experiment designs is stronger evidence than any single run.
    The agreement rate is reported as the robustness of the conclusion.
    """

    role = "judge"

    @staticmethod
    def winners(ex: dict[str, Any]) -> dict[str, str]:
        res = (ex.get("data") or {}).get("results") or {}
        out = {}
        for cond, row in res.items():
            if isinstance(row, dict):
                nums = {k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                if nums:
                    out[str(cond)] = min(nums, key=nums.get)
        return out

    def pick(self, branches: list[dict[str, Any]]) -> int:
        valid = [i for i, b in enumerate(branches)
                 if b["execution"]["returncode"] == 0 and "data" in b["execution"]]
        if not valid:
            return 0
        wins = {i: self.winners(branches[i]["execution"]) for i in valid}
        majority: dict[str, str] = {}
        for cond in {c for w in wins.values() for c in w}:
            votes = [w[cond] for w in wins.values() if cond in w]
            majority[cond] = max(set(votes), key=votes.count)

        def agreement(i):
            w = wins[i]
            return sum(w.get(c) == m for c, m in majority.items()) / len(majority) if majority else 0.0

        for i in valid:
            branches[i]["agreement"] = round(agreement(i), 3)
        cover = lambda i: len(((branches[i]["execution"].get("data") or {}).get("results")) or {})  # noqa: E731
        return max(valid, key=lambda i: (cover(i), agreement(i), -i))


class Analyst(Agent):
    """Deterministic, code-based analysis: numbers in the report come from here, not the LLM."""

    role = "analyst"

    def act(self, bb):
        data = bb.state["execution"].get("data", {})
        res = data.get("results", {})
        findings: list[str] = []
        for cond, row in res.items():
            if isinstance(row, dict) and "converged" in row:
                findings.append(f"{cond}: converged={row['converged']} steps={row['steps']}")
            elif isinstance(row, dict) and row and all(isinstance(v, (int, float)) for v in row.values()):
                best = min(row, key=row.get)
                worst = max(row, key=row.get)
                ratio = row[worst] / row[best] if row[best] else float("inf")
                findings.append(f"condition {cond}: best={best} ({row[best]:.3g}), "
                                f"worst={worst} ({row[worst]:.3g}), spread {ratio:.1f}x")
        # Sanity check: a metric that is identical in every condition means the experiment measured
        # nothing (typical bug: an iteration cap is hit everywhere). Flag it so the Critic rejects it.
        rows = [r for r in res.values() if isinstance(r, dict)]
        if len(rows) >= 3:
            for key in set().union(*[r.keys() for r in rows]):
                vals = [r.get(key) for r in rows]
                if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals) and len(set(vals)) == 1:
                    findings.append(f"DEGENERATE: '{key}' = {vals[0]} in all {len(rows)} conditions: the experiment "
                                    f"does not discriminate between conditions (likely a capped loop or a bug)")
        bb.post(self.role, "findings", findings)


class Critic(Agent):
    role = "critic"
    system = ('Judge whether the results answer the question and support or refute the hypothesis. '
              'Reply JSON: {"verdict": "accept"|"revise", "notes": str}.')

    def act(self, bb):
        ex = bb.state["execution"]
        degenerate = [f for f in bb.state.get("findings", []) if f.startswith("DEGENERATE")]
        if degenerate and ex["returncode"] == 0:
            bb.post(self.role, "review", {"verdict": "revise", "notes": degenerate[0] + ". Make the measurement "
                                          "depend on the condition (e.g. stop when converged, report divergence)."})
            return
        if ex["returncode"] != 0 or "data" not in ex:
            review = {"verdict": "revise",
                      "notes": f"Script failed (rc={ex['returncode']}): {ex['stderr'][-400:]}"}
        else:
            try:
                review = _json(self.ask(f"Question: {bb.problem}\nHypothesis: {bb.state['plan']['hypothesis']}\n"
                                        f"FINDINGS: {bb.state.get('findings')}\nRESULTS: {json.dumps(ex['data'])[:4000]}"))
                if review.get("verdict") not in ("accept", "revise"):
                    raise ValueError(f"bad verdict {review.get('verdict')!r}")
            except (ValueError, json.JSONDecodeError, OSError) as exc:
                # The model's review is unusable (timeout, malformed JSON). Fall back to an evidence-based rule.
                res = (ex.get("data") or {}).get("results") or {}
                ok = bool(res) and all(isinstance(v, dict) and v for v in res.values())
                review = {"verdict": "accept" if ok else "revise",
                          "notes": (f"Automatic review ({type(exc).__name__} from the model): "
                                    + ("results are complete and per-condition." if ok
                                       else "results are missing or not a mapping of condition -> metrics."))}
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
        if s.get("branches"):
            lines += ["", "## Experiment branches (Judge)",
                      "| branch | return code | conditions | agreement with majority | runtime | selected |",
                      "|---|---|---|---|---|---|"]
            for b in s["branches"]:
                ex = b["execution"]
                n = len(((ex.get("data") or {}).get("results")) or {})
                agr = f"{b['agreement']:.0%}" if "agreement" in b else "n/a"
                lines.append(f"| {b['branch']} | {ex['returncode']} | {n} | {agr} | {ex['seconds']}s | "
                             f"{'**yes**' if b.get('selected') else ''} |")
            robust = sum(b.get("agreement", 0) == 1.0 for b in s["branches"])
            lines.append(f"\nConclusion reproduced by **{robust}/{len(s['branches'])}** independent experiment designs.")
        lines += ["", "## Peer review", f"**{s['review']['verdict'].upper()}**: {s['review']['notes']}"]
        refs = s.get("references") or []
        if refs:
            lines += ["", f"## References (retrieved via `{s.get('reference_source', 'tool')}`)"]
            for i, r in enumerate(refs, 1):
                names = ", ".join(r["authors"][:3]) + (" et al." if len(r["authors"]) > 3 else "")
                lines.append(f"{i}. {names} ({r['year']}). *{r['title']}*. {r['url']}")
        if s.get("usage_md"):
            lines += ["", "## Token & cost accounting", s["usage_md"]]
        lines += ["", "## Reproducibility", "The exact experiment script is in `experiment.py`, "
                  "the full agent message trace in `trace.jsonl`, and a visual timeline in `trace.html`."]
        bb.post(self.role, "report", "\n".join(lines) + "\n")
