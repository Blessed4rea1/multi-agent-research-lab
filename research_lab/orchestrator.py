"""Orchestrator.

    plan -> research (tool use) -> [ code K variants -> execute in parallel -> Judge picks one
                                     -> analyse -> critique ]* -> write report

* The inner loop is a bounded self-correction cycle: the Critic's notes go back to the Coder.
* ``branches > 1`` explores K alternative experiment designs concurrently; the Judge picks one.
* Every LLM call is metered per agent; ``max_tokens`` / ``max_usd`` enforce hard budgets.
  If a budget runs out, the lab still writes a report on the evidence gathered so far.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

from .accounting import BudgetExceeded, MeteredLLM
from .agents import Analyst, Blackboard, Coder, Critic, Executor, Judge, Planner, Researcher, Writer
from .llm import LLM, LLMUnavailable, OfflineLLM
from .tools import Tool


class ResearchLab:
    def __init__(self, llm: LLM | None = None, max_iterations: int = 3, timeout: int = 60,
                 verbose: bool = True, branches: int = 1, tool: Tool | None = None,
                 max_tokens: int | None = None, max_usd: float | None = None, mem_mb: int = 512):
        self.llm = MeteredLLM(llm or OfflineLLM(), max_tokens, max_usd)
        self.max_iterations, self.verbose, self.branches = max_iterations, verbose, max(1, branches)
        self.planner, self.researcher = Planner(self.llm), Researcher(self.llm, tool)
        self.coder, self.executor = Coder(self.llm), Executor(self.llm, timeout, mem_mb)
        self.analyst, self.critic, self.judge = Analyst(self.llm), Critic(self.llm), Judge(self.llm)
        self.writer = Writer(self.llm)

    def _say(self, msg):
        if self.verbose:
            print(msg)

    def _experiment(self, bb: Blackboard, i: int):
        k = self.branches
        codes = [self.coder.write(bb, v, k) for v in range(1, k + 1)]
        for v, c in enumerate(codes, 1):
            self._say(f"[coder]      attempt {i} branch {v}/{k}: {len(c.splitlines())} lines")
        with ThreadPoolExecutor(max_workers=k) as pool:
            runs = list(pool.map(self.executor.run, codes))
        branches = [{"branch": v, "code": c, "execution": r} for v, (c, r) in enumerate(zip(codes, runs, strict=True), 1)]
        best = self.judge.pick(branches) if k > 1 else 0
        branches[best]["selected"] = True
        if k > 1:
            bb.post("judge", "branches", [{"branch": b["branch"], "execution": b["execution"],
                                           "agreement": b.get("agreement", 0.0),
                                           "selected": b.get("selected", False)} for b in branches])
            self._say(f"[judge]      selected branch {best + 1} of {k}")
        bb.post("coder", "code", branches[best]["code"])
        bb.post("executor", "execution", branches[best]["execution"])
        ex = bb.state["execution"]
        self._say(f"[executor]   rc={ex['returncode']} in {ex['seconds']}s (network isolated: {ex['network_isolated']})")

    def investigate(self, problem: str, out_dir: str | None = None) -> Blackboard:
        bb = Blackboard(problem)
        try:
            self._say(f"[planner]    {problem}")
            self.planner.act(bb)
            self._say(f"[planner]    hypothesis: {bb.state['plan']['hypothesis'][:90]}...")
            self.researcher.act(bb)
            self._say(f"[researcher] background gathered, {len(bb.state.get('references', []))} reference(s)")
            for i in range(1, self.max_iterations + 1):
                bb.state["iterations"] = i
                self._experiment(bb, i)
                self.analyst.act(bb)
                self.critic.act(bb)
                self._say(f"[critic]     {bb.state['review']['verdict']}: {bb.state['review']['notes'][:80]}")
                if bb.state["review"]["verdict"] == "accept":
                    break
        except (BudgetExceeded, LLMUnavailable) as exc:
            bb.post("orchestrator", "budget", str(exc))
            self._say(f"[stopped]    {exc}: writing a report with the evidence so far")
            bb.state.setdefault("plan", {"hypothesis": "(not reached)", "experiments": []})
            bb.state.setdefault("execution", {"returncode": -1, "seconds": 0, "stderr": "", "network_isolated": False})
            bb.state.setdefault("review", {"verdict": "revise", "notes": f"Stopped early: {exc}"})
        bb.state["usage"] = self.llm.report()
        bb.state["usage_md"] = self.llm.markdown()
        self.writer.act(bb)
        self._say("[writer]     report ready")
        if out_dir:
            from .viewer import render_html
            os.makedirs(out_dir, exist_ok=True)
            open(os.path.join(out_dir, "REPORT.md"), "w").write(bb.state["report"])
            open(os.path.join(out_dir, "experiment.py"), "w").write(bb.state.get("code", "") + "\n")
            bb.dump_trace(os.path.join(out_dir, "trace.jsonl"))
            open(os.path.join(out_dir, "trace.html"), "w").write(render_html(bb))
        return bb
