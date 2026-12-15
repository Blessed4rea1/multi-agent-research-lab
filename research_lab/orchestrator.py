"""Orchestrator: plan -> research -> (code -> execute -> analyse -> critique)* -> write.

The inner loop is a bounded self-correction cycle: when the Critic asks for a
revision, its notes go back to the Coder for the next attempt."""
from __future__ import annotations

import os
from typing import Optional

from .agents import Analyst, Blackboard, Coder, Critic, Executor, Planner, Researcher, Writer
from .llm import LLM, OfflineLLM


class ResearchLab:
    def __init__(self, llm: Optional[LLM] = None, max_iterations: int = 3, timeout: int = 60,
                 verbose: bool = True):
        self.llm = llm or OfflineLLM()
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.planner, self.researcher = Planner(self.llm), Researcher(self.llm)
        self.coder, self.executor = Coder(self.llm), Executor(self.llm, timeout)
        self.analyst, self.critic, self.writer = Analyst(self.llm), Critic(self.llm), Writer(self.llm)

    def _say(self, msg):
        if self.verbose:
            print(msg)

    def investigate(self, problem: str, out_dir: Optional[str] = None) -> Blackboard:
        bb = Blackboard(problem)
        self._say(f"[planner]    {problem}")
        self.planner.act(bb)
        self._say(f"[planner]    hypothesis: {bb.state['plan']['hypothesis'][:90]}...")
        self.researcher.act(bb)
        self._say("[researcher] background gathered")
        for i in range(1, self.max_iterations + 1):
            bb.state["iterations"] = i
            self.coder.act(bb)
            self._say(f"[coder]      attempt {i}: {len(bb.state['code'].splitlines())} lines")
            self.executor.act(bb)
            ex = bb.state["execution"]
            self._say(f"[executor]   rc={ex['returncode']} in {ex['seconds']}s")
            self.analyst.act(bb)
            self.critic.act(bb)
            self._say(f"[critic]     {bb.state['review']['verdict']}: {bb.state['review']['notes'][:80]}")
            if bb.state["review"]["verdict"] == "accept":
                break
        self.writer.act(bb)
        self._say("[writer]     report ready")
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            open(os.path.join(out_dir, "REPORT.md"), "w").write(bb.state["report"])
            open(os.path.join(out_dir, "experiment.py"), "w").write(bb.state["code"] + "\n")
            bb.dump_trace(os.path.join(out_dir, "trace.jsonl"))
        return bb
