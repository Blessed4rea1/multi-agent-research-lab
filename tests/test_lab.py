import json

from research_lab.agents import Blackboard, Executor
from research_lab.llm import LLM, OfflineLLM
from research_lab.orchestrator import ResearchLab


def test_sorting_investigation_end_to_end(tmp_path):
    bb = ResearchLab(verbose=False).investigate("Which sorting algorithm is fastest on nearly-sorted data?",
                                                str(tmp_path))
    assert bb.state["review"]["verdict"] == "accept"
    res = bb.state["execution"]["data"]["results"]
    assert set(res) == {"0.0", "0.01", "0.05", "0.25"}
    # Real finding: insertion sort beats merge sort on already-sorted input...
    assert res["0.0"]["insertion"] < res["0.0"]["merge"]
    # ...but loses badly once a quarter of the array is shuffled.
    assert res["0.25"]["insertion"] > res["0.25"]["merge"]
    for f in ("REPORT.md", "experiment.py", "trace.jsonl"):
        assert (tmp_path / f).exists()
    roles = [json.loads(line)["sender"] for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert roles[:2] == ["planner", "researcher"] and roles[-1] == "writer"


def test_gradient_descent_matches_theory():
    bb = ResearchLab(verbose=False).investigate("How does learning rate affect gradient descent convergence?")
    r = bb.state["execution"]["data"]["results"]
    assert r["0.25"]["steps"] == 1            # lr = 1/L is optimal: one step
    assert r["0.6"]["converged"] is False     # lr > 2/L diverges
    assert r["0.01"]["steps"] > r["0.1"]["steps"]


class BuggyThenFixedLLM(LLM):
    """Coder writes a broken script first; after critic feedback it writes a working one."""
    name = "buggy-then-fixed"

    def __init__(self):
        self.base, self.code_calls = OfflineLLM(), 0

    def complete(self, system, prompt):
        if system.startswith("coder"):
            self.code_calls += 1
            if self.code_calls == 1:
                return "```python\nraise RuntimeError('oops')\n```"
            assert "Script failed" in prompt  # the critic's notes reached the coder
        return self.base.complete(system, prompt)


def test_self_correction_loop():
    llm = BuggyThenFixedLLM()
    bb = ResearchLab(llm, verbose=False).investigate("sorting on nearly sorted data")
    assert llm.code_calls == 2 and bb.state["iterations"] == 2
    assert bb.state["review"]["verdict"] == "accept"


def test_executor_timeout_is_enforced():
    bb = Blackboard("x")
    bb.state["code"] = "while True: pass"
    Executor(OfflineLLM(), timeout=1).act(bb)
    assert bb.state["execution"]["returncode"] in (124, -24)  # wall-clock timeout or CPU rlimit (SIGXCPU)


def test_executor_runs_isolated_from_env(monkeypatch):
    monkeypatch.setenv("LAB_API_KEY", "secret")
    bb = Blackboard("x")
    bb.state["code"] = "import os, json; print(json.dumps({'results': {'k': os.environ.get('LAB_API_KEY')}}))"
    Executor(OfflineLLM()).act(bb)
    assert bb.state["execution"]["data"]["results"]["k"] is None  # secrets not leaked to generated code
