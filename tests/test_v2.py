"""Tests for v0.2: tools, accounting + budgets, sandbox limits, Judge consensus, branches, viewer."""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from research_lab.accounting import BudgetExceeded, MeteredLLM
from research_lab.agents import Executor, Judge, network_isolation_available
from research_lab.llm import LLM, OfflineLLM
from research_lab.orchestrator import ResearchLab
from research_lab.tools import ArxivSearch, FallbackSearch, OfflineCorpus, Paper

SORT_Q = "Which sorting algorithm is fastest on nearly-sorted data?"


# ------------------------------------------------------------- accounting
class UsageLLM(LLM):
    name = model = "priced-model"

    def complete(self, system, prompt):
        self.last_usage = {"prompt_tokens": 100, "completion_tokens": 50}
        return OfflineLLM().complete(system, prompt)


def test_metering_uses_api_usage_and_prices():
    m = MeteredLLM(UsageLLM(), prices={"priced-model": [1.0, 2.0]})
    m.complete("planner: x", "sorting")
    m.complete("coder: x", "sorting")
    r = m.report()
    assert r["total_tokens"] == 300 and r["by_role"]["planner"]["estimated"] is False
    assert r["total_usd"] == pytest.approx(2 * (100 * 1.0 + 50 * 2.0) / 1e6)
    assert "| planner | 1 | 100 | 50 |" in m.markdown()


def test_metering_estimates_when_backend_is_silent():
    m = MeteredLLM(OfflineLLM(), prices={})
    m.complete("planner: plan it", "sorting " * 40)
    r = m.report()["by_role"]["planner"]
    assert r["estimated"] and r["prompt_tokens"] > 50 and m.total_usd == 0


def test_budget_stops_run_but_still_writes_report(tmp_path):
    bb = ResearchLab(verbose=False, max_tokens=300, branches=2).investigate(SORT_Q, str(tmp_path))
    assert "budget" in bb.state and "token budget exhausted" in bb.state["budget"]
    assert bb.state["review"]["verdict"] == "revise"
    assert (tmp_path / "REPORT.md").exists() and "Stopped early" in (tmp_path / "REPORT.md").read_text()


def test_budget_check_raises_directly():
    m = MeteredLLM(OfflineLLM(), max_tokens=1)
    m.complete("planner: x", "sorting")
    with pytest.raises(BudgetExceeded):
        m.complete("planner: x", "sorting")


# ------------------------------------------------------------------ tools
ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/1805.08612v3</id>
    <published>2018-05-22T14:27:38Z</published>
    <title>On the Worst-Case
      Complexity of TimSort</title>
    <summary>We analyse TimSort.</summary>
    <author><name>Nicolas Auger</name></author><author><name>Vincent Juge</name></author>
  </entry>
</feed>"""


class _Arxiv(BaseHTTPRequestHandler):
    hits = 0

    def do_GET(self):
        _Arxiv.hits += 1
        body = ATOM.encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def arxiv():
    _Arxiv.hits = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Arxiv)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/api/query"
    srv.shutdown()


def test_arxiv_parse_and_cache(arxiv, tmp_path):
    t = ArxivSearch(arxiv, cache_path=str(tmp_path / "c.json"))
    p = t.search("timsort complexity", 1)[0]
    assert p.id == "1805.08612v3" and p.title == "On the Worst-Case Complexity of TimSort" and p.year == 2018
    assert p.authors == ["Nicolas Auger", "Vincent Juge"] and p.url.startswith("https://arxiv.org/abs/")
    t.search("timsort complexity", 1)
    assert _Arxiv.hits == 1  # second call served from cache


def test_fallback_when_offline():
    f = FallbackSearch(ArxivSearch("http://127.0.0.1:9/api", timeout=1), OfflineCorpus())
    assert f.search("gradient descent learning rate") and f.used_fallback and "fallback" in f.name


def test_references_come_from_tool_not_llm(tmp_path):
    bb = ResearchLab(verbose=False, tool=OfflineCorpus()).investigate(SORT_Q, str(tmp_path))
    refs = bb.state["references"]
    assert {r["id"] for r in refs} == {"acm-csur-1992", "1805.08612"}
    report = (tmp_path / "REPORT.md").read_text()
    assert "doi.org/10.1145/146370.146381" in report and "arxiv.org/abs/1805.08612" in report


def test_paper_cite_format():
    p = Paper("x", "T", ["A", "B", "C", "D"], 2020, "u")
    assert p.cite() == "A, B, C et al. (2020). *T*. u"


# ---------------------------------------------------------------- sandbox
def test_memory_bomb_is_killed():
    r = Executor(OfflineLLM(), timeout=20, mem_mb=256).run("x = bytearray(1024 * 1024 * 1024)\nprint('survived')")
    assert r["returncode"] != 0 and "MemoryError" in r["stderr"]


def test_cpu_and_wall_limits():
    r = Executor(OfflineLLM(), timeout=2).run("while True: pass")
    assert r["returncode"] != 0 and r["seconds"] < 10


def test_file_size_limit():
    r = Executor(OfflineLLM()).run("open('big', 'wb').write(b'0' * (64 * 1024 * 1024))")
    assert r["returncode"] != 0


def test_environment_is_empty():
    os.environ["LAB_API_KEY"] = "secret"
    code = "import os, json; print(json.dumps({'results': {'k': os.environ.get('LAB_API_KEY')}}))"
    r = Executor(OfflineLLM()).run(code)
    assert r["data"]["results"]["k"] is None


@pytest.mark.skipif(not network_isolation_available(), reason="unprivileged network namespaces unavailable")
def test_network_is_blocked():
    code = ("import socket, json\ns = socket.socket(); s.settimeout(2)\n"
            "try:\n    s.connect(('1.1.1.1', 80)); ok = True\nexcept OSError:\n    ok = False\n"
            "print(json.dumps({'results': {'net': ok}}))")
    r = Executor(OfflineLLM()).run(code)
    assert r["network_isolated"] and r["data"]["results"]["net"] is False


# ------------------------------------------------------------------ judge
def _branch(rc, results, secs=1.0):
    ex = {"returncode": rc, "seconds": secs, "stderr": ""}
    if results is not None:
        ex["data"] = {"results": results}
    return {"execution": ex}


def test_judge_rejects_failed_runs_and_prefers_consensus():
    agree = {"c1": {"a": 1.0, "b": 2.0}, "c2": {"a": 1.0, "b": 3.0}}
    outlier = {"c1": {"a": 5.0, "b": 2.0}, "c2": {"a": 5.0, "b": 3.0}}  # says b wins: disagrees
    branches = [_branch(1, None), _branch(0, outlier, 0.1), _branch(0, agree), _branch(0, agree)]
    j = Judge(OfflineLLM())
    best = j.pick(branches)
    assert best == 2 and branches[1]["agreement"] == 0.0 and branches[2]["agreement"] == 1.0


def test_judge_prefers_coverage():
    small = {"c1": {"a": 1.0, "b": 2.0}}
    big = {"c1": {"a": 1.0, "b": 2.0}, "c2": {"a": 1.0, "b": 2.0}}
    assert Judge(OfflineLLM()).pick([_branch(0, small), _branch(0, big)]) == 1


def test_judge_all_failed_returns_first():
    assert Judge(OfflineLLM()).pick([_branch(1, None), _branch(2, None)]) == 0


# ------------------------------------------------------- branches + viewer
def test_parallel_branches_end_to_end(tmp_path):
    bb = ResearchLab(verbose=False, branches=3, tool=OfflineCorpus()).investigate(SORT_Q, str(tmp_path))
    br = bb.state["branches"]
    assert len(br) == 3 and sum(b["selected"] for b in br) == 1
    sizes = {len(b["execution"]["data"]["results"]) for b in br}
    assert sizes == {4}  # all three designs ran
    report = (tmp_path / "REPORT.md").read_text()
    # Timing results under CPU contention are noisy: occasionally one branch disagrees on one condition,
    # which is exactly what the consensus Judge is for. The majority conclusion must still hold.
    assert sum(b["agreement"] == 1.0 for b in br) >= 2
    assert "Conclusion reproduced by **" in report and "Token & cost accounting" in report
    html = (tmp_path / "trace.html").read_text()
    assert html.startswith("<!DOCTYPE html>") and "judge" in html and "<script" not in html


def test_trace_html_escapes_content(tmp_path):
    class Evil(OfflineLLM):
        def complete(self, system, prompt):
            out = super().complete(system, prompt)
            return out + "<script>alert(1)</script>" if system.startswith("researcher") else out
    ResearchLab(Evil(), verbose=False).investigate(SORT_Q, str(tmp_path))
    assert "<script>alert" not in (tmp_path / "trace.html").read_text()


def test_cli_flags(tmp_path):
    from research_lab.__main__ import main
    rc = main([SORT_Q, "--branches", "2", "--tool", "offline", "--max-tokens", "100000", "--out", str(tmp_path)])
    assert rc == 0
    trace = [json.loads(x) for x in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert any(m["sender"] == "judge" for m in trace)


class _Chat(BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        reply = OfflineLLM().complete(req["messages"][0]["content"], req["messages"][1]["content"])
        body = json.dumps({"choices": [{"message": {"content": reply}}],
                           "usage": {"prompt_tokens": 42, "completion_tokens": 7}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_openai_compatible_backend_reports_real_usage():
    from research_lab.llm import OpenAICompatibleLLM
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Chat)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = OpenAICompatibleLLM("test-model", f"http://127.0.0.1:{srv.server_address[1]}/v1", "k")
        bb = ResearchLab(llm, verbose=False).investigate(SORT_Q)
    finally:
        srv.shutdown()
    u = bb.state["usage"]
    assert u["model"] == "test-model" and bb.state["review"]["verdict"] == "accept"
    assert all(not r["estimated"] for r in u["by_role"].values())
    assert u["by_role"]["planner"]["prompt_tokens"] == 42


# --------------------------------------------- regressions found by the real-LLM CI job
def test_preflight_rejects_non_stdlib_imports_with_actionable_message():
    from research_lab.agents import non_stdlib_imports
    assert non_stdlib_imports("import numpy as np\nfrom scipy.stats import t\nimport math, os.path") == ["numpy", "scipy"]
    r = Executor(OfflineLLM()).run("import numpy as np\nprint(1)")
    assert r["returncode"] == 2 and "numpy" in r["stderr"] and "standard library" in r["stderr"]
    r2 = Executor(OfflineLLM()).run("def f(:\n  pass")
    assert r2["returncode"] == 2 and "SyntaxError" in r2["stderr"]


def test_coder_sees_previous_code_and_error_when_repairing():
    seen = []

    class NumpyThenFixed(LLM):
        name = model = "numpy-then-fixed"

        def __init__(self):
            self.base, self.calls = OfflineLLM(), 0

        def complete(self, system, prompt):
            if system.startswith("coder"):
                self.calls += 1
                seen.append(prompt)
                if self.calls == 1:
                    return "```python\nimport numpy as np\nprint(np.zeros(3))\n```"
            return self.base.complete(system, prompt)

    bb = ResearchLab(NumpyThenFixed(), verbose=False).investigate(SORT_Q)
    assert bb.state["review"]["verdict"] == "accept" and bb.state["iterations"] == 2
    assert "import numpy" in seen[1] and "unavailable: numpy" in seen[1]


def test_usage_footnote_only_when_estimated():
    m = MeteredLLM(UsageLLM(), prices={})
    m.complete("planner: x", "sorting")
    assert "estimated" not in m.markdown()


def test_arxiv_query_relaxes_until_results(arxiv):
    from research_lab.tools import keywords
    assert keywords("Which sorting algorithm is fastest on nearly-sorted data?") == ["sorting", "algorithm", "nearly",
                                                                                     "sorted"]
    assert ArxivSearch(arxiv).search("Which sorting algorithm is fastest on nearly-sorted data?")


# ------------------------------------- robustness regressions found by the real-LLM CI job
class _Slow(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):
        _Slow.calls += 1
        self.rfile.read(int(self.headers["Content-Length"]))
        time.sleep(1.5)  # longer than the client timeout
        self.send_response(500)
        self.end_headers()

    def log_message(self, *a):
        pass


def test_llm_timeouts_are_retried_then_stop_gracefully(tmp_path):
    from research_lab.llm import OpenAICompatibleLLM
    _Slow.calls = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = OpenAICompatibleLLM("m", f"http://127.0.0.1:{srv.server_address[1]}/v1", "k",
                                  timeout=0.5, retries=1, backoff=0.01)
        bb = ResearchLab(llm, verbose=False).investigate(SORT_Q, str(tmp_path))
    finally:
        srv.shutdown()
    assert _Slow.calls == 2  # 1 try + 1 retry
    assert "budget" in bb.state and "TimeoutError" in bb.state["budget"]
    assert (tmp_path / "REPORT.md").exists()


def test_critic_falls_back_when_model_reply_is_unusable():
    class BadCritic(OfflineLLM):
        def complete(self, system, prompt):
            return "I think it's fine!" if system.startswith("critic") else super().complete(system, prompt)
    bb = ResearchLab(BadCritic(), verbose=False).investigate(SORT_Q)
    assert bb.state["review"]["verdict"] == "accept" and "Automatic review" in bb.state["review"]["notes"]


def test_degenerate_results_are_rejected_deterministically():
    """Regression from the real-LLM CI run: every condition reported convergence_time = 1000."""
    class Capped(OfflineLLM):
        def __init__(self):
            self.calls = 0

        def complete(self, system, prompt):
            if system.startswith("coder"):
                self.calls += 1
                if self.calls == 1:
                    return ("```python\nimport json\nprint(json.dumps({'metric': 't', 'results': "
                            "{str(lr): {'convergence_time': 1000} for lr in (0.01, 0.1, 1.0, 10.0)}}))\n```")
            return super().complete(system, prompt)
    llm = Capped()
    bb = ResearchLab(llm, verbose=False).investigate("How does learning rate affect gradient descent convergence?")
    reviews = [m.content for m in bb.log if m.kind == "review"]
    assert reviews[0]["verdict"] == "revise" and "DEGENERATE" in reviews[0]["notes"]
    assert bb.state["review"]["verdict"] == "accept" and llm.calls == 2  # fixed on the next attempt
