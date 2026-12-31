# Multi-Agent AI Research Laboratory

[![CI](https://github.com/Blessed4rea1/multi-agent-research-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Blessed4rea1/multi-agent-research-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![LLM](https://img.shields.io/badge/LLM-OpenAI--compatible%20%7C%20Ollama%20%7C%20offline-purple) ![Coverage](https://img.shields.io/badge/coverage-%E2%89%A585%25-brightgreen) ![License](https://img.shields.io/badge/license-MIT-green)

A team of specialised AI agents that investigates a research question end to end. The agents
**plan** a falsifiable hypothesis, **search the literature** (live arXiv), **write several
alternative experiments**, **run them in parallel in a sandbox**, let a **Judge** pick the
result that is reproduced across designs, **analyse** the numbers in code, **critique**, iterate,
and publish a report with references, a cost breakdown and a visual trace.
CI runs the whole lab against a **real open model** on every push.

## Agent team
| agent | responsibility |
|---|---|
| **Planner** | question → hypothesis + experiment plan (JSON) |
| **Researcher** | calls the **arXiv tool**; summarises *only* the retrieved papers. References come from the tool, so the model can't invent citations |
| **Coder** | writes K alternative experiment designs; when repairing, sees its previous script and the exact error |
| **Executor** | sandbox: isolated interpreter, empty environment, pre-flight static checks, rlimits, no network |
| **Judge** | picks a branch deterministically: validity → coverage → **consensus across designs** |
| **Analyst** | computes findings in code, so the report's numbers never come from the LLM |
| **Critic** | accept / revise with notes; falls back to an evidence-based rule if the model's reply is unusable |
| **Writer** | report: hypothesis, method, results, branches, review, references, token & cost table |

```
question ─▶ Planner ─▶ Researcher ──arXiv──▶ ┌─ Coder ×K ─▶ Executor ×K (parallel, sandboxed) ─▶ Judge ─┐
                                            │                                                         ▼
                                            └──────── revise (≤ N, sees code + error) ◀── Critic ◀── Analyst
                                                         │ accept · budget/backend stop
                                                         ▼
                                     Writer ─▶ REPORT.md · experiment.py · trace.jsonl · trace.html
```

## What makes it robust
- **Consensus Judge:** for each experimental condition it finds which method won, and prefers the
  branch whose conclusions match the majority of independent designs. Reports say e.g.
  *"Conclusion reproduced by 3/3 independent experiment designs"*, which is stronger evidence than one run.
  It has caught real noise: in about 1 of 25 runs, three timing experiments competing for two CPU cores
  disagree on one condition (insertion sort "wins" at 1% disorder). The Judge scores that branch 75% and
  reports 2/3 instead of treating a fluke as a result.
- **Sandbox:** `python -I` in a temp dir with an empty environment (API keys never reach generated code), plus:
  - rlimits on memory (512 MB), CPU time, file size (16 MB), open files and core dumps
  - **no network** via an unprivileged network namespace (`unshare -rn`) where the kernel allows it, recorded per run
  - **pre-flight checks** (AST): syntax errors and non-standard-library imports are rejected *before*
    execution, with an actionable message
  - Tests prove it: a 1 GB allocation dies with `MemoryError`, a busy loop is killed by the CPU
    limit, a 64 MB write fails, and sockets can't connect.
- **Budgets and failure handling:** every LLM call is metered per agent (real `usage` from the API,
  or flagged estimates). `--max-tokens` / `--max-usd` are hard limits. Backend calls retry with
  exponential backoff. On budget exhaustion or a persistent backend failure, the lab **stops
  cleanly and still writes a report** on the evidence gathered.
- **Literature tool:** arXiv Atom API with stopword-aware queries that relax until they return
  results, an on-disk cache, and a fallback to a verified offline snapshot that the report labels.

## Lessons from running a real 1.5B model in CI
The `llm-live` job drives every agent with **Qwen2.5-Coder 1.5B** on a 2-vCPU runner. It found
problems that the offline backend never could, each now fixed and covered by a regression test:

| observed with the real model | fix |
|---|---|
| wrote `import numpy` in all 6 attempts, ignoring "standard library only" and the `ModuleNotFoundError` feedback | AST pre-flight rejects third-party imports with a specific instruction; the repair prompt now includes the previous script and the error. **The next run's code executed successfully on attempt 2** |
| arXiv returned 0 papers: the query ANDed every word of the question ("which", "fastest"…) | stopword filtering + progressive query relaxation; the live job asserts real arXiv references |
| a Critic call timed out on the CPU runner and crashed the run before the report was written | retries with backoff; `LLMUnavailable` → graceful stop with a report; evidence-based fallback when the Critic's reply is unusable |
| the model's script then **ran**, but reported `convergence_time = 1000` for every learning rate (an iteration cap hit everywhere, even at lr = 10, which should diverge) | Analyst sanity check flags any metric identical across all conditions as **DEGENERATE**, and the Critic deterministically requires a revision with a concrete fix |

## Example (offline backend, deterministic)
Gradient descent on f(x) = 2x² (curvature L = 4), steps to reach |x| < 1e-6:

| lr | 0.01 | 0.05 | 0.1 | **0.25** | 0.4 | 0.49 | 0.6 |
|---|---|---|---|---|---|---|---|
| steps | 395 | 73 | 32 | **1** | 32 | 395 | diverges |

This matches theory: the optimum is lr = 1/L, divergence starts above 2/L, and the curve is symmetric
because the contraction factor is |1 − lr·L|. → [`runs/gradient_descent/`](runs/gradient_descent/)
(report, script, JSONL trace, HTML timeline).

## Usage
```bash
pip install -e .[dev]
python -m research_lab "Which sorting algorithm is fastest on nearly-sorted data?" --branches 3
python -m research_lab "<question>" --backend openai --base-url http://localhost:11434/v1 --model qwen2.5-coder:1.5b
LAB_API_KEY=sk-... python -m research_lab "<question>" --backend openai --model gpt-4o-mini \
    --max-tokens 50000 --max-usd 0.50          # prices: LAB_PRICES='{"gpt-4o-mini":[0.15,0.60]}' (USD per 1M tokens)
docker build -t lab . && docker run --rm --network none lab "<question>" --tool offline
pytest -q
```
Each run writes `REPORT.md`, `experiment.py`, `trace.jsonl` and **`trace.html`**, a dependency-free
timeline of every agent message (content HTML-escaped).

## CI
| job | proves |
|---|---|
| `test` | ruff, 32 tests, coverage gate ≥ 85% (~97%), Python 3.10–3.12, offline run with 3 branches |
| `arxiv-live` | the Researcher retrieves real arXiv papers (fails on silent fallback) |
| `llm-live` | the full pipeline runs on a real open model via Ollama, with real token accounting |
| `docker` | the lab runs inside a container with `--network none` |

## Roadmap
- [ ] Code-repair specialist agent (diff-based edits) for small models
- [ ] Semantic Scholar tool + citation-graph expansion
- [ ] Statistical judge: repeat each branch and compare with confidence intervals
- [ ] Web UI that replays `trace.jsonl` live

## License
MIT © Abdiqafar Mohamoud
