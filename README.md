# Multi-Agent AI Research Laboratory

[![CI](https://github.com/Blessed4rea1/multi-agent-research-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Blessed4rea1/multi-agent-research-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![LLM](https://img.shields.io/badge/LLM-OpenAI--compatible%20%7C%20offline-purple) ![License](https://img.shields.io/badge/license-MIT-green)

A team of specialised AI agents that takes a research question and works through it on its own.
The agents **form a hypothesis, gather background, write experiment code, execute it in a
sandbox, analyse the numbers, critique the result, and iterate**, then publish a technical
report with a full, replayable trace of every agent message.

## Agent team
| Agent | Responsibility |
|---|---|
| **Planner** | Turns the question into a falsifiable hypothesis and an experiment plan (JSON) |
| **Researcher** | Summarises the relevant theory and prior results |
| **Coder** | Writes a self-contained, deterministic experiment script; revises it from critic feedback |
| **Executor** | Runs the code in an isolated interpreter (`-I`) with a temp dir, scrubbed env and a hard timeout |
| **Analyst** | Computes findings **in code**, so the report's numbers never come from the LLM |
| **Critic** | Accepts the result, or sends it back for revision with notes (a bounded self-correction loop) |
| **Writer** | Assembles the report: hypothesis, method, results table, findings, review, reproducibility |

```
question ─▶ Planner ─▶ Researcher ─▶ ┌─ Coder ─▶ Executor ─▶ Analyst ─▶ Critic ─┐
                                     └──────────── revise (≤ N) ◀───────────────┘
                                                        │ accept
                                                        ▼
                                        Writer ─▶ REPORT.md · experiment.py · trace.jsonl
```
All agents communicate through a shared **Blackboard**, which keeps an audit log of every message.

## LLM backends
- **Offline** (default): deterministic and needs no API key. It runs the whole pipeline, including real experiments. CI uses it.
- **OpenAI-compatible**: OpenAI, **Ollama**, vLLM, LM Studio, or anything that serves `/v1/chat/completions`.

```bash
pip install -e .[dev]
python -m research_lab "Which sorting algorithm is fastest on nearly-sorted data?" --out runs/sorting
python -m research_lab "How does learning rate affect gradient descent convergence?" --out runs/gd
LAB_API_KEY=sk-... python -m research_lab "Your question" --backend openai --model gpt-4o-mini
python -m research_lab "Your question" --backend openai --base-url http://localhost:11434/v1 --model llama3.1
pytest -q
```

## Example findings (produced by the lab)
**Gradient descent on f(x)=2x² (curvature L=4):** steps to reach |x| < 1e-6

| lr | 0.01 | 0.05 | 0.1 | **0.25** | 0.4 | 0.49 | 0.6 |
|---|---|---|---|---|---|---|---|
| steps | 395 | 73 | 32 | **1** | 32 | 395 | diverges |

This matches theory: the optimum is at lr = 1/L, divergence starts above 2/L, and the curve is symmetric
because the contraction factor is |1 − lr·L|. → [`runs/gradient_descent/REPORT.md`](runs/gradient_descent/REPORT.md)

**Sorting nearly-sorted arrays (n=2000):** insertion sort is about 10× faster than merge sort on
sorted input, but about 10× slower at 25% disorder. CPython's Timsort, which adapts to runs and is
implemented in C, wins at every level. → [`runs/sorting/REPORT.md`](runs/sorting/REPORT.md)

## Safety
Generated code runs in a separate isolated interpreter with a timeout and **no inherited
environment variables**, so API keys never reach it (this is covered by a test). For untrusted models,
run the lab inside the provided container: `docker build -t lab . && docker run --rm --network none lab "question"`.

## Roadmap
- [ ] Tool use: arXiv / Semantic Scholar search for the Researcher
- [ ] Parallel experiment branches and a Judge agent that compares them
- [ ] Cost and token accounting per agent
- [ ] Web UI that replays `trace.jsonl` as a timeline

## License
MIT © Anfal Mohamoud
