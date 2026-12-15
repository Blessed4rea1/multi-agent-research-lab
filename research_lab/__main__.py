"""Multi-Agent AI Research Laboratory.

    python -m research_lab "Which sorting algorithm is fastest on nearly-sorted data?"
    python -m research_lab "How does learning rate affect gradient descent convergence?" --out runs/gd
    LAB_API_KEY=... python -m research_lab "<your question>" --backend openai --model gpt-4o-mini
    python -m research_lab "<question>" --backend openai --base-url http://localhost:11434/v1 --model llama3.1
"""
from __future__ import annotations

import argparse
import sys

from .llm import OfflineLLM, OpenAICompatibleLLM
from .orchestrator import ResearchLab


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="research_lab", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--backend", choices=["offline", "openai"], default="offline")
    ap.add_argument("--model")
    ap.add_argument("--base-url")
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--max-iterations", type=int, default=3)
    a = ap.parse_args(argv)
    llm = OfflineLLM() if a.backend == "offline" else OpenAICompatibleLLM(a.model, a.base_url)
    bb = ResearchLab(llm, a.max_iterations).investigate(a.question, a.out)
    print(f"\nreport: {a.out}/REPORT.md")
    return 0 if bb.state["review"]["verdict"] == "accept" else 1


if __name__ == "__main__":
    sys.exit(main())
