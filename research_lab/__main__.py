"""Multi-Agent AI Research Laboratory.

    python -m research_lab "Which sorting algorithm is fastest on nearly-sorted data?"
    python -m research_lab "How does learning rate affect gradient descent convergence?" --out runs/gd
    LAB_API_KEY=... python -m research_lab "<your question>" --backend openai --model gpt-4o-mini
    python -m research_lab "<question>" --backend openai --base-url http://localhost:11434/v1 --model llama3.1
    python -m research_lab "<question>" --branches 3 --tool arxiv --max-tokens 20000
"""
from __future__ import annotations

import argparse
import os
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
    ap.add_argument("--branches", type=int, default=1, help="parallel experiment designs judged per iteration")
    ap.add_argument("--tool", choices=["arxiv", "offline", "none"], default="arxiv",
                    help="literature search for the Researcher (arxiv falls back to offline if unreachable)")
    ap.add_argument("--max-tokens", type=int, help="hard token budget for the whole run")
    ap.add_argument("--max-usd", type=float, help="hard cost budget (needs LAB_PRICES)")
    ap.add_argument("--timeout", type=int, default=60, help="per-experiment wall-clock limit (s)")
    ap.add_argument("--llm-timeout", type=float, default=300, help="per-LLM-call timeout (s), retried twice")
    a = ap.parse_args(argv)
    llm = OfflineLLM() if a.backend == "offline" else OpenAICompatibleLLM(a.model, a.base_url, timeout=a.llm_timeout)
    from .tools import ArxivSearch, FallbackSearch, OfflineCorpus
    tool = {"arxiv": lambda: FallbackSearch(ArxivSearch(cache_path=os.path.join(a.out, "arxiv_cache.json")),
                                            OfflineCorpus()),
            "offline": OfflineCorpus, "none": lambda: None}[a.tool]()
    bb = ResearchLab(llm, a.max_iterations, a.timeout, branches=a.branches, tool=tool,
                     max_tokens=a.max_tokens, max_usd=a.max_usd).investigate(a.question, a.out)
    print(f"\nreport: {a.out}/REPORT.md")
    return 0 if bb.state["review"]["verdict"] == "accept" else 1


if __name__ == "__main__":
    sys.exit(main())
