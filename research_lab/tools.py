"""Tools agents can call. References in reports come from tools, never from the LLM,
so a model cannot invent citations.

* ``ArxivSearch``    live arXiv API (Atom feed), cached on disk
* ``OfflineCorpus``  small verified snapshot used when offline and in tests
"""
from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass

ATOM = {"a": "http://www.w3.org/2005/Atom"}


@dataclass
class Paper:
    id: str
    title: str
    authors: list[str]
    year: int
    url: str
    summary: str = ""

    def cite(self) -> str:
        names = ", ".join(self.authors[:3]) + (" et al." if len(self.authors) > 3 else "")
        return f"{names} ({self.year}). *{self.title}*. {self.url}"


class Tool:
    name = "tool"

    def search(self, query: str, max_results: int = 3) -> list[Paper]:  # pragma: no cover - interface
        raise NotImplementedError


STOPWORDS = set("""a an the and or of on in to for with by from at as is are be how what which why does do
when where who whom whose this that these those it its than then into over under about between affect
effect effects best fastest faster slow slower good better use using used vs versus data""".split())


def keywords(query: str) -> list[str]:
    """Content words in order of appearance, de-duplicated (hyphenated terms split)."""
    out: list[str] = []
    for w in re.findall(r"[A-Za-z]{3,}", query.lower()):
        if w not in STOPWORDS and w not in out:
            out.append(w)
    return out


class ArxivSearch(Tool):
    name = "arxiv"

    def __init__(self, base_url: str | None = None, timeout: float = 20.0, cache_path: str | None = None):
        self.base_url = base_url or os.environ.get("LAB_ARXIV_URL", "http://export.arxiv.org/api/query")
        self.timeout, self.cache_path = timeout, cache_path

    def _cache(self) -> dict:
        if self.cache_path and os.path.exists(self.cache_path):
            with open(self.cache_path) as fh:
                return json.load(fh)
        return {}

    def _query(self, search_query: str, max_results: int) -> list[Paper]:
        url = f"{self.base_url}?" + urllib.parse.urlencode(
            {"search_query": search_query, "start": 0, "max_results": max_results, "sortBy": "relevance"})
        with urllib.request.urlopen(url, timeout=self.timeout) as r:
            root = ET.fromstring(r.read())
        papers = []
        for e in root.findall("a:entry", ATOM):
            pid = (e.findtext("a:id", "", ATOM) or "").rsplit("/abs/", 1)[-1]
            papers.append(Paper(
                id=pid, title=" ".join((e.findtext("a:title", "", ATOM) or "").split()),
                authors=[a.findtext("a:name", "", ATOM) for a in e.findall("a:author", ATOM)],
                year=int((e.findtext("a:published", "0000", ATOM) or "0000")[:4]),
                url=f"https://arxiv.org/abs/{pid}",
                summary=" ".join((e.findtext("a:summary", "", ATOM) or "").split())[:400]))
        return papers

    def search(self, query: str, max_results: int = 3) -> list[Paper]:
        key = f"{query}|{max_results}"
        cache = self._cache()
        if key in cache:
            return [Paper(**p) for p in cache[key]]
        words = keywords(query)
        papers: list[Paper] = []
        for k in range(min(len(words), 4), 0, -1):  # AND all keywords, then relax by dropping the last
            papers = self._query(" AND ".join(f"all:{w}" for w in words[:k]), max_results)
            if papers:
                break
        if self.cache_path:
            cache[key] = [asdict(p) for p in papers]
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            with open(self.cache_path, "w") as fh:
                json.dump(cache, fh)
        return papers


_SNAPSHOT = [
    (r"sort", Paper("acm-csur-1992", "A survey of adaptive sorting algorithms", ["V. Estivill-Castro", "D. Wood"],
                    1992, "https://doi.org/10.1145/146370.146381",
                    "Surveys sorting algorithms whose cost adapts to the existing order (presortedness) of the input.")),
    (r"sort", Paper("1805.08612", "On the Worst-Case Complexity of TimSort",
                    ["N. Auger", "V. Jugé", "C. Nicaud", "C. Pivoteau"], 2018, "https://arxiv.org/abs/1805.08612",
                    "Proves TimSort runs in O(n + n log rho) comparisons, where rho is the number of runs.")),
    (r"gradient|learning rate|converge|optimi", Paper(
        "1606.04838", "Optimization Methods for Large-Scale Machine Learning", ["L. Bottou", "F. E. Curtis", "J. Nocedal"],
        2018, "https://arxiv.org/abs/1606.04838", "Reviews gradient methods, step sizes and their convergence theory.")),
    (r"gradient|learning rate|converge|optimi", Paper(
        "1609.04747", "An overview of gradient descent optimization algorithms", ["S. Ruder"], 2016,
        "https://arxiv.org/abs/1609.04747", "Surveys gradient descent variants and the role of the learning rate.")),
]


class OfflineCorpus(Tool):
    name = "offline-corpus"

    def search(self, query: str, max_results: int = 3) -> list[Paper]:
        return [p for rx, p in _SNAPSHOT if re.search(rx, query, re.I)][:max_results]


class FallbackSearch(Tool):
    """Try the live tool first; on network failure use the offline snapshot (and say so)."""

    def __init__(self, primary: Tool, fallback: Tool):
        self.primary, self.fallback = primary, fallback
        self.name = primary.name
        self.used_fallback = False

    def search(self, query: str, max_results: int = 3) -> list[Paper]:
        try:
            return self.primary.search(query, max_results)
        except (OSError, ET.ParseError):
            self.used_fallback = True
            self.name = f"{self.fallback.name} (fallback: {self.primary.name} unreachable)"
            return self.fallback.search(query, max_results)
