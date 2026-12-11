"""Sampled labels for the joins of a plan whose forced execution failed (2026-11-23; checks in the 2026-11-21 sampling
work: sample_check2.py / sample_analysis2.py).

A sampler FILTER(RAND() < 1/m) on a subtree S of a forced plan keeps each row of S with probability 1/m, so every join
strictly above S is estimated as its rows x m (two samplers below a join: m1 x m2); S itself and the joins not above a
sampler stay exact. A filter on a join's output also asks BOUND of one variable from each side, or QLever pushes it
down into one operand.

Placement (the "greedy" strategy of the second check, from the cardinality model's estimates e; a leaf uses its exact
scan size): bottom-up, at every join whose sampled estimate still exceeds `budget` rows, a sampler on the operand that
keeps more rows, or split over both operands if that one would keep fewer than `keep` rows. Factors are powers of two.
On the generator's failed plans some placement succeeded for 37 of 40 (p50 0.6 s); greedy rescued 66 of 86.

Per failed plan: level 0; if it fails, level 1 (every factor x level_factor); the first level that succeeds runs a
second repeat. A sampled join is TRUSTED when both repeats have >= min_rows rows and agree within `agree` (97% within
2x of the truth in the check); its label is the geometric mean of the two estimates. Untrusted sampled joins stay
failed. The exact joins of a successful sampled execution (no sampler below them, completed) are true counts.
"""
from __future__ import annotations

import math
import re
import time

from src.supervised_value_estimation.amortized_dp import bushy
from src.supervised_value_estimation.amortized_dp.online.plan_counting import HEADERS, error_kind
from src.supervised_value_estimation.amortized_dp.online.runtime_tree import parse_bushy_execution

VARIABLE = re.compile(r"\?[A-Za-z0-9_]+")


def _mask(node):
    return 1 << node if isinstance(node, int) else _mask(node[0]) | _mask(node[1])


def _postorder(node):
    return [] if isinstance(node, int) else _postorder(node[0]) + _postorder(node[1]) + [node]


def _pow2(x):
    return 2 ** max(1, math.ceil(math.log2(max(x, 2))))


def _split(total, e1, e2):
    """m1 x m2 >= total (powers of two) with both operands keeping about the same rows: m1 / m2 = e1 / e2."""
    m1 = math.sqrt(total * max(e1, 1) / max(e2, 1))
    if m1 <= 1:
        return 1, _pow2(total)
    if total / m1 <= 1:
        return _pow2(total), 1
    m1 = 2 ** round(math.log2(m1))
    return m1, _pow2(total / m1)


def placement(tree, size, budget=3e6, keep=1000):
    """{subtree mask: m} (greedy, module text); size(mask) = estimated rows. Empty if no join is estimated above the
    budget (the estimator sees no explosion)."""
    samplers: dict[int, int] = {}

    def scale(mk, inclusive):
        return math.prod(m for s, m in samplers.items() if s & mk == s and (inclusive or s != mk))

    for j in _postorder(tree):
        need = size(_mask(j)) / scale(_mask(j), False) / budget
        if need <= 1:
            continue
        kept = {_mask(c): size(_mask(c)) / scale(_mask(c), True) for c in j}
        big, small = sorted(kept, key=kept.get, reverse=True)
        if kept[big] / _pow2(need) >= keep or kept[small] <= 1:
            samplers[big] = samplers.get(big, 1) * _pow2(need)
        else:
            m1, m2 = _split(need, kept[big], kept[small])
            for mk, m in ((big, m1), (small, m2)):
                if m > 1:
                    samplers[mk] = samplers.get(mk, 1) * m
    return samplers


def sampled_sparql(tree, patterns, samplers):
    """COUNT(*) over the forced plan (runtime_tree.bushy_sparql's groups) with the samplers {subtree mask: m}."""
    def variables(node):
        out = set()
        for i in range(len(patterns)):
            if _mask(node) >> i & 1:
                out |= set(VARIABLE.findall(patterns[i]))
        return out

    def group(node, depth):
        pad, mk = "  " * depth, _mask(node)
        p = 1.0 / samplers[mk] if mk in samplers else None
        if isinstance(node, int):
            return f"{pad}{{ {patterns[node]}{f' FILTER(RAND() < {p!r})' if p else ''} }}"
        body = f"{pad}{{\n{group(node[0], depth + 1)}\n{group(node[1], depth + 1)}"
        if p:
            left, right = variables(node[0]), variables(node[1])
            pick = [sorted(left - right or left)[0], sorted(right - left or right)[0]]
            body += f"\n{pad}  FILTER(RAND() < {p!r} && " + " && ".join(f"BOUND({v})" for v in dict.fromkeys(pick)) + ")"
        return body + f"\n{pad}}}"
    return "SELECT (COUNT(*) AS ?count) WHERE {\n" + group(tree, 1) + "\n}"


def scale_of(mask, samplers):
    """The factor of a join's sampled rows: the product of the samplers strictly below it (1: exact)."""
    return math.prod(m for s, m in samplers.items() if s & mask == s and s != mask)


class SampledPlanTask:
    """One sampled execution of a forced plan. run(...) -> {"ok", "rows" {join mask: rows as executed (not scaled)},
    "seconds", "error"} (rows of a failed execution: its completed joins)."""

    def __init__(self, tree, patterns, samplers, timeout_s):
        self.tree, self.patterns, self.samplers = tree, list(patterns), dict(samplers)
        self.masks = bushy.internal_masks(tree)
        self.timeout_s = timeout_s
        self.query = sampled_sparql(tree, self.patterns, self.samplers)

    def run(self, session, endpoint, timeout_s):
        from src.supervised_value_estimation.amortized_dp.online.true_cardinalities import eviction_query
        timeout = max(1, int(math.ceil(self.timeout_s)))
        dummies = session.__dict__.setdefault("_eviction_dummy", {})
        if endpoint not in dummies:
            dummies[endpoint] = eviction_query(session, endpoint)
        session.post(endpoint, data=dummies[endpoint], timeout=60,
                     headers={**HEADERS, "Accept": "application/sparql-results+json"}).raise_for_status()
        start = time.perf_counter()
        response = session.post(endpoint, params={"timeout": f"{timeout}s"}, data=self.query, headers=HEADERS,
                                timeout=timeout + 60)
        seconds = time.perf_counter() - start
        ok = response.status_code == 200
        try:
            body = response.json()
        except ValueError:
            body = {}
        info = body.get("runtimeInformation") or {}
        tree = info.get("query_execution_tree", info) if isinstance(info, dict) else {}
        rows = parse_bushy_execution(tree or {}, self.masks, self.patterns, strict=not ok)["rows"] if tree else {}
        return {"ok": ok, "rows": {m: r for m, r in rows.items() if m in self.masks}, "seconds": seconds,
                "error": None if ok else error_kind(response.status_code, response.text)}


def combine(samplers, repeats, min_rows=10, agree=1.5):
    """Two successful repeats -> (exact {mask: rows} of the joins without a sampler below them, trusted {mask:
    estimated rows} of the sampled joins that pass the trust rule, number of sampled joins)."""
    first, second = repeats[0]["rows"], repeats[1]["rows"]
    exact, trusted, sampled = {}, {}, 0
    for m in set(first) | set(second):
        f = scale_of(m, samplers)
        if f == 1:
            v = first.get(m, second.get(m))
            if v is not None:
                exact[m] = v
            continue
        sampled += 1
        a, b = first.get(m), second.get(m)
        if a is None or b is None or min(a, b) < min_rows or max(a, b) / min(a, b) > agree:
            continue
        trusted[m] = math.sqrt(a * b) * f
    return exact, trusted, sampled
