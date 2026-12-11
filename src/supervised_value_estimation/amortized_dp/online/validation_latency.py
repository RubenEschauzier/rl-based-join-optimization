"""Execution latency of validation plans (2026-11-24): the modelled cost (C_out, the QLever cost) is what the planner
optimises; the latency checks that it pays off in QLever.

Per query of a fixed subset: every distinct plan of the chosen planners, forced with nested groups
(runtime_tree.bushy_sparql), and QLever's own plan of the flat query ("native"), each `repeats` times. All executions
of one query run on ONE endpoint, interleaved (plan a, plan b, ..., then the next repeat), so the endpoints' speed
differences cancel within a query. QLever's last result is evicted before each execution (a dummy query). The time is
the execution of the runtime tree's root (planning excluded); a timeout or failure is censored at the timeout.
"""
from __future__ import annotations

import math
import queue
import threading

import numpy as np

from src.supervised_value_estimation.amortized_dp.online.runtime_tree import bushy_sparql

HEADERS = {"Accept": "application/qlever-results+json", "Content-Type": "application/sparql-query"}


def native_sparql(patterns):
    return "SELECT * WHERE {\n" + "\n".join(f"  {p}" for p in patterns) + "\n}"


def measure(items, endpoints, repeats=3, timeout_s=30.0):
    """items [(key, patterns, {planner: tree})] -> {key: {planner: median exec ms, or timeout_s * 1000 if any repeat
    failed}} (planner "native": QLever's own plan)."""
    import requests

    from src.supervised_value_estimation.amortized_dp.online.true_cardinalities import eviction_query

    work, out, lock = queue.Queue(), {}, threading.Lock()
    for item in items:
        work.put(item)
    cap = timeout_s * 1000.0

    def execute(session, endpoint, dummy, text):
        try:
            session.post(endpoint, data=dummy, timeout=60, headers={**HEADERS, "Accept": "application/sparql-results+json"}
                         ).raise_for_status()
            r = session.post(endpoint, params={"timeout": f"{int(math.ceil(timeout_s))}s", "send": 0}, data=text,
                             headers=HEADERS, timeout=timeout_s + 60)
            if r.status_code != 200:
                return None
            t = ((r.json().get("runtimeInformation") or {}).get("query_execution_tree") or {}).get("total_time")
            return None if t is None else float(t)
        except (requests.RequestException, ValueError):
            return None

    def worker(endpoint):
        session = requests.Session()
        dummy = eviction_query(session, endpoint)
        while True:
            try:
                key, patterns, plans = work.get_nowait()
            except queue.Empty:
                return
            texts = {"native": native_sparql(patterns)}
            for name, tree in plans.items():
                texts[name] = bushy_sparql(tree, patterns)
            distinct = {}
            for name, text in texts.items():
                distinct.setdefault(text, []).append(name)
            times = {text: [] for text in distinct}
            for _ in range(repeats):
                for text in distinct:
                    times[text].append(execute(session, endpoint, dummy, text))
            row = {}
            for text, names in distinct.items():
                ts = times[text]
                value = cap if any(t is None for t in ts) else float(np.median(ts))
                for name in names:
                    row[name] = value
            with lock:
                out[key] = row

    threads = [threading.Thread(target=worker, args=(e,), daemon=True) for e in dict.fromkeys(endpoints)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def summary(latency, planners, reference, cap_ms):
    """{planner: {"geomean_ms", "vs_<reference>", "timeouts"}} on the queries where every planner has a time."""
    keys = [k for k, row in latency.items() if all(p in row for p in planners + [reference])]
    out = {"queries": len(keys)}
    for p in planners + [reference]:
        if not keys:
            break
        logs = [math.log(max(latency[k][p], 1.0)) for k in keys]
        ratio = [math.log(max(latency[k][p], 1.0) / max(latency[k][reference], 1.0)) for k in keys]
        out[p] = {"geomean_ms": round(math.exp(np.mean(logs)), 2), f"vs_{reference}": round(math.exp(np.mean(ratio)), 4),
                  "timeouts": int(sum(latency[k][p] >= cap_ms for k in keys))}
    return out

