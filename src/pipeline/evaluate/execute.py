"""Latency of plans on QLever: every distinct plan of a query, 3 runs, 30 s timeout.

- All runs of a query go to one endpoint, also after a restart and for methods added later: differences between nodes
  stay out of the ratios between plans.
- A run that fails keeps its reason: timeout, memory, crash (the endpoint went down twice on it) or error. For latency
  each counts as the timeout. After a failed run the plan is not repeated.
- exec.jsonl is the cache for all methods and planners: a plan that is already there (children in any order) is not run
  again, its times and intermediate results are reused.
- The first finished run also gives the join sizes: `cout`, the sum of all join results (C_out, the final result
  included), and `rows` per sub-query. cout is None when QLever skipped a join because its other input was empty.
- An endpoint that stays away is dropped: its unfinished query starts over on another one.
- QLever keeps its last result whatever the cache size; a small query before every run replaces it.
"""
import json
import random
import threading
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import requests

NATIVE = "native"                                      # QLever's own plan
OK, TIMEOUT, MEMORY, CRASH, ERROR = "ok", "timeout", "memory", "crash", "error"


class EndpointDown(Exception):
    pass


def failure(text):
    try:
        text = str(json.loads(text).get("exception") or text)
    except (ValueError, AttributeError):
        pass
    low = text.lower()
    kind = (MEMORY if "tried to allocate" in low or "memory" in low else
            TIMEOUT if "timed out" in low or "timeout" in low or "cancelled" in low else ERROR)
    return kind, text[:300]


def sparql(tree, patterns):
    from src.supervised_value_estimation.amortized_dp import bushy
    from src.supervised_value_estimation.amortized_dp.online.runtime_tree import bushy_sparql
    if tree == NATIVE:
        return "SELECT * WHERE {\n" + "\n".join(f"  {p}" for p in patterns) + "\n}"
    return bushy_sparql(bushy.from_json(json.loads(tree)), patterns)


def join_sizes(runtime, tree, patterns):
    """-> {cout, rows} of a finished run; rows None when the joins cannot be matched to the plan's (QLever's own plan
    is only checked for its scans)."""
    from src.supervised_value_estimation.amortized_dp import bushy
    from src.supervised_value_estimation.amortized_dp.online.plan_quality import tree_join_cout
    from src.supervised_value_estimation.amortized_dp.online.runtime_tree import parse_bushy_execution
    cout = tree_join_cout(runtime)
    masks = None if tree == NATIVE else bushy.internal_masks(bushy.from_json(json.loads(tree)))
    seen = parse_bushy_execution(runtime, masks or [], patterns)
    full = (1 << len(patterns)) - 1
    matched = seen["aligned"] if masks else seen["n_join_nodes"] == len(patterns) - 1 and full in seen["rows"]
    return {"cout": cout, "rows": seen["rows"] if matched else None}


class Endpoint:
    def __init__(self, url, timeout_s, recover_s=120):
        self.url, self.timeout_s, self.recover_s = url, timeout_s, recover_s
        self.session, self.dummy = requests.Session(), None

    def _post(self, text, **params):
        # bytes: requests sends a str as Latin-1, which breaks other literals
        return self.session.post(self.url, params=params, data=text.encode("utf-8"), timeout=self.timeout_s + 30,
                                 headers={"Accept": "application/qlever-results+json",
                                          "Content-Type": "application/sparql-query; charset=utf-8"})

    def _evict(self):
        from src.supervised_value_estimation.amortized_dp.online.true_cardinalities import eviction_query
        if self.dummy is None:
            self.dummy = eviction_query(self.session, self.url)
        self._post(self.dummy).raise_for_status()

    def _ready(self):
        """Evicts the last result; waits for an endpoint that is away."""
        end = time.time() + self.recover_s
        while True:
            try:
                return self._evict()
            except requests.RequestException as error:
                if time.time() >= end:
                    raise EndpointDown(f"{self.url}: {error}") from error
                time.sleep(min(2.0, self.recover_s / 10))

    def run(self, text):
        """-> ({outcome, exec_ms, planning_ms, error}, QLever's runtime tree or None)"""
        for _ in range(2):
            self._ready()
            try:
                r = self._post(text, timeout=f"{self.timeout_s}s", send=0)
            except requests.Timeout as error:
                return {"outcome": TIMEOUT, "exec_ms": None, "planning_ms": None, "error": str(error)[:300]}, None
            except requests.RequestException as error:
                last = str(error)[:300]
                continue
            if r.status_code != 200:
                kind, message = failure(r.text)
                return {"outcome": kind, "exec_ms": None, "planning_ms": None, "error": message}, None
            info = r.json().get("runtimeInformation") or {}
            runtime = info.get("query_execution_tree") or {}
            ms = runtime.get("total_time")
            planning = (info.get("meta") or {}).get("time_query_planning")
            return {"outcome": ERROR if ms is None else OK, "exec_ms": None if ms is None else float(ms),
                    "planning_ms": None if planning is None else float(planning),
                    "error": "no execution time in the answer" if ms is None else None}, runtime
        self._ready()                                   # away for good: not the query's fault
        return {"outcome": CRASH, "exec_ms": None, "planning_ms": None, "error": last}, None


class Executor:
    def __init__(self, path, endpoints, timeout_s=30, repeats=3, recover_s=120):
        self.path, self.urls = Path(path), list(dict.fromkeys(e.rstrip("/") for e in endpoints))
        self.timeout_s, self.repeats, self.recover_s = timeout_s, repeats, recover_s
        self.home, self.runs, self.lock = {}, {}, threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            text = self.path.read_bytes()
            whole = text[:text.rfind(b"\n") + 1]
            if len(whole) < len(text):
                with open(self.path, "r+b") as f:
                    f.truncate(len(whole))
            for line in whole.decode().splitlines():
                self._remember(json.loads(line))

    def _remember(self, r):
        if r["timeout"] != self.timeout_s:
            raise ValueError(f"{self.path} has runs with a timeout of {r['timeout']} s, not {self.timeout_s} s")
        if self.home.get(r["key"]) != r["endpoint"]:    # moved: the runs on the endpoint before do not count
            self.home[r["key"]], self.runs[r["key"]] = r["endpoint"], {}
        if r.get("rows"):
            r["rows"] = {int(m): v for m, v in r["rows"].items()}
        self.runs[r["key"]].setdefault(r["tree"], {})[r["repeat"]] = r

    def _todo(self, key, trees, repeat):
        have = self.runs.get(key, {})
        done = lambda t: have.get(t, {})
        return [t for t in trees if repeat not in done(t)
                and all(k in done(t) and done(t)[k]["outcome"] == OK for k in range(repeat))]

    def _open(self, key, trees):
        return any(self._todo(key, trees, k) for k in range(self.repeats))

    def _run_query(self, endpoint, key, patterns, trees):
        with self.lock:
            if self.home.get(key) != endpoint.url:
                self.home[key], self.runs[key] = endpoint.url, {}
        for repeat in range(self.repeats):
            todo = self._todo(key, trees, repeat)
            random.Random(f"{key} {repeat}").shuffle(todo)
            for tree in todo:
                run, runtime = endpoint.run(sparql(tree, patterns))
                r = {"key": key, "tree": tree, "repeat": repeat, "endpoint": endpoint.url, "timeout": self.timeout_s, **run}
                if repeat == 0 and run["outcome"] == OK:
                    r.update(join_sizes(runtime, tree, patterns))
                with self.lock:
                    self._remember(r)
                    with open(self.path, "a") as f:
                        f.write(json.dumps(r) + "\n")

    def run(self, plans, log=print):
        """plans {key: (patterns, [trees])} -> the keys left unfinished because no endpoint was left for them."""
        shared, own = deque(), {u: deque() for u in self.urls}
        for key, (patterns, trees) in plans.items():
            job = (key, patterns, list(dict.fromkeys(trees)))
            if self._open(key, job[2]):
                own.get(self.home.get(key), shared).append(job)
        jobs = list(shared)
        random.Random(0).shuffle(jobs)
        shared = deque(jobs)
        left = {"n": len(shared) + sum(map(len, own.values()))}
        total, start, problems = left["n"], time.time(), []
        log(f"{len(plans)} queries, {total} to run on {len(self.urls)} endpoints")

        def work(url):
            endpoint = Endpoint(url, self.timeout_s, self.recover_s)
            while True:
                with self.lock:
                    if not left["n"] or problems:
                        return
                    queue = own[url] or shared
                    job = queue.popleft() if queue else None
                if job is None:                         # another endpoint may still hand its query back
                    time.sleep(0.2)
                    continue
                try:
                    self._run_query(endpoint, *job)
                except EndpointDown as error:
                    with self.lock:
                        shared.extend([job, *own[url]])
                        own[url].clear()
                    log(f"dropped {error}")
                    return
                except Exception as error:              # a bug, not a failed run: stop and show it
                    problems.append(error)
                    return
                with self.lock:
                    left["n"] -= 1
                    if left["n"] % 100 == 0:
                        log(f"{total - left['n']}/{total} queries ({time.time() - start:.0f} s)")
        threads = [threading.Thread(target=work, args=(u,), daemon=True) for u in self.urls]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if problems:
            raise problems[0]
        return [job[0] for job in shared]

    def result(self, key, tree):
        """(median ms, outcome); a failed run counts as the timeout. None if the plan did not run."""
        runs = self.runs.get(key, {}).get(tree)
        if not runs:
            return None
        ms = [r["exec_ms"] if r["outcome"] == OK else 1e3 * self.timeout_s for r in runs.values()]
        return float(np.median(ms)), next((r["outcome"] for r in runs.values() if r["outcome"] != OK), OK)

    def cout(self, key, tree):
        """The plan's measured total of intermediate results, None if unknown (failed, not run, a skipped join)."""
        return self.runs.get(key, {}).get(tree, {}).get(0, {}).get("cout")

    def noise(self, floor_ms=100.0):
        """max / min over the repeats of every plan with a median above the floor."""
        out = []
        for trees in self.runs.values():
            for runs in trees.values():
                ms = [r["exec_ms"] for r in runs.values() if r["outcome"] == OK]
                if len(ms) == self.repeats > 1 and np.median(ms) >= floor_ms:
                    out.append(max(ms) / max(min(ms), 1.0))
        return np.array(out)

    def outcomes(self, pairs):
        return Counter((self.result(k, t) or (None, "not run"))[1] for k, t in pairs)
