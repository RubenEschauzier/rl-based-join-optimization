"""evaluate_planners.run_on_endpoints against a fake QLever that, like the real one with a 0-byte cache, keeps its
most recent result: a repeat is served from the cache unless something else ran in between."""
import requests

from src.supervised_value_estimation.amortized_dp.online import evaluate_planners as ev


class _Response:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.text = body, status, ""

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code != 200:
            raise requests.HTTPError(str(self.status_code))


class _FakeQLever:
    def __init__(self):
        self.last, self.log = {}, []

    def session(self):
        server = self

        class Session:
            def get(self, endpoint, params=None, timeout=None):
                server.log.append(("get", params.get("cmd")))
                if params.get("cmd") == "clear-cache":
                    server.last.pop(endpoint, None)
                return _Response({})

            def post(self, endpoint, params=None, headers=None, data=None, timeout=None):
                server.log.append(("post", data))
                if data.startswith("SELECT ?s WHERE"):
                    return _Response({"results": {"bindings": [{"s": {"type": "uri", "value": "http://x/s1"}}]}})
                status = "cached_not_pinned" if server.last.get(endpoint) == data else "computed"
                server.last[endpoint] = data
                tree = {"cache_status": status, "total_time": 5, "result_rows": 1, "children": []}
                return _Response({"runtimeInformation": {"query_execution_tree": tree, "meta": {}},
                                  "time": {"total": "5ms"}, "results": {"bindings": [{"c": {"value": "1"}}]}})
        return Session()


def _run(monkeypatch, evict):
    server = _FakeQLever()
    monkeypatch.setattr(requests, "Session", server.session)
    jobs = [(("q", rep), "SELECT * WHERE { ?a <http://x/p> ?b . }") for rep in range(3)]
    results = ev.run_on_endpoints(jobs, ["http://e"], "secret", 10.0, evict)
    return [ev._any_cached(res["tree"]) for _, res in results], server.log


def test_without_eviction_a_repeat_is_cached(monkeypatch):
    cached, _ = _run(monkeypatch, "none")
    assert cached == [False, True, True]


def test_dummy_query_evicts_before_every_execution(monkeypatch):
    cached, log = _run(monkeypatch, "dummy")
    assert cached == [False, False, False]
    dummies = [d for kind, d in log if kind == "post" and d.startswith("SELECT (COUNT(*) AS ?c) WHERE { <http://x/s1> ?p ?o")]
    assert len(dummies) == 3 and not any(kind == "get" for kind, _ in log)      # no clear-cache, no token needed


def test_clear_cache_still_available(monkeypatch):
    cached, log = _run(monkeypatch, "clear-cache")
    assert cached == [False, False, False] and log.count(("get", "clear-cache")) == 3
