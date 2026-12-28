"""G-CARE's estimators (cset, wj, jsub) for a planner: the binaries and query files of src.pipeline.methods.gcare.

    python -m src.pipeline.evaluate.gcare --estimator wj --data <gcare_eval --out>/data/g --classes <...>/classes.npy \\
        --cache <graph cache> --type-predicate <IRI> --queries <queries.json of src.pipeline.evaluate> [--home DIR]

as the --worker command of `src.pipeline.evaluate plan --rounds`: every call starts the binary, which loads its graph,
so a call should hold the sub-queries of many queries. The settings (30 repetitions, ratio 0.03, seed 0) are those of
the accuracy runs. No estimate (None): a repetition timed out or failed, or a variable predicate. A constant or
predicate that is not in the graph gives 0 rows, without a call.
These times are not planning times: those are measured on the indexed versions (EVALUATION_PLAN E9).
"""
import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from src.pipeline.methods import gcare


class Gcare:
    def __init__(self, estimator, data, classes, cache, type_predicate, queries, home=None, workers=8,
                 timeout_ms=10000):
        from src.random_query_generation.statistics_based_generation.graph import load_graph
        self.s = gcare.settings({"gcare": {"timeout_ms": timeout_ms, **({"home": home} if home else {})}})
        self.estimator, self.data, self.workers = estimator, Path(data).resolve(), workers
        stamp = json.loads((gcare.build_dir(self.s) / "STAMP.json").read_text())
        if "gcare-shard-workers.patch" not in stamp["patches"]:
            raise RuntimeError(f"{gcare.build_dir(self.s)} was built without gcare-shard-workers.patch")
        graph = load_graph(None, cache)
        self.converter = gcare.QueryConverter(graph, np.load(classes), gcare.predicate_id(graph, type_predicate))
        # the constants of the whole block at once: on a dictionary-encoded graph a look-up reads all its terms
        patterns = [gcare.split_pattern(p) for r in json.loads(Path(queries).read_text()) for p in r["patterns"]]
        self.converter.prepare({t for s, _, o in patterns for t in (s, o) if not t.startswith("?")})
        self.id = (f"gcare {estimator} {stamp['commit'][:7]}, {self.data}, ratio {self.s['ratio']}, "
                   f"{gcare.reps_for(self.s, estimator)} repetitions, seed {self.s['seed']}, {timeout_ms} ms")

    def run(self, texts):
        """G-CARE's query files -> [mean estimate or None]"""
        if not texts:
            return []
        shards = min(len(texts), 8 * self.workers)
        with tempfile.TemporaryDirectory(prefix="gcare_") as tmp:
            queries, out = Path(tmp) / "queries", Path(tmp) / "out"
            out.mkdir()
            for i, text in enumerate(texts):
                path = queries / f"{i % shards:04d}" / f"{i}.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            cmd = [gcare.binary(self.s, self.estimator), "-q", "-m", self.estimator, "-i", queries, "-d", self.data,
                   "-p", self.s["ratio"], "-n", gcare.reps_for(self.s, self.estimator), "-s", self.s["seed"], "-o", out]
            gcare._call(cmd, {**gcare._env(self.s), "GCARE_SHARD_WORKERS": str(self.workers)}, None)
            rows = {}
            for shard in sorted(p.name for p in queries.iterdir()):
                done = out / f"{shard}.done"
                if not done.exists() or "error" in json.loads(done.read_text()):
                    raise RuntimeError(f"{self.estimator}: a worker died: "
                                       f"{done.read_text() if done.exists() else 'no result'}")
                for name, r in gcare.parse_results(out / f"{shard}.txt").items():
                    failed = r["error"] is not None or r["est"] is None or r["est"] < 0       # -1: not supported
                    rows[int(Path(name).stem)] = None if failed else r["est"]
        if len(rows) != len(texts):
            raise RuntimeError(f"{self.estimator}: {len(rows)} results for {len(texts)} sub-queries")
        return [rows[i] for i in range(len(texts))]

    def estimate(self, batch):
        out, texts, places = [], [], []
        for _, patterns, masks in batch:
            terms, rows = [gcare.split_pattern(p) for p in patterns], []
            for m in masks:
                text, reason = self.converter.convert([t for i, t in enumerate(terms) if m >> i & 1], qid=len(texts))
                if reason is None:
                    places.append((rows, len(rows)))
                    texts.append(text)
                rows.append(0.0 if reason in ("unknown_constant", "unknown_predicate") else None)
            out.append(rows)
        for (rows, i), value in zip(places, self.run(texts)):
            rows[i] = value
        return out


def main():
    from src.pipeline.evaluate.worker import serve
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--estimator", required=True, choices=["cset", "wj", "jsub"])
    for name in ("data", "classes", "cache", "type-predicate", "queries"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--home", help="G-CARE's build, default: the pipeline's")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--timeout-ms", type=int, default=10000, help="per repetition")
    args = vars(parser.parse_args())

    def load():
        method = Gcare(**args)
        return method.id, method.estimate
    serve(load)


if __name__ == "__main__":
    main()
