"""An estimator in a process of its own (GNCE and FICE have their own environments), over stdin / stdout as JSON lines.

    in the method's environment:    serve(load), load() -> (id, estimate)
    in the evaluation:              Worker(command).estimate(batch)

batch = [(key, patterns, masks)], one entry per query; the answer has one list of rows per entry, None = no estimate.
`id` names the model behind the estimates (its checkpoint): cached estimates belong to it. The time of an answer is
measured in the worker, so it leaves out the protocol. Standard library only: it is imported in foreign environments.
"""
import json
import os
import subprocess
import sys
import time


def serve(load):
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)                                     # whatever the method prints goes to stderr, not into the protocol
    name, estimate = load()
    print(json.dumps({"id": name}), file=out, flush=True)
    for line in sys.stdin:
        batch = json.loads(line)
        start = time.perf_counter()
        try:
            rows = [[None if v is None else float(v) for v in r] for r in estimate(batch)]
            answer = {"rows": rows, "ms": 1e3 * (time.perf_counter() - start)}
        except Exception as error:
            answer = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(answer), file=out, flush=True)


class Worker:
    def __init__(self, command, cwd=None, env=None):
        self.process = subprocess.Popen([str(c) for c in command], cwd=cwd, env={**os.environ, **(env or {})},
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.id, self.ms = self._read()["id"], None

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"the estimator's worker stopped (exit code {self.process.wait()}), see its output above")
        answer = json.loads(line)
        if "error" in answer:
            raise RuntimeError(f"the estimator's worker failed: {answer['error']}")
        return answer

    def estimate(self, batch):
        self.process.stdin.write(json.dumps(batch) + "\n")
        self.process.stdin.flush()
        answer = self._read()
        self.ms = answer["ms"]
        return answer["rows"]

    def close(self):
        self.process.stdin.close()
        self.process.wait()
