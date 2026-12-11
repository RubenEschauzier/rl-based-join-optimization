"""Subset counts shared across runs (memoisation on disk).

A count is deterministic: the same query's subset has the same number of rows in every run. A run that loads the
memo never sends a subset counted before to QLever. Besides the time, this keeps a count from running again right
after itself on an endpoint, where QLever would serve it from its single cached result (work of 2026-11-20) and a
timeout would mean something else.

File: pickle {query key: {"patterns": [triple pattern, ...], "counts": {subset mask: rows}}}. Only successful counts
are kept: a failure depends on the run's count timeout. The masks index the patterns, so a query whose patterns
come in another order is not taken from the memo (and replaces its entry when saved). Saving merges with the file as
it is on disk (other runs may have added to it), under a lock, and replaces it atomically.
"""
from __future__ import annotations

import fcntl
import os
import pickle
from pathlib import Path


class CountMemo:
    def __init__(self, path):
        self.path = Path(path)
        self.table = self._read()
        self.patterns = {}                               # query key -> patterns of the queries this run counted

    def _read(self):
        if not self.path.exists():
            return {}
        with open(self.path, "rb") as f:
            return pickle.load(f)

    def __len__(self):
        return sum(len(entry["counts"]) for entry in self.table.values())

    def known(self, key, patterns):
        """{mask: rows} memoised for this query (empty if none, or if its patterns differ)."""
        self.patterns[key] = list(patterns)
        entry = self.table.get(key)
        if entry is None or entry["patterns"] != list(patterns):
            return {}
        return dict(entry["counts"])

    def save(self, counts):
        """Adds this run's successful counts {key: {mask: rows or None}} of the queries seen through known()."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_name(self.path.name + ".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            table = self._read()
            for key, patterns in self.patterns.items():
                done = {m: c for m, c in counts.get(key, {}).items() if c is not None}
                if not done:
                    continue
                entry = table.get(key)
                if entry is None or entry["patterns"] != patterns:
                    entry = table[key] = {"patterns": patterns, "counts": {}}
                entry["counts"].update(done)
            temporary = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
            with open(temporary, "wb") as f:
                pickle.dump(table, f)
            os.replace(temporary, self.path)
            self.table = table
