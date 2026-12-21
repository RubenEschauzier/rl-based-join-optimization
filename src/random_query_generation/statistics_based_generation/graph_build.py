"""Streaming build of the generator's graph for dumps too large for memory (PIPELINE_SPEC 4.1; WDBench: 1.25B
triples, ~350M terms).

graph.py's in-memory build keeps a dict of every term and lexsorts all triples at once. Here memory stays bounded:

1. parse: the dump is split in byte ranges, parsed in parallel. A term's 128-bit blake2b fingerprint gives a key
   (first 64 bits) and a check (last 64 bits). Per range, the (s, p, o) keys go to a temporary file and the
   distinct terms, with key and check, to run files partitioned by the key's top bits.
2. dictionary: per partition, the runs are sorted by key and deduplicated; one key with two different checks is a
   collision and stops the build. Entity id = rank of the key among all entity keys (partitions are key-ordered);
   predicates the same, separately. The term bytes are written in id order.
3. triples: keys -> ids by searchsorted, written to buckets by subject, by object and by predicate.
4. CSR: each bucket is sorted and deduplicated in memory and appended to the output arrays.

Output: a directory of raw arrays plus manifest.json, mapped read-only by `open_graph_dir` (np.memmap), so the
forked generator workers share the page cache. Arrays: out_ptr, out_p, out_o, in_ptr, in_p, in_s (DataGraph's
fields), pool_ptr, pool_s, pool_o (estimation.predicate_pools: every triple grouped by predicate, by (s, o)),
predicate_iris (= arange(P)), entity_data / entity_offsets, predicate_data / predicate_offsets, is_literal.

    python -m src.random_query_generation.statistics_based_generation.graph_build NT OUT_DIR [--tmp DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from src.random_query_generation.statistics_based_generation.graph import _TERM_BYTES

GRAPH_DIR = "graph"
MANIFEST = "manifest.json"
PARTITION_BITS = 6                 # 64 dictionary partitions by the key's top bits
CHUNK_BYTES = 1 << 27              # parse 128 MB at a time inside a range


# ---- helpers ----------------------------------------------------------------------------------------------------

def _fingerprints(terms):
    """(keys, checks) uint64 of byte-string terms."""
    digests = b"".join([hashlib.blake2b(t, digest_size=16).digest() for t in terms])
    both = np.frombuffer(digests, dtype=np.uint64).reshape(-1, 2)
    return both[:, 0].copy(), both[:, 1].copy()


def _byte_ranges(path, n):
    """n newline-aligned byte ranges covering the file."""
    size = os.path.getsize(path)
    cuts = [0]
    with open(path, "rb") as f:
        for i in range(1, n):
            f.seek(max(size * i // n, cuts[-1]))
            f.readline()
            cuts.append(min(f.tell(), size))
    cuts.append(size)
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def _append(path, array):
    with open(path, "ab") as f:
        f.write(np.ascontiguousarray(array).tobytes())


def _read(path, dtype):
    return np.fromfile(path, dtype=dtype) if Path(path).exists() else np.zeros(0, dtype)


def _partition(keys):
    return (keys >> np.uint64(64 - PARTITION_BITS)).astype(np.int64)


class _Writer:
    """Arrays appended to raw files in a directory, with their dtypes and lengths for the manifest."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.arrays = {}

    def append(self, name, array):
        array = np.asarray(array)
        entry = self.arrays.setdefault(name, {"dtype": array.dtype.str, "length": 0})
        if entry["dtype"] != array.dtype.str:
            raise TypeError(f"{name}: {array.dtype} appended to {entry['dtype']}")
        _append(self.directory / f"{name}.bin", array)
        entry["length"] += len(array)

    def finish(self, info):
        with open(self.directory / MANIFEST, "w") as f:
            json.dump({"arrays": self.arrays, **info}, f, indent=1)


def open_graph_dir(directory):
    """{name: read-only np.memmap} of a directory written by this module, and its manifest."""
    directory = Path(directory)
    manifest = json.loads((directory / MANIFEST).read_text())
    arrays = {}
    for name, entry in manifest["arrays"].items():
        if entry["length"] == 0:
            arrays[name] = np.zeros(0, dtype=np.dtype(entry["dtype"]))
        else:
            arrays[name] = np.memmap(directory / f"{name}.bin", dtype=np.dtype(entry["dtype"]), mode="r",
                                     shape=(entry["length"],))
    return arrays, manifest


# ---- 1. parse ---------------------------------------------------------------------------------------------------

def _parse_range(job):
    """Keys of the range's triples to tmp/triples_<i>.bin, its distinct terms to the partition runs."""
    path, index, start, end, tmp = job
    tmp = Path(tmp)
    n_triples, predicate_counts = 0, {}
    with open(path, "rb") as f:
        f.seek(start)
        rest = b""
        position = start
        while position < end or rest:
            chunk = f.read(min(CHUNK_BYTES, end - position)) if position < end else b""
            position += len(chunk)
            chunk = rest + chunk
            if position < end:
                cut = chunk.rfind(b"\n") + 1
                rest, chunk = chunk[cut:], chunk[:cut]
            else:
                rest = b""
            if not chunk.strip():
                continue
            terms = _TERM_BYTES.findall(chunk)
            if len(terms) % 3:
                raise ValueError(f"{path}: a chunk at byte {position} with {len(terms)} terms is not whole triples")
            n_triples += len(terms) // 3
            entity_terms = terms[0::3] + terms[2::3]
            predicate_terms = terms[1::3]
            ek, ec = _fingerprints(entity_terms)
            pk, pc = _fingerprints(predicate_terms)
            m = len(predicate_terms)
            triples = np.empty((m, 3), dtype=np.uint64)
            triples[:, 0], triples[:, 1], triples[:, 2] = ek[:m], pk, ek[m:]
            _append(tmp / f"triples_{index}.bin", triples)
            for k, c in zip(*np.unique(pk, return_counts=True)):
                predicate_counts[int(k)] = predicate_counts.get(int(k), 0) + int(c)
            for kind, keys, checks, words in (("e", ek, ec, entity_terms), ("p", pk, pc, predicate_terms)):
                keys, first = np.unique(keys, return_index=True)
                checks = checks[first]
                parts = _partition(keys) if kind == "e" else np.zeros(len(keys), np.int64)
                for part in np.unique(parts):
                    sel = np.flatnonzero(parts == part)
                    run = tmp / f"run_{kind}{part}_{index}"
                    lengths = np.array([len(words[first[i]]) for i in sel], dtype=np.int64)
                    _append(f"{run}.keys", keys[sel])
                    _append(f"{run}.checks", checks[sel])
                    _append(f"{run}.lengths", lengths)
                    with open(f"{run}.data", "ab") as out:
                        out.write(b"".join(words[first[i]] for i in sel))
    return index, n_triples, predicate_counts


# ---- 2. dictionary ----------------------------------------------------------------------------------------------

def _merge_partition(tmp, kind, part):
    """(sorted unique keys, their term bytes, offsets) of one partition, collisions checked."""
    keys, checks, lengths, data = [], [], [], []
    for run in sorted(Path(tmp).glob(f"run_{kind}{part}_*.keys")):
        stem = str(run)[:-len(".keys")]
        keys.append(_read(f"{stem}.keys", np.uint64))
        checks.append(_read(f"{stem}.checks", np.uint64))
        lengths.append(_read(f"{stem}.lengths", np.int64))
        data.append(np.fromfile(f"{stem}.data", dtype=np.uint8))
    if not keys:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint8), np.zeros(1, np.int64)
    keys, checks, lengths = np.concatenate(keys), np.concatenate(checks), np.concatenate(lengths)
    data = np.concatenate(data)
    starts = np.zeros(len(lengths), dtype=np.int64)
    np.cumsum(lengths[:-1], out=starts[1:])
    order = np.argsort(keys, kind="stable")
    keys, checks, lengths, starts = keys[order], checks[order], lengths[order], starts[order]
    new = np.ones(len(keys), dtype=bool)
    new[1:] = keys[1:] != keys[:-1]
    group = np.cumsum(new) - 1
    if np.any(checks != checks[new][group]):
        bad = int(np.flatnonzero(checks != checks[new][group])[0])
        raise RuntimeError(f"fingerprint collision in partition {kind}{part}: key {keys[bad]}")
    keys, lengths, starts = keys[new], lengths[new], starts[new]
    offsets = np.zeros(len(keys) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    # gather the term bytes in key order, a slice of keys at a time (the index is 8 bytes per byte gathered)
    out = np.empty(int(offsets[-1]), dtype=np.uint8)
    step = 1 << 20
    for a in range(0, len(keys), step):
        b = min(a + step, len(keys))
        index = (np.repeat(starts[a:b] - offsets[a:b], lengths[a:b])
                 + np.arange(offsets[a], offsets[b], dtype=np.int64))
        out[offsets[a]:offsets[b]] = data[index]
    return keys, out, offsets


# ---- 3. triples to buckets --------------------------------------------------------------------------------------

def _bucket_range(job):
    tmp, index, entity_keys_path, predicate_keys_path, bounds = job
    tmp = Path(tmp)
    entity_keys = np.load(entity_keys_path, mmap_mode="r")
    predicate_keys = np.load(predicate_keys_path)
    triples = np.fromfile(tmp / f"triples_{index}.bin", dtype=np.uint64).reshape(-1, 3)
    s = np.searchsorted(entity_keys, triples[:, 0]).astype(np.int32)
    p = np.searchsorted(predicate_keys, triples[:, 1]).astype(np.int16)
    o = np.searchsorted(entity_keys, triples[:, 2]).astype(np.int32)
    del triples
    for name, key, cuts in (("out", s, bounds["entity"]), ("in", o, bounds["entity"]), ("pool", p, bounds["pool"])):
        bucket = np.searchsorted(cuts, key, side="right") - 1
        order = np.argsort(bucket, kind="stable")
        counts = np.bincount(bucket, minlength=len(cuts) - 1)
        ends = np.cumsum(counts)
        for b in np.flatnonzero(counts):
            sel = order[ends[b] - counts[b]:ends[b]]
            stem = tmp / f"bucket_{name}{b}_{index}"
            _append(f"{stem}.s", s[sel])
            _append(f"{stem}.p", p[sel])
            _append(f"{stem}.o", o[sel])
    (tmp / f"triples_{index}.bin").unlink()
    return index


def _load_bucket(tmp, name, b):
    parts = sorted(Path(tmp).glob(f"bucket_{name}{b}_*.s"))
    out = []
    for column, dtype in (("s", np.int32), ("p", np.int16), ("o", np.int32)):
        arrays = [_read(str(f)[:-2] + f".{column}", dtype) for f in parts]
        out.append(np.concatenate(arrays) if arrays else np.zeros(0, dtype))
    return out


def _dedup_sorted(*columns):
    """Rows of lexicographically sorted columns, each distinct row once."""
    new = np.ones(len(columns[0]), dtype=bool)
    if len(new) > 1:
        new[1:] = np.zeros(len(new) - 1, dtype=bool)
        for c in columns:
            new[1:] |= c[1:] != c[:-1]
    return [c[new] for c in columns]


# ---- driver -----------------------------------------------------------------------------------------------------

def build_graph_dir(ntriples_path, out_dir, tmp_dir=None, workers=None, ranges=None, entity_buckets=64,
                    log=print):
    """Build `out_dir` (see the module docstring) from an N-Triples file."""
    start = time.perf_counter()
    final_dir = Path(out_dir)
    if final_dir.exists():
        raise FileExistsError(f"{final_dir} exists; remove it to rebuild")
    out_dir = final_dir.with_name(final_dir.name + ".partial")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp = Path(tmp_dir or str(final_dir) + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    jobs = _byte_ranges(ntriples_path, ranges or max(workers, os.path.getsize(ntriples_path) // (1 << 30)))
    context = multiprocessing.get_context("fork")

    # 1. parse
    n_read, predicate_counts = 0, {}
    with context.Pool(workers) as pool:
        for _, n, counts in pool.imap_unordered(
                _parse_range, [(str(ntriples_path), i, a, b, str(tmp)) for i, (a, b) in enumerate(jobs)]):
            n_read += n
            for k, c in counts.items():
                predicate_counts[k] = predicate_counts.get(k, 0) + c
    log(f"parsed {n_read:,} triples in {len(jobs)} ranges ({time.perf_counter() - start:.0f}s)")

    # 2. dictionary
    writer = _Writer(out_dir)
    entity_keys, entity_offset_base, n_literal = [], 0, 0
    writer.append("entity_offsets", np.zeros(1, np.int64))
    for part in range(1 << PARTITION_BITS):
        keys, data, offsets = _merge_partition(tmp, "e", part)
        if len(keys) == 0:
            continue
        entity_keys.append(keys)
        writer.append("entity_data", data)
        writer.append("entity_offsets", offsets[1:] + entity_offset_base)
        is_literal = data[offsets[:-1]] == ord('"')
        n_literal += int(is_literal.sum())
        writer.append("is_literal", is_literal)
        entity_offset_base += int(offsets[-1])
    entity_keys = np.concatenate(entity_keys)
    np.save(tmp / "entity_keys.npy", entity_keys)
    predicate_keys, pdata, poffsets = _merge_partition(tmp, "p", 0)
    np.save(tmp / "predicate_keys.npy", predicate_keys)
    writer.append("predicate_data", pdata)
    writer.append("predicate_offsets", poffsets)
    n_entities, n_predicates = len(entity_keys), len(predicate_keys)
    if n_predicates >= 1 << 15 or n_entities >= 1 << 31:
        raise ValueError(f"{n_predicates} predicates / {n_entities} entities do not fit int16 / int32 ids")
    del entity_keys
    for run in tmp.glob("run_*"):
        run.unlink()
    log(f"dictionary: {n_entities:,} entities ({n_literal:,} literals), {n_predicates:,} predicates "
        f"({time.perf_counter() - start:.0f}s)")

    # 3. buckets: entities in equal id ranges, predicates in ranges of about equal triple counts
    entity_cuts = np.linspace(0, n_entities, entity_buckets + 1).astype(np.int64)
    entity_cuts[-1] = n_entities
    # predicate ranges of about one entity bucket's triples each (a larger predicate gets a bucket alone)
    triples_per_predicate = np.zeros(n_predicates, dtype=np.int64)
    keys = np.fromiter(predicate_counts.keys(), dtype=np.uint64, count=len(predicate_counts))
    triples_per_predicate[np.searchsorted(predicate_keys, keys)] = np.fromiter(predicate_counts.values(), np.int64)
    target, pool_cuts, acc = max(1, n_read // entity_buckets), [0], 0
    for p in range(n_predicates):
        if acc and acc + triples_per_predicate[p] > target:
            pool_cuts.append(p)
            acc = 0
        acc += int(triples_per_predicate[p])
    pool_cuts = np.array(pool_cuts + [n_predicates], dtype=np.int64)
    bounds = {"entity": entity_cuts, "pool": pool_cuts}
    with context.Pool(workers) as pool:
        list(pool.imap_unordered(_bucket_range, [(str(tmp), i, str(tmp / "entity_keys.npy"),
                                                  str(tmp / "predicate_keys.npy"), bounds)
                                                 for i in range(len(jobs))]))
    log(f"bucketed ({time.perf_counter() - start:.0f}s)")

    # 4. CSR per bucket
    n_triples = None
    for name, key_col, a_col, b_col, cuts, n_keys in (("out", 0, 1, 2, entity_cuts, n_entities),
                                                      ("in", 2, 1, 0, entity_cuts, n_entities),
                                                      ("pool", 1, 0, 2, pool_cuts, n_predicates)):
        ptr_name, a_name, b_name = {"out": ("out_ptr", "out_p", "out_o"), "in": ("in_ptr", "in_p", "in_s"),
                                    "pool": ("pool_ptr", "pool_s", "pool_o")}[name]
        writer.append(ptr_name, np.zeros(1, np.int64))
        total = 0
        for b in range(len(cuts) - 1):
            cols = _load_bucket(tmp, name, b)
            key, a, c = cols[key_col], cols[a_col], cols[b_col]
            order = np.lexsort((c, a, key))
            key, a, c = _dedup_sorted(key[order], a[order], c[order])
            counts = np.bincount(key.astype(np.int64) - cuts[b], minlength=int(cuts[b + 1] - cuts[b]))
            writer.append(ptr_name, np.cumsum(counts) + total)
            writer.append(a_name, a)
            writer.append(b_name, c)
            total += len(key)
            for f in Path(tmp).glob(f"bucket_{name}{b}_*"):
                f.unlink()
        if n_triples is not None and total != n_triples:
            raise RuntimeError(f"{name}: {total} triples, expected {n_triples}")
        n_triples = total
    writer.append("predicate_iris", np.arange(n_predicates, dtype=np.int64))
    writer.finish({"source": str(ntriples_path), "triples_read": n_read, "triples": n_triples,
                   "entities": n_entities, "literals": n_literal, "predicates": n_predicates,
                   "seconds": round(time.perf_counter() - start, 1)})
    shutil.rmtree(tmp)
    out_dir.rename(final_dir)
    out_dir = final_dir
    log(f"graph: {n_triples:,} triples ({n_read - n_triples:,} duplicates dropped), {n_entities:,} entities, "
        f"{n_predicates:,} predicates ({time.perf_counter() - start:.0f}s) -> {out_dir}")
    return out_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("ntriples")
    parser.add_argument("out_dir")
    parser.add_argument("--tmp", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--ranges", type=int, default=None)
    args = parser.parse_args(argv)
    build_graph_dir(args.ntriples, args.out_dir, args.tmp, args.workers, args.ranges,
                    log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    sys.exit(main())
