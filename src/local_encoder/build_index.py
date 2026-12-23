"""Everything the local encoder needs from the data graph, in bounded memory (paper/LOCAL_HUB_ENCODER_SPEC.md).

    python -m src.local_encoder.build_index --graph <graph.npz or graph/> --out DIR --budgets 10000 20000 50000 200000

Files in DIR:
  cells.npz, set_signatures.npy, entity_cell.npy   characteristic sets and degree buckets (blocks.py)
  pred_pairs.npz                                   sparse predicate-pair statistics (quotient_pass.py)
  moments/                                         exact moments for planning (moment_store.py)
  blocks_<budget>/                                 the index directory of a run with that block budget:
    quotient_graph.npz, entity_super.npy, hub_rows.npz, pred_pairs.npz (a link to the shared file)
Finished stages are skipped on a rerun; summary.json holds their sizes and run times.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from src.local_encoder.blocks import Cells, nested_blocks, scan_cells, write_entity_blocks, write_entity_cells
from src.local_encoder.graph import open_graph
from src.local_encoder.hub_rows import R_MAX, write_hub_rows
from src.local_encoder.moment_store import write_moments
from src.local_encoder.passes import CHUNK_EDGES, log
from src.local_encoder.quotient_pass import predicate_pairs, quotient_graph


class Stages:
    def __init__(self, path, settings):
        self.path = Path(path)
        self.done = json.loads(self.path.read_text()) if self.path.exists() else {"settings": settings}
        if self.done["settings"] != settings:
            raise ValueError(f"{path} was built with {self.done['settings']}, not {settings}")

    def run(self, name, function):
        """function() -> dict of results, unless the stage has finished before."""
        if name in self.done:
            log(f"{name}: done before")
            return
        log(name)
        start = time.perf_counter()
        result = function() or {}
        rss = {f"peak_gb_{who}": resource.getrusage(code).ru_maxrss / 2 ** 20
               for who, code in (("main", resource.RUSAGE_SELF), ("worker", resource.RUSAGE_CHILDREN))}
        self.done[name] = {**result, "seconds": time.perf_counter() - start, **rss}
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.done, indent=2))
        os.replace(temporary, self.path)
        log(f"{name}: {self.done[name]}")


def build_index(graph, out, budgets, D=1024, D_min=256, r_max=R_MAX, workers=None, chunk_edges=CHUNK_EDGES):
    """D: hub threshold of the stored moments; D_min: the smallest threshold a run can train or index with."""
    workers = workers or os.cpu_count() // 2
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stages = Stages(out / "summary.json", {"graph": str(graph), "D": D, "D_min": D_min, "r_max": r_max})
    g = open_graph(graph)
    options = dict(workers=workers, chunk_edges=chunk_edges)
    log(f"{g.n_entities:,} entities, {len(g.out_p):,} triples, largest degree {g.deg.max():,}, {workers} workers")

    def characteristic_sets():
        cells, sig = scan_cells(g, **options)
        cells.save(out / "cells.npz")
        np.save(out / "set_signatures.npy", sig)
        write_entity_cells(g, cells, sig, out / "entity_cell.npy", **options)
        return {"sets": len(sig), "cells": len(cells.members), "set_features": int(cells.set_ptr[-1])}

    stages.run("characteristic_sets", characteristic_sets)
    cells = Cells.load(out / "cells.npz")

    def blocks():
        for budget, block_of_cell in nested_blocks(cells, budgets).items():
            directory = out / f"blocks_{budget}"
            directory.mkdir(exist_ok=True)
            np.save(directory / "block_of_cell.npy", block_of_cell)

    def quotient(directory):
        block_of_cell = np.load(directory / "block_of_cell.npy")
        write_entity_blocks(np.load(out / "entity_cell.npy", mmap_mode="r"), block_of_cell,
                            directory / "entity_super.npy", workers)
        block = np.load(directory / "entity_super.npy", mmap_mode="r")
        if not (directory / "pred_pairs.npz").is_symlink():
            (directory / "pred_pairs.npz").symlink_to("../pred_pairs.npz")
        return quotient_graph(g, cells, block_of_cell, block, directory, **options)

    def hubs(directory):
        block = np.load(directory / "entity_super.npy", mmap_mode="r")
        rows = write_hub_rows(g, D_min, block, directory / "hub_rows.npz", r_max=r_max, **options)
        return {"hubs": len(rows.entity), "rows": len(rows.feat)}

    stages.run("blocks " + " ".join(map(str, sorted(budgets))), blocks)
    stages.run("predicate_pairs", lambda: predicate_pairs(g, out / "pred_pairs.npz", **options))
    stages.run("moments", lambda: write_moments(g, D, out / "moments", **options))
    for budget in sorted(budgets):
        directory = out / f"blocks_{budget}"
        stages.run(f"quotient {budget}", lambda: quotient(directory))
        stages.run(f"hub_rows {budget}", lambda: hubs(directory))
    return stages.done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[10_000, 20_000, 50_000, 200_000])
    parser.add_argument("--D", type=int, default=1024, help="hub threshold of the stored moments")
    parser.add_argument("--D-min", type=int, default=256, help="smallest threshold for training or indexing")
    parser.add_argument("--r-max", type=int, default=R_MAX)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--chunk-edges", type=int, default=CHUNK_EDGES)
    args = parser.parse_args()
    build_index(args.graph, args.out, args.budgets, args.D, args.D_min, args.r_max, args.workers, args.chunk_edges)


if __name__ == "__main__":
    main()
