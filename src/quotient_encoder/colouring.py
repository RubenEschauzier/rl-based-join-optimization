"""Quasi-stable colouring of the data graph (Kayali & Suciu, VLDB 2023), as a budgeted supernode assignment.

    python -m src.quotient_encoder.colouring --config <yaml> --colours 2141 --out <entity_colour.npy>

A colouring is q-stable when, for every colour i, feature f = (predicate, direction) and colour j, the
members of i differ by at most q in their number of f-neighbours in j. Here the difference is taken on
log1p of the count (degrees are heavy-tailed; a member without such neighbours counts 0), so a colour
that mixes entities with and without f into j is maximally unstable.

Greedy refinement from a single colour: every round, the colours with the largest error are split at the
midpoint of their worst (f, j) spread, up to a quarter of the current colours per round (at least 16),
until the budget is reached or every colour is stable.
"""
from __future__ import annotations

import argparse
import time

import numpy as np


def _log(start, message):
    print(f"[qsc] {message} ({time.perf_counter() - start:.0f}s)", flush=True)


def incidence_events(graph):
    """(e, f, u) for every edge seen from both ends: f = p for e -p-> u, f = P + p for u -p-> e."""
    n, P = graph.n_entities, graph.n_predicates
    es = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.out_ptr))
    eo = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.in_ptr))
    e = np.concatenate([es, eo])
    f = np.concatenate([graph.out_p.astype(np.int64), P + graph.in_p.astype(np.int64)])
    u = np.concatenate([graph.out_o.astype(np.int64), graph.in_s.astype(np.int64)])
    return e, f, u


def refine_round(e, f, u, colour, K, F, max_splits):
    """One round: errors of every (i, f, j), split the worst colours. Returns (colour, K, errors of split, max error)."""
    n_members = np.bincount(colour, minlength=K)
    keys, counts = np.unique((e * F + f) * K + colour[u], return_counts=True)
    row_e = keys // (F * K)
    row_fj = keys % (F * K)                                     # f * K + j
    lc = np.log1p(counts.astype(np.float64))
    g = colour[row_e] * (F * K) + row_fj                        # (i, f, j)
    groups, inv, n_rows = np.unique(g, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    gmax = np.full(len(groups), -np.inf)
    gmin = np.full(len(groups), np.inf)
    np.maximum.at(gmax, inv, lc)
    np.minimum.at(gmin, inv, lc)
    g_colour = groups // (F * K)
    gmin = np.where(n_rows < n_members[g_colour], 0.0, gmin)    # members without such neighbours count 0
    err = gmax - gmin
    # worst (f, j) per colour
    order = np.lexsort((-err, g_colour))
    first = np.r_[True, g_colour[order][1:] != g_colour[order][:-1]]
    best = order[first]
    best = best[err[best] > 0]
    worst_error = float(err[best].max()) if len(best) else 0.0
    best = best[np.argsort(-err[best], kind="stable")][:max_splits]
    if not len(best):
        return colour, K, np.zeros(0), 0.0
    # split: members above the midpoint of the worst spread get a new colour
    new_id = np.full(len(groups), -1, dtype=np.int64)
    new_id[best] = K + np.arange(len(best))
    threshold = (gmax + gmin) / 2
    move = (new_id[inv] >= 0) & (lc > threshold[inv])
    colour = colour.copy()
    colour[row_e[move]] = new_id[inv[move]]
    return colour, K + len(best), err[best], worst_error


def quasi_stable_colouring(graph, colours, start=None):
    start = start or time.perf_counter()
    e, f, u = incidence_events(graph)
    F = 2 * graph.n_predicates
    present = np.zeros(graph.n_entities, dtype=bool)
    present[e] = True
    colour = np.zeros(graph.n_entities, dtype=np.int64)
    colour[~present] = 1                                         # entities without triples keep their own colour
    K = 1 + int((~present).any())
    history = []
    while K < colours:
        max_splits = min(colours - K, max(16, K // 4))
        colour, K_new, split_err, worst = refine_round(e, f, u, colour, K, F, max_splits)
        history.append((K_new, worst))
        _log(start, f"{K_new:,} colours, max error before split {worst:.3f}, split {len(split_err)} "
                    f"(error {split_err.min() if len(split_err) else 0:.3f}..{worst:.3f})")
        if K_new == K:
            break
        K = K_new
    return colour, history


def main():
    import yaml
    from pathlib import Path
    from src.random_query_generation.statistics_based_generation.generate import load_generation_config
    from src.random_query_generation.statistics_based_generation.graph import load_graph
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--colours", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    gen = load_generation_config(cfg["index"]["generation_config"])
    graph = load_graph(gen.ntriples, gen.cache_directory)
    colour, history = quasi_stable_colouring(graph, args.colours)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, colour.astype(np.int32))
    np.save(str(args.out).replace(".npy", "_history.npy"), np.array(history))


if __name__ == "__main__":
    main()
