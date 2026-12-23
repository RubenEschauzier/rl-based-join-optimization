"""Exact local graphs with edge inputs and computed moments (paper/LOCAL_HUB_ENCODER_SPEC.md, sections 2-3).

Degrees and moments are raw counts; the model applies log1p.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.local_encoder.graph import GraphView, edge_chunks, edges_at, feature_degree

# Node roles. Only CENTRE and LIGHT nodes are expanded; HUB and COLLAPSED are the distance-1 nodes that are not.
CENTRE, LIGHT, HUB, COLLAPSED, OUTER = range(5)


@dataclass
class LocalGraphBatch:
    """B local graphs as one block-diagonal graph.

    Nodes are sorted by (graph, entity id), edges and moments by (node, feature). An edge (u, f, v) means that v is an
    f-neighbour of the expanded node u.
    """
    centre: np.ndarray          # [B] node index
    node_id: np.ndarray         # [N] entity id
    node_graph: np.ndarray      # [N]
    node_role: np.ndarray       # [N]
    node_deg: np.ndarray        # [N] total degree
    edge_src: np.ndarray        # [E] node index of u
    edge_dst: np.ndarray        # [E] node index of v
    edge_feat: np.ndarray       # [E]
    edge_df: np.ndarray         # [E] d_f(u)
    edge_drev: np.ndarray       # [E] d_{rev f}(v)
    mom_node: np.ndarray        # [R] node index of u
    mom_feat: np.ndarray        # [R]
    mom: np.ndarray             # [R, 6] see group_moments
    graph_edges: np.ndarray     # [B]
    graph_mass_bound: np.ndarray  # [B] local_graph_sizes of the centre, before truncation
    n_collapsed: np.ndarray     # [B]
    D: int                      # hub threshold


def hub_mask(g: GraphView, D):
    return g.deg > D


def centres_of(g: GraphView, D):
    """All entities that get a local graph: neither literal nor hub."""
    return np.flatnonzero(~g.is_literal & ~hub_mask(g, D))


def local_graph_sizes(g: GraphView, D, entities=None, chunk_edges=20_000_000):
    """Upper bound on the local graph edges of the entities (default all): a neighbour counts once per edge that
    reaches it."""
    entities = np.arange(g.n_entities) if entities is None else np.asarray(entities)
    sizes = g.deg[entities].copy()
    for a, b in edge_chunks(g.deg[entities], chunk_edges):
        pos, _, v = edges_at(g, entities[a:b])
        sizes[a:b] += _light_mass(pos, g.deg[v], D, b - a)
    return sizes


def entity_moments(g: GraphView, entities, chunk_edges=10_000_000):
    """(entity, feature, moments) rows of the given entities, hubs allowed, sorted by (entity, feature)."""
    entities = np.unique(entities)
    parts = [(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 6)))]
    for a, b in edge_chunks(g.deg[entities], chunk_edges):
        pos, f, v = edges_at(g, entities[a:b])
        first, _, moments = group_moments(pos, f, feature_degree(g, v, g.reverse(f)), g.deg[v])
        parts.append((entities[a:b][pos[first]], f[first], moments))
    return tuple(np.concatenate(column) for column in zip(*parts))


def extract_local_graphs(g: GraphView, centres, D, n_max=None, shared=False):
    """The local graphs of the given centres at hub threshold D.

    n_max (training only) collapses the heaviest light neighbours of any graph with more than n_max edges.
    shared (indexing) gives the union of the local graphs, in which a node that several of them contain is expanded
    once. The centres' outputs are the same, because no input depends on the centre.
    """
    centres = np.asarray(centres, dtype=np.int64)
    if (g.deg[centres] > D).any() or g.is_literal[centres].any():
        raise ValueError("centres must be non-literal entities with deg <= D")
    if shared and (n_max is not None or (np.diff(centres) <= 0).any()):
        raise ValueError("a shared graph needs sorted distinct centres and no n_max")
    B, n = len(centres), g.n_entities

    # A node is identified by the key graph * n + entity.
    graph = np.zeros(B, dtype=np.int64) if shared else np.arange(B)
    centre_key = graph * n + centres
    pos, _, v = edges_at(g, centres)
    mass_bound = g.deg[centres] + _light_mass(pos, g.deg[v], D, B)
    nb_key = np.setdiff1d(graph[pos] * n + v, centre_key)
    nb_graph, nb_id = np.divmod(nb_key, n)
    nb_deg = g.deg[nb_id]
    nb_role = np.where(nb_deg <= D, LIGHT, HUB).astype(np.int8)
    if n_max is not None:
        size = g.deg[centres] + _light_mass(nb_graph, nb_deg, D, B)
        light = np.flatnonzero(nb_role == LIGHT)
        nb_role[light[_heaviest(nb_graph[light], nb_deg[light], size - n_max)]] = COLLAPSED

    expanded_key = np.sort(np.concatenate([centre_key, nb_key[nb_role == LIGHT]]))
    expanded_graph, expanded_id = np.divmod(expanded_key, n)
    pos, feat, v = edges_at(g, expanded_id)
    drev = feature_degree(g, v, g.reverse(feat))
    first, row, moments = group_moments(pos, feat, drev, g.deg[v])

    node_key, index = np.unique(np.concatenate([expanded_key, expanded_graph[pos] * n + v]), return_inverse=True)
    src, dst = index[:len(expanded_key)][pos], index[len(expanded_key):]
    node_graph, node_id = np.divmod(node_key, n)
    centre = np.searchsorted(node_key, centre_key)
    role = np.full(len(node_key), OUTER, dtype=np.int8)
    role[np.searchsorted(node_key, nb_key)] = nb_role
    role[centre] = CENTRE

    return LocalGraphBatch(
        centre=centre, node_id=node_id, node_graph=node_graph, node_role=role, node_deg=g.deg[node_id],
        edge_src=src, edge_dst=dst, edge_feat=feat, edge_df=moments[row, 0].astype(np.int64), edge_drev=drev,
        mom_node=src[first], mom_feat=feat[first], mom=moments,
        graph_edges=np.bincount(node_graph[src], minlength=B), graph_mass_bound=mass_bound,
        n_collapsed=np.bincount(nb_graph[nb_role == COLLAPSED], minlength=B), D=D)


def _light_mass(group, deg, D, n_groups):
    """Per group, the summed degree of its light nodes."""
    return np.bincount(group, weights=np.where(deg <= D, deg, 0), minlength=n_groups).astype(np.int64)


def _heaviest(graph, deg, excess):
    """Mask of the heaviest nodes per graph whose removal brings its excess to zero or below."""
    order = np.lexsort((-deg, graph))
    graph, deg = graph[order], deg[order]
    removed = np.cumsum(deg) - deg
    removed -= removed[np.searchsorted(graph, graph)]
    mask = np.zeros(len(order), dtype=bool)
    mask[order] = removed < excess[graph]
    return mask


def group_moments(node, f, drev, deg):
    """Moments over the edges of each (node, f); the edges must be sorted by (node, f).

    Returns the first edge of each group, the group of each edge, and per group
    [count, sum d_rev, sum d_rev^2, sum d_rev^3, max d_rev, max deg], the columns of entity_incidence.npz.
    """
    starts = np.ones(len(node), dtype=bool)
    starts[1:] = (node[1:] != node[:-1]) | (f[1:] != f[:-1])
    first = np.flatnonzero(starts)
    d = drev.astype(np.float64)
    moments = np.stack([np.diff(first, append=len(node)),
                        *(np.add.reduceat(d ** k, first) for k in (1, 2, 3)),
                        np.maximum.reduceat(d, first),
                        np.maximum.reduceat(deg, first)], axis=1).astype(np.float64)
    return first, np.cumsum(starts) - 1, moments
