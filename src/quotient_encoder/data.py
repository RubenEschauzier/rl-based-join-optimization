"""CardinalityExamples with graph ids: per node its entity id, per edge its predicate id (Stage 3.1).

node_entity_id: graph entity id of a constant, -1 for a variable, -2 for a constant that is not a
graph entity (a literal, or an IRI outside the graph). edge_pred_id: graph predicate index of the
pattern, -1 if it is a variable or unknown. Sliced together with x / edge_attr, so sub-queries carry
them exactly as the DP builds them. Datasets with a dictionary-encoded graph (WatDiv / WDBench) would
need the GraphTerms lookup; only the numeric IRIs of the statistics-based YAGO graph are handled.
"""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from src.datastructures.subquery_training import CardinalityExamples, _subject_object
from src.random_query_generation.statistics_based_generation.graph import IRI_PREFIX

_PREFIX = f"<{IRI_PREFIX}"


def _number(term):
    if term.startswith(_PREFIX) and term.endswith(">"):
        digits = term[len(_PREFIX):-1]
        if digits.isdigit():
            return int(digits)
    return None


def graph_ids(dataset, predicate_iris, n_entities):
    """Per query: node entity ids (in node order) and pattern predicate ids, as flat arrays + offsets."""
    predicate_index = {int(iri): k for k, iri in enumerate(predicate_iris)}
    node_ids, node_offsets = [], np.zeros(len(dataset) + 1, dtype=np.int64)
    pattern_pred, pattern_offsets = [], np.zeros(len(dataset) + 1, dtype=np.int64)
    for i in range(len(dataset)):
        query = dataset[i]
        ids = np.full(len(query.term_to_id), -2, dtype=np.int64)
        for term, node in query.term_to_id.items():
            if term.startswith("?"):
                ids[int(node)] = -1
            else:
                number = _number(term)
                if number is not None and number < n_entities:
                    ids[int(node)] = number
        node_ids.append(ids)
        node_offsets[i + 1] = node_offsets[i] + len(ids)
        for tp in query.triple_patterns:
            number = _number(tp.split(" ", 2)[1])
            pattern_pred.append(predicate_index.get(number, -1) if number is not None else -1)
        pattern_offsets[i + 1] = pattern_offsets[i] + len(query.triple_patterns)
    return (np.concatenate(node_ids) if node_ids else np.zeros(0, np.int64), node_offsets,
            np.array(pattern_pred, dtype=np.int64), pattern_offsets)


class QuotientExamples(CardinalityExamples):
    def __init__(self, dataset, labels_path=None, include_full=True, censored=False, predicate_iris=None,
                 n_entities=None):
        self.node_ids, self.node_offsets, self.pattern_pred, self.pattern_offsets = graph_ids(
            dataset, predicate_iris, n_entities)
        super().__init__(dataset, labels_path, include_full=include_full, censored=censored)

    def slice_with_ids(self, i, members):
        query = self.dataset[i]
        nodes = self.pattern_nodes[self.offsets[i]:self.offsets[i + 1]]
        x_index = list(dict.fromkeys(int(x) for x in nodes[members].reshape(-1)))
        new_id = {x: k for k, x in enumerate(x_index)}
        members_t = torch.tensor(members)
        edges = members_t.repeat_interleave(2) * 2 + torch.tensor([0, 1] * len(members))
        edge_index = query.edge_index[:, edges]
        mapped = torch.tensor([[new_id[int(v)] for v in edge_index[r]] for r in range(2)], dtype=torch.long)
        node_ent = self.node_ids[self.node_offsets[i]:self.node_offsets[i + 1]][x_index]
        edge_pred = self.pattern_pred[self.pattern_offsets[i]:self.pattern_offsets[i + 1]][np.repeat(members, 2)]
        return (query.x[torch.as_tensor(x_index)], mapped, query.edge_attr[edges],
                torch.as_tensor(node_ent), torch.as_tensor(edge_pred))

    def __getitem__(self, index):
        i, mask = int(self.query_index[index]), int(self.mask[index])
        y, censor = float(self.count[index]), int(self.censor[index])
        if mask >= 0:
            members = [j for j in range(mask.bit_length()) if mask >> j & 1]
            x, edge_index, edge_attr, node_ent, edge_pred = self.slice_with_ids(i, members)
        else:                                         # the full query as featurised (edges 2j, 2j + 1: pattern j)
            query = self.dataset[i]
            x, edge_index, edge_attr = query.x, query.edge_index, query.edge_attr
            node_ent = torch.as_tensor(self.node_ids[self.node_offsets[i]:self.node_offsets[i + 1]])
            edge_pred = torch.as_tensor(np.repeat(
                self.pattern_pred[self.pattern_offsets[i]:self.pattern_offsets[i + 1]], 2))
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, node_entity_id=node_ent,
                    edge_pred_id=edge_pred, y=torch.tensor([y], dtype=torch.float32),
                    censor=torch.tensor([censor], dtype=torch.long))
