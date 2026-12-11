"""predicate_edge_hll features with the rdf2vec part replaced by a frozen contextualizer.

The layout is identical to QueryToEdgePredicateGraphHll (same node / edge dimensions, same
statistics features), so the same estimator model configs apply. Only the embedding slot of
every feature vector changes:
  constant nodes   rdf2vec vector  -> contextual vector of the term in this query
  variable nodes   all-ones vector -> contextual vector of the variable in this query
  predicate edges  rdf2vec vector  -> the contextualizer's (pretrained) predicate vector
The contextualizer runs once per query (src/contextual_embeddings/inference.py).
"""
import torch

from src.query_featurizers.featurize_predicate_edges_tp_hll import QueryToEdgePredicateGraphHll


class QueryToEdgePredicateGraphHllContextual(QueryToEdgePredicateGraphHll):
    def __init__(self, *args, contextualizer=None, **kwargs):
        super().__init__(*args, **kwargs)
        if contextualizer is None:
            raise ValueError("a FrozenContextualizer is required")
        if contextualizer.dim != self.vector_size:
            raise ValueError(f"contextualizer dim {contextualizer.dim} != embedding size {self.vector_size}")
        self.contextualizer = contextualizer
        self._context = None

    def transform_undirected(self, json_query):
        self._context = self.contextualizer.embed_query(json_query['rdflib_patterns'])
        try:
            return super().transform_undirected(json_query)
        finally:
            self._context = None

    def term_to_embedding(self, term, term_to_id, is_predicate, log_features=True, hll_val=0.0):
        vector = super().term_to_embedding(term, term_to_id, is_predicate, log_features, hll_val)
        if self._context is not None:
            nodes, predicates = self._context
            replacement = predicates.get(term) if is_predicate else nodes.get(term)
            if replacement is not None:
                vector[-self.vector_size:] = replacement.tolist()
        return vector


class QueryToEdgePredicateGraphHllContextualConcat(QueryToEdgePredicateGraphHll):
    """predicate_edge_hll features with the contextual vector of every node appended (concatenated) instead of
    replacing rdf2vec: node features [statistics ; rdf2vec (all-ones for variables) ; contextual vector], so
    136 -> 264 with 128-dimensional embeddings; edges as predicate_edge_hll (with a frozen token table the
    contextualizer's predicate vectors are the rdf2vec ones). The contextual block is the last `vector_size`
    columns of x (model layer ContextSlice)."""

    def __init__(self, *args, contextualizer=None, **kwargs):
        super().__init__(*args, **kwargs)
        if contextualizer is None:
            raise ValueError("a FrozenContextualizer is required")
        if contextualizer.dim != self.vector_size:
            raise ValueError(f"contextualizer dim {contextualizer.dim} != embedding size {self.vector_size}")
        self.contextualizer = contextualizer

    def transform_undirected(self, json_query):
        patterns = json_query['rdflib_patterns']
        nodes, _ = self.contextualizer.embed_query(patterns)
        data = super().transform_undirected(json_query)
        order = list(dict.fromkeys(term for s, _, o in patterns for term in (s, o)))   # get_node_features' order
        if len(order) != data.x.shape[0]:
            raise RuntimeError(f"{len(order)} terms but {data.x.shape[0]} node feature rows")
        context = torch.stack([torch.as_tensor(nodes[t], dtype=torch.float) if t in nodes
                               else torch.zeros(self.vector_size) for t in order])
        data.x = torch.cat([data.x, context], dim=1)
        return data
