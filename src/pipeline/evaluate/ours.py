"""Our estimator as a planner uses it: entity vectors and moments from the stored index, never the graph.

    python -m src.pipeline.evaluate.ours --run <experiment directory> --epoch 48 --index <indexing --out> \\
        --moments <write_moments directory> --features <featurised split> --counts <stats/tp_cardinalities.json>

as the --worker command of src.pipeline.evaluate. The queries' own features come from the featurised split.

A sub-query's features are a slice of its query's, and the embeddings, moments and predicate-pair statistics depend
only on the query, so they are computed once per query (_prepare) and a call only selects rows. Models whose node
features depend on the sub-query (overlap_feature) take the slower path that rebuilds every sub-query.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from torch_geometric.data import Batch, Data

from src.quotient_encoder.joint_model import pattern_pairs

MAX_LOG = 80.0


class PatternCounts:
    """d_f(e) for StoredIndex: the count of the pattern with constant e and a variable at the other end."""

    def __init__(self, n_predicates):
        self.n_predicates, self.known = n_predicates, {}

    def add(self, subject, predicate, obj, count):
        """Entity ids, negative for a variable (-1) or a constant outside the graph (-2)."""
        if predicate < 0:
            return
        if subject >= 0 and obj == -1:
            self.known[subject, predicate] = count
        if obj >= 0 and subject == -1:
            self.known[obj, predicate + self.n_predicates] = count

    def __call__(self, entities, features):
        try:
            return np.array([self.known[pair] for pair in zip(entities.tolist(), features.tolist())], dtype=np.int64)
        except KeyError as error:
            raise KeyError(f"no count for (entity, feature) {error}: a pattern with two constants needs one per constant")


class Ours:
    def __init__(self, run, epoch, index, moments, features, counts, device=None, batch=2048):
        import json

        from src.datastructures.query_cardinality_dataset import QueryCardinalityDataset
        from src.local_encoder.indexing import StoredIndex
        from src.quotient_encoder import pretrain
        from src.quotient_encoder.data import QuotientExamples
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cfg = yaml.safe_load((Path(run) / "config.yaml").read_text())
        self.model = pretrain.build_model(cfg, self.device)
        pretrain.load_epoch(self.model, Path(run) / f"epoch-{epoch}" / "model", self.device)
        self.model.eval()
        self.cardinality, self.batch = pretrain.cardinality, batch
        self.id = f"ours {Path(run).resolve().name} epoch {epoch}, index {Path(index).resolve()}"

        self.dataset = QueryCardinalityDataset(root=str(features), featurizer=None)
        self.examples = QuotientExamples(self.dataset, None, terms=pretrain.graph_terms(cfg, self.model.encoder))
        self.at = {self.dataset[i].query: i for i in range(len(self.dataset))}
        self.pattern_counts = PatternCounts(self.model.encoder.n_predicates)
        self.sizes = json.loads(Path(counts).read_text())
        self.tables = StoredIndex(index, moments, self.pattern_counts, self.device).tables()
        self.cache = {}

    def _query(self, key, patterns):
        i, ex = self.at[key], self.examples
        if list(self.dataset[i].triple_patterns) != list(patterns):
            raise ValueError(f"the features of this query have its patterns in another order: {key}")
        nodes = ex.pattern_nodes[ex.offsets[i]:ex.offsets[i + 1]]
        ids = ex.node_ids[ex.node_offsets[i]:ex.node_offsets[i + 1]]
        predicates = ex.pattern_pred[ex.pattern_offsets[i]:ex.pattern_offsets[i + 1]]
        for (s, o), p, text in zip(nodes, predicates, patterns):
            self.pattern_counts.add(int(ids[int(s)]), int(p), int(ids[int(o)]), self.sizes[text])
        return i

    def _data(self, i, mask):
        members = [j for j in range(mask.bit_length()) if mask >> j & 1]
        x, edge_index, edge_attr, entities, predicates = self.examples.slice_with_ids(i, members)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, node_entity_id=entities, edge_pred_id=predicates)

    def _prepare(self, key, patterns):
        """The decoder inputs of the whole query, its pattern ends and its pattern pairs, kept for later calls."""
        i, ex, m, dev = self._query(key, patterns), self.examples, self.model, self.device
        q = self.dataset[i]
        entities = torch.as_tensor(ex.node_ids[ex.node_offsets[i]:ex.node_offsets[i + 1]])
        predicates = torch.as_tensor(np.repeat(ex.pattern_pred[ex.pattern_offsets[i]:ex.pattern_offsets[i + 1]], 2))
        full = Batch.from_data_list([Data(x=q.x, edge_index=q.edge_index, edge_attr=q.edge_attr,
                                          node_entity_id=entities, edge_pred_id=predicates)]).to(dev)
        x, edge_attr = m.decoder_inputs(full, self.tables)
        c = dict(x=x, edge_attr=edge_attr, edge_index=q.edge_index.numpy(), n_nodes=len(x),
                 ends=np.asarray(ex.pattern_nodes[ex.offsets[i]:ex.offsets[i + 1]]))   # [patterns, 2] node ids
        if m.use_pair_stats:
            pa, pb, f1, f2, e1, e2 = pattern_pairs(q.edge_index, q.edge_attr, predicates, entities,
                                                   m.encoder.n_predicates, with_edges=True)
            c.update(pa=pa.numpy(), pb=pb.numpy(), p1=(e1 // 2).numpy(), p2=(e2 // 2).numpy(),
                     stats=m.pred_pairs(f1.to(dev), f2.to(dev)))           # pattern j has edges 2j, 2j + 1
        self.cache[key] = c
        return c

    def _decode(self, graphs):
        """Estimates of [(prepared query, mask)] as one batch, built like QuotientExamples.slice_with_ids."""
        m, dev = self.model, self.device
        xs, attrs, edges, graph_of, pairs, stats = [], [], [], [], [], []
        base = 0
        for g, (c, mask) in enumerate(graphs):
            members = np.array([j for j in range(mask.bit_length()) if mask >> j & 1])
            nodes = np.array(list(dict.fromkeys(c["ends"][members].reshape(-1).tolist())))
            new = np.full(c["n_nodes"], -1)
            new[nodes] = np.arange(base, base + len(nodes))
            e = (members[:, None] * 2 + np.array([0, 1])).reshape(-1)
            xs.append(c["x"][torch.as_tensor(nodes, device=dev)])
            attrs.append(c["edge_attr"][torch.as_tensor(e, device=dev)])
            edges.append(new[c["edge_index"][:, e]])
            graph_of.append(np.full(len(nodes), g))
            if m.use_pair_stats:
                inside = np.zeros(len(c["ends"]), dtype=bool)
                inside[members] = True
                keep = inside[c["p1"]] & inside[c["p2"]]
                if keep.any():
                    pairs.append(np.stack([new[c["pa"][keep]], new[c["pb"][keep]]]))
                    stats.append(c["stats"][torch.as_tensor(keep, device=dev)])
            base += len(nodes)
        x, edge_attr = torch.cat(xs), torch.cat(attrs)
        if m.use_pair_stats:
            if pairs:
                m.pair_layer.set_pair_context(torch.as_tensor(np.concatenate(pairs, 1), device=dev), torch.cat(stats))
            else:
                m.pair_layer.set_pair_context(torch.zeros(2, 0, dtype=torch.long, device=dev),
                                              x.new_zeros(0, m.pred_pairs.width))
        edge_index = torch.as_tensor(np.concatenate(edges, 1), device=dev)
        return self.cardinality(m.decoder(x, edge_index, edge_attr, torch.as_tensor(np.concatenate(graph_of), device=dev)))

    @torch.inference_mode()
    def estimate(self, batch):
        if self.model.pin_overlap is not None:
            return self._estimate_slices(batch)
        graphs = [(self.cache.get(key) or self._prepare(key, patterns), mask)
                  for key, patterns, masks in batch for mask in masks]
        logs = [self._decode(graphs[a:a + self.batch]) for a in range(0, len(graphs), self.batch)]
        return self._split(batch, logs)

    @torch.inference_mode()
    def _estimate_slices(self, batch):
        queries = [self._query(key, patterns) for key, patterns, _ in batch]
        data = [self._data(i, m) for i, (_, _, masks) in zip(queries, batch) for m in masks]
        logs = [self.cardinality(self.model(Batch.from_data_list(data[a:a + self.batch]).to(self.device), self.tables))
                for a in range(0, len(data), self.batch)]
        return self._split(batch, logs)

    @staticmethod
    def _split(batch, logs):
        rows = torch.expm1(torch.cat(logs).double().clamp(0.0, MAX_LOG)).tolist() if logs else []
        out, at = [], 0
        for _, _, masks in batch:
            out.append(rows[at:at + len(masks)])
            at += len(masks)
        return out


def main():
    from src.pipeline.evaluate.worker import serve
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("run", "index", "moments", "features", "counts"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--device", help="cuda or cpu (default: the GPU if there is one)")
    args = vars(parser.parse_args())

    def load():
        ours = Ours(**args)
        return ours.id, ours.estimate
    serve(load)


if __name__ == "__main__":
    main()
