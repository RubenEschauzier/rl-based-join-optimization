"""Our estimator as a planner uses it: entity vectors and moments from the stored index, never the graph.

    python -m src.pipeline.evaluate.ours --run <experiment directory> --epoch 48 --index <indexing --out> \\
        --moments <write_moments directory> --features <featurised split> --counts <stats/tp_cardinalities.json>

as the --worker command of src.pipeline.evaluate. The queries' own features come from the featurised split.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from torch_geometric.data import Batch, Data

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

    @torch.no_grad()
    def estimate(self, batch):
        queries = [(self._query(key, patterns), masks) for key, patterns, masks in batch]
        data = [self._data(i, m) for i, masks in queries for m in masks]
        logs = [self.cardinality(self.model(Batch.from_data_list(data[a:a + self.batch]).to(self.device), self.tables))
                for a in range(0, len(data), self.batch)]
        rows = torch.expm1(torch.cat(logs).double().clamp(0.0, MAX_LOG)).tolist() if logs else []
        out, at = [], 0
        for _, masks in queries:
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
