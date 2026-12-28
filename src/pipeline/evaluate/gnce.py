"""GNCE as a planner uses it: its own query graphs (get_query_graph_data_new) and model, on its stored embeddings.

    external/envs/gnce_cuda/bin/python src/pipeline/evaluate/gnce.py --code <GNCE code copy> --checkpoint best_model.pt \\
        --embeddings <embeddings JSON>

as the --worker command of src.pipeline.evaluate. Runs in GNCE's environment: no import from this repository except
worker.py. GNCE shuffles the patterns and numbers the variables from a random start, so its estimate of a sub-query
differs from call to call; here the randomness is fixed per sub-query (its patterns), so plans can be repeated.
"""
import argparse
import json
import random
import sys
import zlib
from pathlib import Path

import torch
from torch_geometric.data import Batch


def split_pattern(pattern):
    s, p, rest = pattern.split(" ", 2)
    return [s, p, rest[:-2] if rest.endswith(" .") else rest, "."]


class Gnce:
    def __init__(self, code, checkpoint, embeddings, device=None, seed=0, batch=2048):
        sys.path.insert(0, str(Path(code).resolve()))
        for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
            del sys.modules[name]                       # their package is called src too
        from src.datasets import _make_undirected_with_direction
        from src.models import TripleModel
        from src.utils import get_query_graph_data_new
        self.graph, self.undirected = get_query_graph_data_new, _make_undirected_with_direction
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        state = torch.load(checkpoint, map_location="cpu")
        config = state.get("config", {}) if isinstance(state, dict) else {}
        self.options = {"use_occurrence": config.get("use_occurrence", True),
                        "max_occurrence": config.get("max_occurrence"),
                        "random_embeddings": config.get("random_embeddings", False)}
        self.model = TripleModel()
        self.model.load_state_dict(state.get("model_state_dict", state))
        self.model = self.model.to(self.device).double().eval()
        self.embeddings = json.loads(Path(embeddings).read_text())
        self.seed, self.batch = seed, batch
        self.id = f"gnce {Path(checkpoint).resolve()}, {Path(embeddings).resolve()}, seed {seed}"

    def query_graph(self, triples):
        random.seed(zlib.crc32(json.dumps([self.seed, triples]).encode()))
        hetero = self.graph({"triples": [list(t) for t in triples]}, self.embeddings, device="cpu", **self.options)
        return self.undirected(hetero.to_homogeneous())

    @torch.no_grad()
    def predict(self, sub_queries):
        """[triples] -> rows, as their evaluation computes them (exp of the output, float32)."""
        out = []
        for a in range(0, len(sub_queries), self.batch):
            b = Batch.from_data_list([self.query_graph(t) for t in sub_queries[a:a + self.batch]]).to(self.device)
            log = self.model(b.x.double(), b.edge_index, None, b.edge_attr.double(), batch=b.batch)
            out += torch.exp(log).view(-1).float().tolist()
        return out

    def estimate(self, batch):
        sub_queries = []
        for _, patterns, masks in batch:
            triples = [split_pattern(p) for p in patterns]
            sub_queries += [[t for i, t in enumerate(triples) if m >> i & 1] for m in masks]
        rows, out, at = self.predict(sub_queries), [], 0
        for _, _, masks in batch:
            out.append(rows[at:at + len(masks)])
            at += len(masks)
        return out


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from worker import serve
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("code", "checkpoint", "embeddings"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", help="cuda or cpu (default: the GPU if there is one)")
    parser.add_argument("--seed", type=int, default=0)
    args = vars(parser.parse_args())

    def load():
        gnce = Gnce(**args)
        return gnce.id, gnce.estimate
    serve(load)


if __name__ == "__main__":
    main()
