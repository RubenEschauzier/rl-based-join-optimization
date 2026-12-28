"""FICE as a planner uses it: entity and relation vectors computed beforehand, only its query GNN per estimate.

This is their own deployment (external/fice/inference/prepare.py), except for which nodes are encoded together. The
GNN's input holds each node's degree in the sampled subgraph, so its vectors depend on the batch: with batches unlike
those of training they get much worse (YAGO val loss 0.81 live, 0.86 / 1.32 with 64 / 1024 nodes per batch as
prepare.py does it, 2026-12-28). So a batch here is what training and their evaluation encode together: the constants
and predicates of as many queries as a training batch has. A node in several batches gets the mean of its vectors
(val loss 0.80). Only the queries' own terms are encoded. Both steps run in FICE's environment on a code copy of the
pipeline (methods/fice/code/<variant>), whose data/ holds the graph:

    python src/pipeline/evaluate/fice_estimates.py encode --code <copy> --checkpoint best_model_<n>.pt \\
        --graph yago_kg --queries <queries.json of src.pipeline.evaluate> --out vectors.pt
    python src/pipeline/evaluate/fice_estimates.py serve --code <copy> --checkpoint best_model_<n>.pt \\
        --vectors vectors.pt

`serve` is the --worker command of src.pipeline.evaluate and needs neither the graph nor its id maps. FICE's vectors
come from sampled neighbourhoods, so they depend on the sampling seed; stored, they are the same in every estimate.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent


def split_pattern(pattern):
    s, p, rest = pattern.split(" ", 2)
    return [s, p, rest[:-2] if rest.endswith(" .") else rest]


def constants(patterns):
    """(entities, relations): the constants at the ends of the patterns and as their predicates, in order."""
    entities, relations = {}, {}
    for s, p, o in map(split_pattern, patterns):
        entities.update({t: None for t in (s, o) if not t.startswith("?")})
        if not p.startswith("?"):
            relations[p] = None
    return list(entities), list(relations)


def look_up(terms, ids):
    """{term: the graph's spelling of it}, without the terms that are not in the graph. labels/ and the evaluation
    hold decoded terms; a dump may write their characters as \\uXXXX."""
    found = {t: t for t in terms if t in ids}
    rest = {t for t in terms if t not in found and not t.isascii()}
    if rest:
        from spelling import decoded
        for spelled in ids:
            if "\\" in spelled and decoded(spelled) in rest:
                found[decoded(spelled)] = spelled
    return found


def import_theirs(code):
    """Their packages before ours: this file's directory would otherwise come first."""
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]
    sys.path[:0] = [str(Path(code).resolve() / "scripts"), str(Path(code).resolve())]
    sys.path += [str(HERE), str(HERE.parent)]
    import train
    return train


def load_model(train, checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = train.Config(**state["config"])
    if config.relation_gnn.source != "factor" or config.Conditioning != "false" or config.disable_embedding_gnn:
        raise ValueError("vectors can only be stored for the embedding GNN on the factor graph without conditioning")
    context = train.TrainingContext(config=config, device=device, run_dir=None, log_dir=None, checkpoint_dir=None,
                                    use_wandb=False)
    model = train.initialize_model_components(context, total_training_steps=1,
                                              model_state_dict=state["model_state_dict"]).model
    return model.to(device).eval(), config


def node_batches(queries, entity_ids, relation_ids, size):
    """Per `size` queries the nodes of their terms: [queries' patterns] -> [sorted node ids]."""
    out = []
    for a in range(0, len(queries), size):
        entities, relations = constants([p for patterns in queries[a:a + size] for p in patterns])
        out.append(sorted({entity_ids[t] for t in entities if t in entity_ids}
                          | {relation_ids[t] for t in relations if t in relation_ids}))
    return [b for b in out if b]


@torch.no_grad()
def encode_nodes(train, model, config, graph, batches, device):
    """{node: the mean over its batches of the embedding GNN's output}."""
    sampler = train.MultigraphNeighborSampler(num_neighbors=config.GNNNeighborhood)
    total, n = {}, {}
    for batch in batches:
        seeds = torch.tensor(batch)
        sub, _ = sampler.sample(graph, seeds)
        sub.original_num_nodes, sub.original_num_relations = graph.original_num_nodes, graph.original_num_relations
        sub = train.compute_rwpe(sub, config.random_walk_pe, role_aware=True)
        if not torch.equal(sub.n_id[:len(seeds)], seeds):
            raise RuntimeError("the sampler does not return the seeds first")
        for node, vector in zip(batch, model.embedding_model(data=sub.to(device), batch=None)[0, :len(seeds)].cpu()):
            total[node] = total.get(node, 0) + vector
            n[node] = n.get(node, 0) + 1
    return {node: total[node] / n[node] for node in total}


def encode(code, checkpoint, graph, queries, out, device, seed):
    train = import_theirs(code)
    from utils import data_helper
    start, folder = time.time(), data_helper.get_dataset_processed_dir(graph)
    read = lambda name: json.loads((folder / f"{name}.json").read_text())
    queries = [r["patterns"] for path in queries for r in json.loads(Path(path).read_text())]
    entities, relations = constants([p for patterns in queries for p in patterns])

    def ids_and_counts(terms, ids_file, counts_file):
        ids = read(ids_file)                        # one map at a time: they are large
        spelled = look_up(terms, ids)
        ids = {t: ids[s] for t, s in spelled.items()}
        counts = read(counts_file)
        return ids, {t: counts[s][:3] for t, s in spelled.items() if s in counts}
    entity_ids, entity_counts = ids_and_counts(entities, "entity_to_id", "entity_occurrences")
    relation_ids, relation_counts = ids_and_counts(relations, "relation_to_id", "relation_occurrences")
    loaded = time.time()

    folder = Path(data_helper.factor_store_dir(graph))
    store, edges = data_helper.load_factor_store(folder), json.loads((folder / "meta.json").read_text())["num_triples"]
    model, config = load_model(train, checkpoint, device)
    size = next(d.batch_size for d in config.data if d.type.startswith("train"))
    relation_nodes = {t: i + store.original_num_nodes for t, i in relation_ids.items()}
    nodes = [*entity_ids.values(), *relation_nodes.values()]
    torch.manual_seed(seed)
    random.Random(seed).shuffle(queries)
    batches = node_batches(queries, entity_ids, relation_nodes, size)
    vectors = encode_nodes(train, model, config, store, batches, device)
    seconds = {"read": loaded - start, "encode": time.time() - loaded}
    torch.save({"checkpoint": str(Path(checkpoint).resolve()), "seed": seed, "graph_edges": edges,
                "entities": list(entity_ids), "relations": list(relation_ids),
                "vectors": torch.stack([vectors[i] for i in nodes]),
                "nodes": torch.tensor(nodes),
                "entity_counts": entity_counts, "relation_counts": relation_counts,
                "not_in_graph": [*(set(entities) - set(entity_ids)), *(set(relations) - set(relation_ids))], "seconds": seconds}, out)
    print(f"{len(entity_ids)} of {len(entities)} constants and {len(relation_ids)} of {len(relations)} relations in "
          f"{len(batches)} batches of {size} queries -> {out} "
          f"(read {seconds['read']:.0f} s, encoded in {seconds['encode']:.0f} s)")


class StoredVectors(torch.nn.Module):
    """In place of model.embedding_model: the stored vectors as its output, [queries, nodes, dimension]."""

    def __init__(self, vectors):
        super().__init__()
        self.register_buffer("vectors", vectors, persistent=False)

    def forward(self, batch, data):
        return self.vectors.unsqueeze(0).expand(batch.num_graphs, -1, -1)


class Fice:
    def __init__(self, code, checkpoint, vectors, device, batch=2048):
        train = import_theirs(code)
        from fice.datasets import NTQueries
        stored = torch.load(vectors, map_location="cpu", weights_only=False)
        if Path(stored["checkpoint"]).name != Path(checkpoint).name:
            raise ValueError(f"{vectors} was computed with {stored['checkpoint']}, not with {checkpoint}")
        self.device, self.batch = device, batch
        self.model, _ = load_model(train, checkpoint, device)
        self.model.embedding_model = StoredVectors(stored["vectors"]).to(device)
        n = len(stored["entities"])
        # what their NTQueries reads from itself; ids are rows of the stored vectors
        self.maps = SimpleNamespace(
            dim=self.model.vector_dim, query_type=None,
            global_entity_mapping={t: i for i, t in enumerate(stored["entities"])},
            global_relation_mapping={t: n + i for i, t in enumerate(stored["relations"])},
            entity_occurrences=stored["entity_counts"], relation_occurrences=stored["relation_counts"])
        self.graph = NTQueries.process_query_single
        self.encoded = {*stored["entities"], *stored["relations"], *stored["not_in_graph"]}
        self.graph_size = torch.tensor([stored["graph_edges"]], device=device)
        digest = hashlib.sha256(Path(vectors).read_bytes()).hexdigest()[:12]
        self.id = f"fice {Path(checkpoint).resolve()}, vectors {digest}"

    @torch.no_grad()
    def predict(self, sub_queries):
        """[triples] -> rows, as their evaluation computes them (relu of the output, a log1p)."""
        from torch_geometric.data import Batch
        out = []
        for a in range(0, len(sub_queries), self.batch):
            data = Batch.from_data_list([self.graph(self.maps, {"triples": t, "y": 0.0})
                                         for t in sub_queries[a:a + self.batch]]).to(self.device)
            log = self.model(data=None, relation_graph=None, batch=data, graph_size=self.graph_size)
            out += torch.expm1(torch.relu(log).view(-1).double()).tolist()
        return out

    def estimate(self, batch):
        sub_queries = []
        for _, patterns, masks in batch:
            missing = [t for terms in constants(patterns) for t in terms if t not in self.encoded]
            if missing:
                raise KeyError(f"no stored vector for {missing[0]}: run encode on these queries")
            triples = [split_pattern(p) for p in patterns]
            sub_queries += [[t for i, t in enumerate(triples) if m >> i & 1] for m in masks]
        rows, out, at = self.predict(sub_queries), [], 0
        for _, _, masks in batch:
            out.append(rows[at:at + len(masks)])
            at += len(masks)
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    e, s = commands.add_parser("encode"), commands.add_parser("serve")
    for p in (e, s):
        p.add_argument("--code", required=True)
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    e.add_argument("--graph", required=True)
    e.add_argument("--queries", required=True, nargs="+")
    e.add_argument("--out", required=True)
    e.add_argument("--seed", type=int, default=0)
    s.add_argument("--vectors", required=True)
    args = vars(parser.parse_args())
    args["device"] = torch.device(args["device"])
    if args.pop("command") == "encode":
        return encode(**args)

    from worker import serve

    def load():
        fice = Fice(**args)
        return fice.id, fice.estimate
    serve(load)


if __name__ == "__main__":
    main()
