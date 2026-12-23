"""Encodes every entity once with a trained local encoder, and reads the result back at planning time without the
graph (paper/LOCAL_HUB_ENCODER_SPEC.md, sections 5, 6 and 8).

    python -m src.local_encoder.indexing --run <experiment directory> --epoch 45 --out DIR [--D 1024] [--M 16]

Files in DIR:
  meta.json, H_R.npy
  coded.bits.npy, coded.rank.npy   which entities are not light literals, and how many come before each 64-block
  entity.npy, literal.npy          per coded entity / per light literal: its codewords, or with an unquantised
                                   encoder its vector in float16
  entity_codebook.npy, literal_codebook.npy
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from src.local_encoder.graph import GraphView, edge_chunks, edges_at, open_graph
from src.local_encoder.hub_rows import R_MAX, BlockRows, hub_rows
from src.local_encoder.inputs import local_inputs
from src.local_encoder.local_graph import extract_local_graphs, hub_mask, local_graph_sizes
from src.local_encoder.moment_store import MomentStore
from src.local_encoder.passes import log


class Rank:
    """Position of an entity among the coded ones (or among the others), at 2 bits per entity."""

    def __init__(self, directory):
        self.bits, self.before = (np.load(Path(directory) / f"coded.{part}.npy", mmap_mode="r")
                                  for part in ("bits", "rank"))

    @staticmethod
    def write(directory, coded):
        padded = np.zeros(-(-len(coded) // 64) * 64, dtype=bool)
        padded[:len(coded)] = coded
        np.save(Path(directory) / "coded.bits.npy", np.packbits(padded, bitorder="little").reshape(-1, 8))
        np.save(Path(directory) / "coded.rank.npy", np.r_[0, np.cumsum(padded.reshape(-1, 64).sum(1))[:-1]])

    def __call__(self, entities):
        """(is coded, position in its own class)."""
        block, offset = np.divmod(entities, 64)
        bits = np.unpackbits(self.bits[block], axis=1, bitorder="little").astype(bool)
        rank = self.before[block] + (bits & (np.arange(64) < offset[:, None])).sum(1)
        coded = bits[np.arange(len(entities)), offset]
        return coded, np.where(coded, rank, entities - rank)


class _LocalBatches(Dataset):
    """Item i: the inputs of the i-th range of coded entities, split into graphs of at most max_edges edges."""

    def __init__(self, g, entities, D, block, hubs, per_item, max_edges, r_max):
        self.g, self.entities, self.D, self.block, self.hubs = g, entities, D, block, hubs
        self.per_item, self.max_edges, self.r_max = per_item, max_edges, r_max

    def __len__(self):
        return -(-len(self.entities) // self.per_item)

    def __getitem__(self, i):
        entities = self.entities[i * self.per_item:(i + 1) * self.per_item]
        is_hub = self.g.deg[entities] > self.D
        centres, hubs = entities[~is_hub], entities[is_hub]
        batches = []
        for a, b in edge_chunks(local_graph_sizes(self.g, self.D, centres), self.max_edges):
            graph = extract_local_graphs(self.g, centres[a:b], self.D, shared=True)
            batches.append((centres[a:b], local_inputs(self.g, graph, self.block, self.hubs, self.r_max)))
        if len(hubs):
            graph = extract_local_graphs(self.g, [], self.D, shared=True)
            batches.append((hubs, local_inputs(self.g, graph, self.block, self.hubs, self.r_max, hubs)))
        return batches


class _LiteralBatches(Dataset):
    """Item i: the edges of the i-th slice of light literals to their subjects."""

    def __init__(self, g, literals, per_item):
        self.g, self.literals, self.per_item = g, literals, per_item

    def __len__(self):
        return -(-len(self.literals) // self.per_item)

    def __getitem__(self, i):
        literals = self.literals[i * self.per_item:(i + 1) * self.per_item]
        to, feat, subject = edges_at(self.g, literals)
        return len(literals), to, feat % self.g.n_predicates, subject


def _open(path, n, codes, width):
    """The output array: codeword indices of a ResidualVQ, or vectors if codes is None."""
    dtype = np.float16 if codes is None else np.uint8 if codes.codewords <= 256 else np.uint16
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(n, width))


@torch.no_grad()
def index_entities(encoder, g: GraphView, hubs: BlockRows, out, D=1024, M=None, workers=8, per_item=2048,
                   max_edges=500_000, literals_per_item=200_000, r_max=R_MAX):
    """Writes the index of all entities at hub threshold D, with M codewords per entity (default: the encoder's
    M_eval). hubs: hub_rows at a threshold of at most D."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = encoder.super_x.device
    encoder.eval()
    codes = encoder.codes
    M = (M if M is not None else encoder.M_eval) if codes is not None else None
    if codes is not None and M is None:
        codes = None                                            # trained with codes, evaluated without
    if codes is not None and not 1 <= M <= codes.stages:
        raise ValueError(f"M must be between 1 and {codes.stages}")
    literal_codes = encoder.literal_codes if codes is not None else None

    coded = ~g.is_literal | hub_mask(g, D)
    Rank.write(out, coded)
    entities, literals = np.flatnonzero(coded), np.flatnonzero(~coded)
    H_S, H_R = encoder.encode_quotient()
    np.save(out / "H_R.npy", H_R.cpu().numpy())
    if codes is not None:
        np.save(out / "entity_codebook.npy", codes.codebook[:M].cpu().numpy())
        np.save(out / "literal_codebook.npy", literal_codes.codebook.cpu().numpy())
    meta = {"D": D, "M": M, "hidden": encoder.hidden, "n_entities": g.n_entities, "n_coded": len(entities)}

    def loader(dataset, **kw):
        return DataLoader(dataset, batch_size=None, num_workers=workers, **kw)

    def store(target, at, z, quantiser, stages, error):
        if quantiser is None:
            target[at] = z.cpu().numpy()
            return
        code = quantiser.encode(z, stages)
        target[at] = code.cpu().numpy()
        error += torch.stack([(z - quantiser.decode(code)).pow(2).sum(), z.pow(2).sum()]).double()

    error = torch.zeros(2, dtype=torch.float64, device=device)         # summed squared error and norm
    start = last = time.perf_counter()
    done = 0
    target = _open(out / "entity.npy", len(entities), codes, M or encoder.hidden)
    for batches in loader(_LocalBatches(g, entities, D, encoder.entity_blocks, hubs, per_item, max_edges, r_max)):
        for ids, x in batches:
            z = encoder.local(x.to(device), H_S, H_R)
            store(target, np.searchsorted(entities, ids), z, codes, M, error)
            done += len(ids)
        if time.perf_counter() - last > 60:
            last = time.perf_counter()
            log(f"{done:,} of {len(entities):,} entities ({done / (last - start):,.0f} per second)")
    target.flush()
    meta["entity_seconds"] = time.perf_counter() - start
    if codes is not None:
        meta["entity_relative_error"] = float(error[0] / error[1])
        error.zero_()

    # A literal is pooled over its subjects as they are read back at planning, so after quantisation.
    start = time.perf_counter()
    stored = _Vectors(out / "entity.npy", out / "entity_codebook.npy" if codes is not None else None, device)
    rank = Rank(out)
    target, at = _open(out / "literal.npy", len(literals), literal_codes, 1 if codes is not None else encoder.hidden), 0
    for n, to, predicate, subject in loader(_LiteralBatches(g, literals, literals_per_item)):
        distinct, inverse = np.unique(subject, return_inverse=True)
        z_subject = stored(rank(distinct)[1])[torch.as_tensor(inverse, device=device)]
        z = encoder.literal_head(n, torch.as_tensor(to, device=device), z_subject,
                                 H_R[torch.as_tensor(predicate, device=device)], z_subject.new_ones(len(to)))
        store(target, slice(at, at + n), z, literal_codes, 1, error)
        at += n
    target.flush()
    meta["literal_seconds"] = time.perf_counter() - start
    if codes is not None and len(literals):
        meta["literal_relative_error"] = float(error[0] / error[1])
    meta["gb"] = sum(p.stat().st_size for p in out.iterdir() if p.is_file()) / 1e9
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"indexed: {meta}")
    return meta


class _Vectors:
    """Vectors by position: stored ones, or sums of codewords."""

    def __init__(self, path, codebook, device):
        self.values, self.device = np.load(path, mmap_mode="r"), device
        self.codebook = None if codebook is None else torch.as_tensor(np.load(codebook), device=device)

    def __call__(self, positions):
        values = np.asarray(self.values[positions])
        if self.codebook is None:
            return torch.as_tensor(values, device=self.device).float()
        codes = torch.as_tensor(values.astype(np.int64), device=self.device)
        return self.codebook[torch.arange(codes.shape[1], device=self.device), codes].sum(1)


class StoredIndex:
    """The tables of JointQuotientEstimator.forward(batch, tables=...), read from disk.

    counts(entities, features) -> d_f(e): the cardinality of the pattern with one constant, which the triple store
    knows. moments: a directory written by moment_store.write_moments."""

    def __init__(self, directory, moments, counts, device="cpu"):
        directory = Path(directory)
        self.meta = json.loads((directory / "meta.json").read_text())
        self.device, self.counts = torch.device(device), counts
        self.rank = Rank(directory)
        coded = self.meta["M"] is not None
        self.entity, self.literal = (_Vectors(directory / f"{kind}.npy",
                                              directory / f"{kind}_codebook.npy" if coded else None, self.device)
                                     for kind in ("entity", "literal"))
        self.H_R = torch.as_tensor(np.load(directory / "H_R.npy"), device=self.device)
        self.moment_store = MomentStore(moments)

    def __getitem__(self, entities):
        """[n, hidden] vectors of a tensor of entity ids."""
        coded, position = self.rank(entities.cpu().numpy())
        z = torch.zeros(len(coded), self.meta["hidden"], device=self.device)
        for rows, vectors in ((coded, self.entity), (~coded, self.literal)):
            if rows.any():
                z[torch.as_tensor(rows, device=self.device)] = vectors(position[rows])
        return z

    def moments(self, entities, features):
        e, f = entities.cpu().numpy(), features.cpu().numpy()
        values = np.log1p(self.moment_store.moments(e, f, self.counts(e, f)))
        return torch.as_tensor(values.astype(np.float32), device=entities.device)

    def tables(self):
        return {"H_V": self, "H_R": self.H_R, "moments": self.moments}


def main():
    from src.quotient_encoder.pretrain import build_model, load_epoch
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="experiment directory of quotient_encoder.pretrain")
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--D", type=int, default=None, help="hub threshold (default: the run's D_eval)")
    parser.add_argument("--M", type=int, default=None, help="codewords per entity (default: the run's M_eval)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-edges", type=int, default=500_000, help="local graph edges per GPU batch")
    args = parser.parse_args()
    cfg = yaml.safe_load((Path(args.run) / "config.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, device)
    load_epoch(model, Path(args.run) / f"epoch-{args.epoch}" / "model", device)
    local, encoder = cfg["encoder"]["local"], model.encoder
    g, D, r_max = open_graph(local["graph"]), args.D or local["D_eval"], local.get("r_max", R_MAX)
    hubs = BlockRows.load(local["hub_rows"]) if local.get("hub_rows") else hub_rows(g, D, encoder.entity_blocks, r_max)
    index_entities(encoder, g, hubs, args.out, D, args.M, args.workers, max_edges=args.max_edges, r_max=r_max)


if __name__ == "__main__":
    main()
