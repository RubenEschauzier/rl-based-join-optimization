"""The embeddings and moments of a fixed set of constants, for JointQuotientEstimator.forward(batch, tables=...).

Validation reads the same constants in every epoch and in many batches. tables() runs the quotient GNN once and encodes
every constant once, on exact local graphs of a bounded size, so the size of a query batch no longer matters. The
local graphs do not depend on the weights: GraphFile keeps them on disk after the first epoch.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.local_encoder.graph import GraphView, edge_chunks, edges_at
from src.local_encoder.hub_rows import R_MAX, BlockRows
from src.local_encoder.inputs import LocalInputs, index, local_inputs, log1p
from src.local_encoder.local_graph import entity_moments, extract_local_graphs, local_graph_sizes
from src.local_encoder.passes import log


class _SharedGraphs(Dataset):
    """Item i: (state indices, inputs) of the i-th group of centres; the last item holds the hubs."""

    def __init__(self, g, D, block, hubs, r_max, states, groups, hub_entities):
        self.g, self.D, self.block, self.hubs, self.r_max = g, D, block, hubs, r_max
        self.states, self.groups, self.hub_entities = states, groups, hub_entities

    def __len__(self):
        return len(self.groups) + (len(self.hub_entities) > 0)

    def __getitem__(self, i):
        centres, hubs = (self.groups[i], ()) if i < len(self.groups) else ([], self.hub_entities)
        graph = extract_local_graphs(self.g, centres, self.D, shared=True)
        at = np.searchsorted(self.states, centres if len(centres) else hubs)
        return index(at), local_inputs(self.g, graph, self.block, self.hubs, self.r_max, hubs)


class GraphFile:
    """The (state indices, inputs) items of _SharedGraphs in one memory-mapped file, with 32-bit indices.

    graphs.json holds the position of every array and the key, a digest of all that the graphs depend on. It is
    written last, so an interrupted write leaves no readable file."""

    def __init__(self, directory, key):
        self.directory, self.key = Path(directory), key
        self.data, self.meta = self.directory / "graphs.bin", self.directory / "graphs.json"

    def exists(self):
        return self.meta.exists() and json.loads(self.meta.read_text())["key"] == self.key

    def write(self, items):
        """Saves the items while passing them on."""
        self.directory.mkdir(parents=True, exist_ok=True)
        self.meta.unlink(missing_ok=True)
        entries, at = [], 0
        with open(self.data, "wb") as f:
            for state, x in items:
                entry = {}
                for name, tensor in [("state", state), *((c.name, getattr(x, c.name)) for c in fields(x))]:
                    a = tensor.numpy()
                    if a.dtype == np.int64:
                        if len(a) and (a.max() > np.iinfo(np.int32).max or a.min() < np.iinfo(np.int32).min):
                            raise OverflowError(f"{name} does not fit in 32 bits")
                        a = a.astype(np.int32)
                    entry[name] = at, a.dtype.str, a.shape
                    f.write(a.tobytes())
                    padding = -a.nbytes % 8
                    f.write(bytes(padding))
                    at += a.nbytes + padding
                entries.append(entry)
                yield state, x
            f.flush()
            os.fsync(f.fileno())
        partial = self.meta.with_suffix(".tmp")
        partial.write_text(json.dumps({"key": self.key, "items": entries}))
        partial.replace(self.meta)
        log(f"saved {len(entries):,} validation graph batches, {at / 1e9:.1f} GB in {self.data}")

    def read(self, device):
        data = np.memmap(self.data, dtype=np.uint8, mode="r")
        for entry in json.loads(self.meta.read_text())["items"]:
            tensors = {}
            for name, (at, dtype, shape) in entry.items():
                size = int(np.prod(shape)) * np.dtype(dtype).itemsize
                tensor = torch.from_numpy(np.array(data[at:at + size]).view(dtype).reshape(shape)).to(device)
                tensors[name] = tensor.long() if tensor.dtype == torch.int32 else tensor
            yield tensors.pop("state"), LocalInputs(**tensors)


def file_stamp(path):
    """Name, size and modification time of a file, or of every file in a directory."""
    path = Path(path)
    files = sorted(p for p in path.iterdir() if p.is_file()) if path.is_dir() else [path]
    return [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]


class ConstantTables:
    """max_edges bounds the edges of a local graph batch (one centre may exceed it, with at most D^2 edges).
    directory: where to keep the local graphs (None: extract them for every call); sources: the files that g, block
    and hubs were read from. The graphs are extracted again when a source, D or the constants change."""

    def __init__(self, g: GraphView, entities, D, block, hubs: BlockRows, r_max=R_MAX, workers=0,
                 max_edges=2_000_000, directory=None, sources=()):
        self.entities = entities = np.unique(np.asarray(entities, dtype=np.int64))
        self.workers = workers
        is_hub = g.deg[entities] > D
        self.is_literal = np.asarray(g.is_literal[entities], dtype=bool) & ~is_hub
        self.to, feat, subject = edges_at(g, entities[self.is_literal])
        self.predicate = feat % g.n_predicates
        # states: the non-literal constants and the literals' subjects
        self.states = np.union1d(entities[~self.is_literal], subject)
        self.subject = np.searchsorted(self.states, subject)
        light = g.deg[self.states] <= D
        # The subjects of a literal share neighbours, so they go into the same graph.
        first_literal = np.full(len(self.states), -1)
        first_literal[self.subject[::-1]] = self.to[::-1]
        centres = self.states[light][np.argsort(first_literal[light], kind="stable")]
        groups = [np.sort(centres[a:b]) for a, b in edge_chunks(local_graph_sizes(g, D, centres), max_edges)]
        self.graphs = _SharedGraphs(g, D, block, hubs, r_max, self.states, groups, self.states[~light])

        self.file = None
        if directory is not None:
            digest = hashlib.sha256(json.dumps([D, r_max, max_edges, [file_stamp(s) for s in sources]]).encode())
            digest.update(entities.tobytes())
            self.file = GraphFile(directory, digest.hexdigest())

        owner, moment_feat, moments = entity_moments(g, entities[~is_hub])
        hub_to, hub_feat, _, hub_moments = hubs.select(entities[is_hub])
        self.rows = (index(np.r_[np.searchsorted(entities, owner), np.flatnonzero(is_hub)[hub_to]]),
                     index(np.r_[moment_feat, hub_feat]), None, log1p(np.concatenate([moments, hub_moments])))
        self.aggregated = None

    def _batches(self, device):
        if self.file is not None and self.file.exists():
            yield from self.file.read(device)
            return
        items = DataLoader(self.graphs, batch_size=None, num_workers=self.workers)
        for at, x in items if self.file is None else self.file.write(items):
            yield at.to(device), x.to(device)

    @torch.no_grad()
    def tables(self, encoder):
        """The tables of the encoder's current weights."""
        was_training, device = encoder.training, encoder.super_x.device
        encoder.eval()
        H_S, H_R = encoder.encode_quotient()
        z = H_R.new_zeros(len(self.states), encoder.hidden)
        for at, x in self._batches(device):
            z[at] = encoder.local(x, H_S, H_R)
        z, literals = encoder.quantise_and_pool(
            z, int(self.is_literal.sum()), *(index(a).to(device) for a in (self.to, self.subject, self.predicate)),
            z.new_ones(len(self.to)), H_R)
        H_V = z.new_empty(len(self.entities), encoder.hidden)
        H_V[torch.as_tensor(self.is_literal, device=device)] = literals
        H_V[torch.as_tensor(~self.is_literal, device=device)] = z[
            index(np.searchsorted(self.states, self.entities[~self.is_literal])).to(device)]
        if self.aggregated is None:                                     # does not depend on the weights
            self.aggregated = encoder.aggregate_moments(tuple(r if r is None else r.to(device) for r in self.rows))
        encoder.train(was_training)
        ids = index(self.entities).to(device)
        return {"H_V": _ByEntity(ids, H_V), "H_R": H_R,
                "moments": lambda e, f: encoder.read_moments(self.aggregated, _position(ids, e), f)}


def _position(ids, entities):
    at = torch.searchsorted(ids, entities).clamp(max=len(ids) - 1)
    if not torch.equal(ids[at], entities):
        raise KeyError("entities outside the table")
    return at


class _ByEntity:
    def __init__(self, ids, values):
        self.ids, self.values, self.device = ids, values, values.device

    def __getitem__(self, entities):
        return self.values[_position(self.ids, entities)]
