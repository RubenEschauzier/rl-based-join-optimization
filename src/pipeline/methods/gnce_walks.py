"""GNCE's rdf2vec embeddings at WDBench scale (gnce.rdf2vec.walker: streaming; decided 2026-12-23).

Their scripts/generate_embeddings.py does not get through WDBench: it counts occurrences in a Python dict over the
156 GB dump (OOM on the VW, 2026-12-18), filters entities with one SPARQL query for every IRI of the graph, and
pyrdf2vec checks the endpoint with a HEAD request that QLever answers with 405. The same embeddings, streamed:

- roots: the constant subjects and objects of every exported file (their `use_all_entities: false`); predicates
  are no roots (their filter drops them) and get the vector of their word in the walks, as in theirs.
- walks: streaming_pyrdf2vec.py with their walker, RandomWalker(4, max_walks=5, with_reverse=True,
  md5_bytes=None), one process per endpoint, resumable. A literal cannot start a walk over SPARQL and theirs has no
  rule for one; here its walks enter it through up to 5 of its subjects (`literal p s ...`, forward from s).
- Word2Vec as theirs: pyrdf2vec's Word2Vec(epochs=10, vector_size=100), i.e. gensim CBOW, window 5, min_count 0.
- occurrence: their count of triples a term is in, as subject, predicate or object, from the generator's graph
  arrays (entity: out + in degree; predicate: its triples). The arrays hold the dump without duplicate lines
  (WDBench: 1,253,567,798 of 1,257,169,959); their count reads lines.
- a root without walks (no triple in the graph) gets a fixed random vector, as their code gives a missing
  predicate; theirs would raise KeyError in training. Counted in rdf2vec/streaming_report.json.
  -> methods/gnce/rdf2vec/<dataset>/<dataset>_embeddings.json, {key: {"embedding", "occurence"}}, keys as GNCE looks
     them up: the term with every < and > removed (a typed literal's datatype IRI too).

Deployed GNCE (`gnce.rdf2vec.inductive`, E4b, decided 2026-12-23): their pipeline walks from the constants of every
split, test included. Deployed, only the training queries are known: `subset` keeps the walks that start at a
training constant, Word2Vec is fit on those alone, and `convert` runs over all roots as above, so a constant outside
that vocabulary gets the fixed random vector.

Runs as a plain script (no package imports): `occurrences` in the pipeline's env (numpy), `convert` in GNCE's env
(gensim):
    python src/pipeline/methods/gnce_walks.py occurrences --graph DIR --terms roots.json --predicates p.json --out occ.json
    python src/pipeline/methods/gnce_walks.py convert --model embeddings.model --terms roots.json --predicates p.json
        --occurrences occ.json --out embeddings.json --report report.json
    python src/pipeline/methods/gnce_walks.py subset --walks walks/walks.txt --roots train_roots.json --out DIR
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

# their generate_embeddings.py, get_embeddings: Word2Vec(epochs=10, vector_size=100) and
# RandomWalker(4, max_walks=5, with_reverse=True, md5_bytes=None); pyrdf2vec's Word2Vec adds min_count=0 to gensim's
# defaults (sg=0: CBOW, window 5)
WALKER = {"depth": 4, "num_walks": 5}
WORD2VEC = {"dimensions": 100, "epochs": 10, "window": 5, "min_count": 0, "sg": 0}
DIM = WORD2VEC["dimensions"]


def literal_token(literal):
    """As streaming_pyrdf2vec.literal_token: a literal's word in the walks."""
    return "lit:" + hashlib.md5(literal.encode()).hexdigest()


def is_variable(term):
    return term.startswith("?")


def key(term):
    """GNCE's lookup key of a query term: <iri> -> iri, a literal as it is."""
    return term[1:-1] if term.startswith("<") else term


def gnce_key(term):
    """The key GNCE looks a term up by (utils.py: every < and > removed, inside typed literals too)."""
    return term.replace("<", "").replace(">", "")


def query_terms(files):
    """(roots, predicates): keys of the constant subjects/objects and of the constant predicates."""
    roots, predicates = set(), set()
    for path in files:
        with open(path) as f:
            for record in json.load(f):
                for tr in record["triples"]:
                    roots.update(key(t) for t in (tr[0], tr[2]) if not is_variable(t))
                    if not is_variable(tr[1]):
                        predicates.add(key(tr[1]))
    return sorted(roots), sorted(predicates)


def _array(graph, name, manifest):
    a = manifest["arrays"][name]
    return np.memmap(Path(graph) / f"{name}.bin", dtype=np.dtype(a["dtype"]), mode="r", shape=(a["length"],))


def occurrences(graph, terms, predicates, block=1 << 21, log=print):
    """{key: triples with the term in any position} for `terms` (entities, literals) and `predicates`, read from the
    graph arrays (memory-mapped; the term strings are scanned in blocks, never loaded whole)."""
    graph = Path(graph)
    manifest = json.loads((graph / "manifest.json").read_text())
    offsets, data = _array(graph, "entity_offsets", manifest), _array(graph, "entity_data", manifest)
    out_ptr, in_ptr = _array(graph, "out_ptr", manifest), _array(graph, "in_ptr", manifest)
    wanted = {(t if t.startswith('"') else f"<{t}>").encode(): t for t in terms}
    occ = {t: 0 for t in terms}
    n, t0 = len(offsets) - 1, time.time()
    for a in range(0, n, block):
        b = min(a + block, n)
        offs = np.asarray(offsets[a:b + 1])
        buf = bytes(data[offs[0]:offs[-1]])
        rel = (offs - offs[0]).tolist()
        for j in range(b - a):
            t = wanted.get(buf[rel[j]:rel[j + 1]])
            if t is not None:
                i = a + j
                occ[t] = int(out_ptr[i + 1] - out_ptr[i] + in_ptr[i + 1] - in_ptr[i])
        if (a // block) % 20 == 0:
            log(f"  {b:,} of {n:,} entities scanned ({time.time() - t0:.0f}s)")
    p_offsets, p_data = _array(graph, "predicate_offsets", manifest), _array(graph, "predicate_data", manifest)
    p_iris, pool_ptr = np.asarray(_array(graph, "predicate_iris", manifest)), np.asarray(_array(graph, "pool_ptr", manifest))
    by_iri = {bytes(p_data[p_offsets[n_]:p_offsets[n_ + 1]]).decode(): i for i, n_ in enumerate(p_iris.tolist())}
    for p in predicates:
        i = by_iri.get(f"<{p}>")
        occ[p] = int(pool_ptr[i + 1] - pool_ptr[i]) if i is not None else 0
    return occ


def fixed_random(term):
    """A fixed vector in [0, 1) per term (as their utils give a missing predicate one), seeded by its md5."""
    seed = int.from_bytes(hashlib.md5(term.encode()).digest()[:4], "little")
    return np.random.RandomState(seed).rand(DIM).tolist()


def convert(model_path, terms, predicates, occ):
    """(their embeddings dict, report) from the trained Word2Vec."""
    from gensim.models import Word2Vec
    wv = Word2Vec.load(str(model_path)).wv
    out, report = {}, {"roots": len(terms), "roots_without_walks": 0, "literals": 0, "literals_without_walks": 0,
                       "predicates": len(predicates), "predicates_without_vector": 0, "examples_without_walks": []}
    for t in terms:
        literal = t.startswith('"')
        word = literal_token(t) if literal else t
        report["literals"] += literal
        if word in wv:
            vec = wv[word].tolist()
        else:
            vec = fixed_random(t)
            report["roots_without_walks"] += 1
            report["literals_without_walks"] += literal
            if len(report["examples_without_walks"]) < 10:
                report["examples_without_walks"].append(t)
        out[gnce_key(t)] = {"embedding": vec, "occurence": occ.get(t, 0)}
    for p in predicates:
        if p in wv:      # a predicate without a word stays out: their utils give it a fixed random vector
            out[gnce_key(p)] = {"embedding": wv[p].tolist(), "occurence": occ.get(p, 0)}
        else:
            report["predicates_without_vector"] += 1
    return out, report


def subset_walks(walks, roots, out_dir):
    """The walks starting at one of `roots` (keys), as streaming_pyrdf2vec.py's resumable output in out_dir:
    walks.txt plus walked_entities.txt listing every root, so the walker walks nothing and fits Word2Vec on these."""
    words = {literal_token(r) if r.startswith('"') else r for r in roots}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = total = 0
    with open(walks, encoding="utf-8") as f, open(out_dir / "walks.txt.tmp", "w", encoding="utf-8") as out:
        for line in f:
            total += 1
            first = line.split(" ", 1)[0].rstrip("\n")
            if first in words:
                out.write(line)
                kept += 1
    (out_dir / "walks.txt.tmp").replace(out_dir / "walks.txt")
    (out_dir / "walked_entities.txt").write_text("".join(f"{r}\n" for r in roots), encoding="utf-8")
    return {"roots": len(roots), "walks": total, "kept": kept}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("occurrences")
    s.add_argument("--graph", required=True)
    s.add_argument("--terms", required=True)
    s.add_argument("--predicates", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("convert")
    s.add_argument("--model", required=True)
    s.add_argument("--terms", required=True)
    s.add_argument("--predicates", required=True)
    s.add_argument("--occurrences", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--report", required=True)
    s = sub.add_parser("subset")
    s.add_argument("--walks", required=True)
    s.add_argument("--roots", required=True)
    s.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.command == "subset":
        print(json.dumps(subset_walks(args.walks, json.loads(Path(args.roots).read_text()), args.out)))
        return
    terms, predicates = json.loads(Path(args.terms).read_text()), json.loads(Path(args.predicates).read_text())
    if args.command == "occurrences":
        occ = occurrences(args.graph, terms, predicates)
        Path(args.out).write_text(json.dumps(occ))
        print(f"{sum(v > 0 for v in occ.values()):,} of {len(occ):,} terms in the graph")
        return
    out, report = convert(args.model, terms, predicates, json.loads(Path(args.occurrences).read_text()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.out).with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(args.out)
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
