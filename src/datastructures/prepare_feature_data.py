import base64
import codecs
import csv
import pickle
from datasketch import HyperLogLog
import json
import os
from typing import Tuple, Dict, Optional

import rdflib
import requests
from tqdm import tqdm

from src.datastructures.query import ProcessQuery


def read_queries(query_dir):
    dir_files = os.listdir(query_dir)
    queries_total = []
    for file in dir_files:
        if os.path.isdir(os.path.join(query_dir, file)):
            continue
        queries = []
        path = os.path.join(query_dir, file)
        with open(path, 'r') as f:
            raw_data = json.load(f)
        for i, data in tqdm(enumerate(raw_data)):
            tp_str, tp_rdflib = ProcessQuery.deconstruct_to_triple_pattern(data['query'])
            queries.append({
                "query": data['query'],
                "cardinality": data['y'],
                "triple_patterns": tp_str,
                "rdflib_patterns": tp_rdflib
            })
        queries_total.extend(queries)
    return queries_total


def calculate_occurrences(queries, env):
    occurrences = {}
    for query in tqdm(queries):
        for tp_rdflib in query['rdflib_patterns']:
            for entity in tp_rdflib:
                if type(entity) != rdflib.term.Variable and entity.n3() not in occurrences:
                    occurrence_entity = env.cardinality_term(entity.n3())
                    occurrences[entity.n3()] = occurrence_entity
    return occurrences


# Encodes dict {tp_str: cardinality}
def calculate_query_triple_pattern_cardinalities(queries, env):
    triple_pattern_cardinalities = {}
    for query in tqdm(queries):
        for tp_str in query['triple_patterns']:
            if tp_str not in triple_pattern_cardinalities:
                tp_cardinality = env.cardinality_triple_pattern(tp_str)
                triple_pattern_cardinalities[tp_str] = tp_cardinality
    return triple_pattern_cardinalities


def calculate_multiplicities_queries(queries, endpoint_url):
    print(endpoint_url)
    predicate_multiplicities = {}
    for query in tqdm(queries):
        for tp_str in query['triple_patterns']:
            predicate = tp_str.split()[1]
            if predicate not in predicate_multiplicities:
                multiplicity_predicate = extract_multiplicities(endpoint_url, predicate)
                predicate_multiplicities[predicate] = multiplicity_predicate[predicate]
    return predicate_multiplicities

def extract_multiplicities(
        endpoint_url: str,
        predicate: Optional[str] = None
) -> Dict[str, Tuple[float, float]]:
    """
    Extracts Subject-to-Object (M_so) and Object-to-Subject (M_os) multiplicities.

    Args:
        endpoint_url: The URL of the SPARQL endpoint.
        predicate: Optional specific predicate IRI (e.g., '<http://example.org/pred>').
                   If None, extracts metrics for all predicates in the database.

    Returns:
        Dictionary mapping predicate IRIs to (M_so, M_os) tuples.
    """

    if predicate:
        query = f"""
        SELECT (COUNT(?s) AS ?triples) (COUNT(DISTINCT ?s) AS ?subjects) (COUNT(DISTINCT ?o) AS ?objects)
        WHERE {{
            ?s {predicate} ?o .
        }}
        """
    else:
        query = """
        SELECT ?p (COUNT(?s) AS ?triples) (COUNT(DISTINCT ?s) AS ?subjects) (COUNT(DISTINCT ?o) AS ?objects)
        WHERE {
            ?s ?p ?o .
        }
        GROUP BY ?p
        """

    headers = {
        "Accept": "application/sparql-results+json",
        "Content-Type": "application/x-www-form-urlencoded"
    }

    response = requests.post(endpoint_url, data={"query": query}, headers=headers)
    response.raise_for_status()

    results = response.json()
    multiplicities = {}

    for binding in results["results"]["bindings"]:
        # If a specific predicate was passed, use it as the key; otherwise extract from binding
        p_iri = predicate if predicate else binding["p"]["value"]

        triples = float(binding["triples"]["value"])
        subjects = float(binding["subjects"]["value"])
        objects = float(binding["objects"]["value"])

        m_so = triples / subjects if subjects > 0 else 0.0
        m_os = triples / objects if objects > 0 else 0.0

        multiplicities[p_iri] = (m_so, m_os)

    return multiplicities


def _csv_lines(response):
    """The response body as lines that keep their '\\n' (as a file opened with newline='' gives them), so csv.reader
    sees quoted newlines. iter_content undoes the chunked transfer and raises if the connection breaks early."""
    decoder, rest = codecs.getincrementaldecoder('utf-8')(), ''
    for chunk in response.iter_content(chunk_size=1 << 20):
        parts = (rest + decoder.decode(chunk)).split('\n')
        rest = parts.pop()
        for part in parts:
            yield part + '\n'
    rest += decoder.decode(b'', final=True)
    if rest:
        yield rest


# A whole-predicate export can outlast QLever's default timeout (-s): WDBench P31's 90M subjects stream for ~17 min.
# QLever then ends the CSV early under HTTP 200 (caught by the COUNT(DISTINCT) check). A longer timeout needs the
# instance's access token, read from the environment and sent as a header.
LONG_TIMEOUT_S = 3600


def _long_request():
    """(params, headers) for a request that may run up to LONG_TIMEOUT_S, if QLEVER_ACCESS_TOKEN is set."""
    token = os.environ.get("QLEVER_ACCESS_TOKEN")
    if not token:
        return {}, {}
    return {'timeout': f"{LONG_TIMEOUT_S}s"}, {'Authorization': f"Bearer {token}"}


def _stream_distinct(endpoint_url, query, hll):
    """Adds each value of the query's one column to hll, read row by row from QLever's SPARQL CSV, and returns the
    number of rows (None for a failed query, which adds nothing, as with the JSON reply before). The value is the
    JSON result's 'value' (the IRI without <>, a literal's lexical form, a blank node's label): CSV writes the same
    strings, except a blank node as _:label. A literal whose text starts with "_:" is read as that blank node's
    label (one register at most)."""
    params, headers = _long_request()
    with requests.get(endpoint_url, params={'query': query, **params}, headers={'Accept': 'text/csv', **headers},
                      stream=True) as response:
        if response.status_code != 200:
            return None
        rows = csv.reader(_csv_lines(response))
        next(rows, None)                                    # header
        n = 0
        for row in rows:
            value = row[0]
            if value.startswith('_:'):
                value = value[2:]
            hll.update(value.encode('utf-8'))
            n += 1
        return n


def _count_distinct(endpoint_url, var, predicate):
    params, headers = _long_request()
    response = requests.get(endpoint_url, params={'query': f"SELECT (COUNT(DISTINCT ?{var}) AS ?n) WHERE "
                                                           f"{{ ?s {predicate} ?o }}", **params},
                            headers={'Accept': 'text/csv', **headers})
    response.raise_for_status()
    return int(response.text.splitlines()[1])


def calculate_hll_sketches(queries, endpoint_url, p=12, on_sketch=None):
    """
    Calculates HyperLogLog sketches for the domain (subjects) and
    range (objects) of each unique predicate in the query workload.
    on_sketch(predicate, sketch), if given, is called as each sketch is done (to checkpoint).

    p=12 yields an accuracy error of ~1.6%.
    """
    print(f"Calculating HLL sketches via: {endpoint_url}")
    hll_store = {}

    # 1. Extract all unique predicates across all queries
    unique_predicates = set()
    for query in queries:
        for tp_str in query['triple_patterns']:
            # Assuming tp_str is like "?s <http://predicate> ?o"
            predicate = tp_str.split()[1]
            unique_predicates.add(predicate)

    print(f"Found {len(unique_predicates)} unique predicates. Building sketches...")

    # 2. Query and build sketches for each predicate
    for predicate in tqdm(unique_predicates):
        domain_hll = HyperLogLog(p=p)
        range_hll = HyperLogLog(p=p)

        # All subjects (domain) and objects (range) of the predicate, streamed: a big predicate's DISTINCT list
        # (WDBench P2860: 252M triples) does not fit in memory as one JSON document.
        # A stream that ended early must not give a sketch of part of the values: the rows are checked against
        # COUNT(DISTINCT).
        for var, hll in (("s", domain_hll), ("o", range_hll)):
            n = _stream_distinct(endpoint_url, f"SELECT DISTINCT ?{var} WHERE {{ ?s {predicate} ?o }}", hll)
            if n is not None and n != (expected := _count_distinct(endpoint_url, var, predicate)):
                raise RuntimeError(f"HLL of {predicate} ?{var}: streamed {n:,} values, COUNT(DISTINCT) is {expected:,}")

        # Serialize HLL objects to base64 strings for JSON storage
        domain_b64 = base64.b64encode(pickle.dumps(domain_hll)).decode('utf-8')
        range_b64 = base64.b64encode(pickle.dumps(range_hll)).decode('utf-8')

        hll_store[predicate] = {
            "domain": domain_b64,
            "range": range_b64
        }
        if on_sketch is not None:
            on_sketch(predicate, hll_store[predicate])

    return hll_store