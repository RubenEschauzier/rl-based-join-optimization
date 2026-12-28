"""The graph's spelling of a query's terms. A dump may write é as \\u00E9 (WDBench); the split's `triples` keep that,
but labels/ holds rdflib's decoded patterns. A method that looks terms up as strings needs the dump's spelling."""
import re

ESCAPE = re.compile(r"\\\\|\\u([0-9A-Fa-f]{4})|\\U([0-9A-Fa-f]{8})")


def decoded(term):
    """The term with \\uXXXX and \\UXXXXXXXX as characters; an escaped backslash stays as it is."""
    return ESCAPE.sub(lambda m: chr(int(m.group(1) or m.group(2), 16)) if m.group(1) or m.group(2) else m.group(0), term)


def graph_spelling(patterns, triples):
    """`patterns` ("s p o ." strings, decoded) with the terms written as in the same query's `triples`."""
    spelled = {decoded(t): t for tr in triples for t in tr[:3] if ESCAPE.search(t) and decoded(t) != t}
    if not spelled:
        return patterns
    out = []
    for pattern in patterns:
        s, p, o = pattern.split(" ", 2)
        o, end = (o[:-2], " .") if o.endswith(" .") else (o, "")
        out.append(" ".join(spelled.get(t, t) for t in (s, p, o)) + end)
    return out
