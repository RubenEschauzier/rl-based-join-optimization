"""rdflib 7.0's expandUnicodeEscapes reads \\u followed by 8 hex digits when it can (case-insensitive \\u(XXXX(XXXX)?)),
so "\\u81EA2001" (自 then 2001) fails as one code point. SPARQL: \\u takes exactly 4 hex digits, \\U exactly 8.
Importing this module installs the spec-conform expander in rdflib's SPARQL parser."""
import re

import rdflib.plugins.sparql.parser as _parser

_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})|\\U([0-9a-fA-F]{8})")


def expand_unicode_escapes(q: str) -> str:
    def expand(m):
        hex_digits = m.group(1) or m.group(2)
        try:
            return chr(int(hex_digits, 16))
        except (ValueError, OverflowError) as e:
            raise ValueError("Invalid unicode code point: " + hex_digits) from e
    return _ESCAPE.sub(expand, q)


_parser.expandUnicodeEscapes = expand_unicode_escapes
