"""
Converts Cassandra CQL column types into JSON Schema, the same role
sql_to_jsonschema.py plays for the database adapter: every Cassandra tool's
parameters get a real, typed schema built from the live `system_schema`
catalog instead of being hand-maintained in config, so
`jsonschema.validate()` can reject a malformed call before any CQL runs.

`system_schema.columns.type` reports a CQL type name, which is either a
simple name (`int`, `text`, `timestamp`) or a parameterized one
(`list<int>`, `map<text, frozen<list<int>>>`, `tuple<int, text>`). The
parameterized forms are parsed here recursively; anything unrecognized --
a custom type, a duration -- falls back to an open string schema, mirroring
the SQL mapper's permissive fallback.
"""

from __future__ import annotations

from typing import Any

#: Simple (non-parameterized) CQL type -> JSON Schema fragment.
_SIMPLE_TYPE_MAP: dict[str, dict[str, Any]] = {
    # integers
    "tinyint": {"type": "integer"},
    "smallint": {"type": "integer"},
    "int": {"type": "integer"},
    "bigint": {"type": "integer"},
    "varint": {"type": "integer"},
    "counter": {"type": "integer"},
    # fixed / floating point
    "decimal": {"type": "number"},
    "float": {"type": "number"},
    "double": {"type": "number"},
    # text
    "ascii": {"type": "string"},
    "text": {"type": "string"},
    "varchar": {"type": "string"},
    # boolean
    "boolean": {"type": "boolean"},
    # dates / times
    "timestamp": {"type": "string", "format": "date-time"},
    "date": {"type": "string", "format": "date"},
    "time": {"type": "string", "format": "time"},
    # identifiers / binary / addresses
    "uuid": {"type": "string", "format": "uuid"},
    "timeuuid": {"type": "string", "format": "uuid"},
    "inet": {"type": "string"},
    "blob": {"type": "string", "contentEncoding": "base64"},
}

#: Collection types that behave like a JSON array, keyed by CQL name.
_ARRAY_TYPES = {"list", "set"}


def _split_type_arguments(inner: str) -> list[str]:
    """Split a parameterized type's arguments on commas at depth zero, so
    `text, frozen<list<int>>` becomes two arguments rather than three."""
    arguments: list[str] = []
    depth = 0
    current: list[str] = []
    for char in inner:
        if char == "<":
            depth += 1
        elif char == ">":
            depth -= 1
        if char == "," and depth == 0:
            arguments.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        arguments.append(tail)
    return arguments


def cql_type_to_jsonschema(cql_type: str) -> dict[str, Any]:
    """Map one CQL type name (as `system_schema.columns.type` reports it) to
    a JSON Schema fragment. Unrecognized types fall back to an open string
    schema rather than rejecting the column outright."""
    text = (cql_type or "").strip()
    if not text:
        return {"type": "string"}

    # `frozen<...>` only changes the storage layout, not the value shape.
    if text.startswith("frozen<") and text.endswith(">"):
        return cql_type_to_jsonschema(text[len("frozen<") : -1])

    if "<" in text and text.endswith(">"):
        base, _, inner = text.partition("<")
        base = base.strip().lower()
        arguments = _split_type_arguments(inner[:-1])
        if base in _ARRAY_TYPES and arguments:
            return {"type": "array", "items": cql_type_to_jsonschema(arguments[0])}
        if base == "map":
            values = cql_type_to_jsonschema(arguments[1]) if len(arguments) > 1 else {}
            return {"type": "object", "additionalProperties": values}
        if base == "tuple":
            return {
                "type": "array",
                "items": {},
                "minItems": len(arguments),
                "maxItems": len(arguments),
            }
        # An unknown parameterized type: describe its first argument, which is
        # closer than falling back to a bare string.
        return cql_type_to_jsonschema(arguments[0]) if arguments else {"type": "string"}

    return dict(_SIMPLE_TYPE_MAP.get(text.lower(), {"type": "string"}))
