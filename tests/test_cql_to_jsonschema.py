from __future__ import annotations

import pytest

from legacy2mcp.schema.cql_to_jsonschema import cql_type_to_jsonschema


@pytest.mark.parametrize(
    ("cql_type", "expected"),
    [
        ("int", {"type": "integer"}),
        ("bigint", {"type": "integer"}),
        ("varint", {"type": "integer"}),
        ("counter", {"type": "integer"}),
        ("decimal", {"type": "number"}),
        ("double", {"type": "number"}),
        ("text", {"type": "string"}),
        ("varchar", {"type": "string"}),
        ("ascii", {"type": "string"}),
        ("boolean", {"type": "boolean"}),
        ("timestamp", {"type": "string", "format": "date-time"}),
        ("date", {"type": "string", "format": "date"}),
        ("time", {"type": "string", "format": "time"}),
        ("uuid", {"type": "string", "format": "uuid"}),
        ("timeuuid", {"type": "string", "format": "uuid"}),
        ("inet", {"type": "string"}),
        ("blob", {"type": "string", "contentEncoding": "base64"}),
    ],
)
def test_simple_types_map_to_their_json_equivalent(cql_type, expected):
    assert cql_type_to_jsonschema(cql_type) == expected


@pytest.mark.parametrize("cql_type", ["INT", " Text ", "BigInt"])
def test_type_names_are_case_and_space_insensitive(cql_type):
    assert cql_type_to_jsonschema(cql_type)["type"] in {"integer", "string"}


def test_list_and_set_become_arrays_of_their_element_type():
    assert cql_type_to_jsonschema("list<int>") == {"type": "array", "items": {"type": "integer"}}
    assert cql_type_to_jsonschema("set<text>") == {"type": "array", "items": {"type": "string"}}


def test_map_becomes_an_object_with_typed_values():
    assert cql_type_to_jsonschema("map<text, int>") == {
        "type": "object",
        "additionalProperties": {"type": "integer"},
    }


def test_tuple_becomes_a_fixed_length_array():
    assert cql_type_to_jsonschema("tuple<int, text>") == {
        "type": "array",
        "items": {},
        "minItems": 2,
        "maxItems": 2,
    }


def test_frozen_wrappers_are_unwrapped():
    assert cql_type_to_jsonschema("frozen<list<int>>") == {
        "type": "array",
        "items": {"type": "integer"},
    }
    assert cql_type_to_jsonschema("map<text, frozen<list<int>>>") == {
        "type": "object",
        "additionalProperties": {"type": "array", "items": {"type": "integer"}},
    }


def test_nested_arguments_are_split_on_top_level_commas_only():
    # A naive split would read `frozen<list<int>>` as two arguments.
    assert cql_type_to_jsonschema("map<text, frozen<list<int>>>")["additionalProperties"] == {
        "type": "array",
        "items": {"type": "integer"},
    }


@pytest.mark.parametrize("cql_type", ["duration", "custom_type", "", None])
def test_unknown_types_fall_back_to_an_open_string(cql_type):
    assert cql_type_to_jsonschema(cql_type) == {"type": "string"}
