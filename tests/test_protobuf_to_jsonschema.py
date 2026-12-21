from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import jsonschema
import pytest

# The grpc extra is optional: without protobuf this module is skipped.
pytest.importorskip("google.protobuf")

from google.protobuf import descriptor_pb2, descriptor_pool  # noqa: E402

from legacy2mcp.schema.protobuf_to_jsonschema import (  # noqa: E402
    ProtobufSchemaError,
    request_schema,
)

_F = descriptor_pb2.FieldDescriptorProto

SCALARS = [
    ("s", _F.TYPE_STRING),
    ("b", _F.TYPE_BOOL),
    ("raw", _F.TYPE_BYTES),
    ("d", _F.TYPE_DOUBLE),
    ("f", _F.TYPE_FLOAT),
    ("i32", _F.TYPE_INT32),
    ("si32", _F.TYPE_SINT32),
    ("sf32", _F.TYPE_SFIXED32),
    ("u32", _F.TYPE_UINT32),
    ("f32", _F.TYPE_FIXED32),
    ("i64", _F.TYPE_INT64),
    ("si64", _F.TYPE_SINT64),
    ("sf64", _F.TYPE_SFIXED64),
    ("u64", _F.TYPE_UINT64),
    ("f64", _F.TYPE_FIXED64),
    ("account_id", _F.TYPE_STRING),
]


def _message(
    fields: Sequence[tuple[Any, ...]],
    *,
    syntax: str = "proto3",
    extra: Callable[[Any, Any], Any] | None = None,
    name: str = "Req",
) -> Any:
    """A message descriptor `t.<name>` built from (name, type[, label]) tuples;
    `extra(file_proto, message_proto)` can add enums, oneofs and so on."""
    f = descriptor_pb2.FileDescriptorProto(name=f"{name}.proto", package="t", syntax=syntax)
    message = f.message_type.add(name=name)
    for number, (field_name, field_type, *label) in enumerate(fields, start=1):
        message.field.add(
            name=field_name,
            number=number,
            type=field_type,
            label=label[0] if label else _F.LABEL_OPTIONAL,
        )
    if extra:
        extra(f, message)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(f)
    return pool.FindMessageTypeByName(f"t.{name}")


def _valid(schema: dict[str, Any], instance: Any) -> bool:
    try:
        jsonschema.validate(instance=instance, schema=schema)
    except jsonschema.ValidationError:
        return False
    return True


def test_scalar_schema_is_closed_and_meta_valid():
    schema = request_schema(_message(SCALARS))
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert "required" not in schema  # proto3 fields are never required
    assert schema["properties"]["s"] == {"type": "string"}
    assert schema["properties"]["b"] == {"type": "boolean"}
    assert schema["properties"]["d"] == {"type": "number"}


def test_property_names_are_json_names():
    schema = request_schema(_message(SCALARS))
    assert "accountId" in schema["properties"]
    assert "account_id" not in schema["properties"]
    assert not _valid(schema, {"account_id": "a"})
    assert _valid(schema, {"accountId": "a"})


@pytest.mark.parametrize("name", ["i32", "si32", "sf32"])
def test_signed_32_bit_bounds(name):
    schema = request_schema(_message(SCALARS))
    assert _valid(schema, {name: -(2**31)})
    assert _valid(schema, {name: 2**31 - 1})
    assert not _valid(schema, {name: 2**31})
    assert not _valid(schema, {name: "1"})


@pytest.mark.parametrize("name", ["u32", "f32"])
def test_unsigned_32_bit_bounds(name):
    schema = request_schema(_message(SCALARS))
    assert _valid(schema, {name: 2**32 - 1})
    assert not _valid(schema, {name: 2**32})
    assert not _valid(schema, {name: -1})


@pytest.mark.parametrize("name", ["i64", "si64", "sf64"])
def test_signed_64_bit_are_decimal_strings(name):
    schema = request_schema(_message(SCALARS))
    assert _valid(schema, {name: "-9223372036854775808"})
    assert _valid(schema, {name: "9007199254740993"})
    assert not _valid(schema, {name: 5})  # a JSON number loses precision past 2**53
    assert not _valid(schema, {name: "1.5"})
    assert not _valid(schema, {name: "12345678901234567890"})  # 20 digits
    assert not _valid(schema, {name: "5\n"})  # `$` alone would match before "\n"


@pytest.mark.parametrize("name", ["u64", "f64"])
def test_unsigned_64_bit_are_decimal_strings(name):
    schema = request_schema(_message(SCALARS))
    assert _valid(schema, {name: "18446744073709551615"})
    assert not _valid(schema, {name: "-1"})
    assert not _valid(schema, {name: "123456789012345678901"})  # 21 digits
    assert not _valid(schema, {name: "5\n"})


# Every form ParseDict decodes correctly: padded and unpadded, standard and
# URL-safe alphabet.
VALID_BASE64 = ["", "AA==", "AA", "AAE=", "AAE", "AAEC", "AAECAw==", "+/8=", "-_8=", "-_8"]
# Malformed input, much of which ParseDict silently accepts anyway.
INVALID_BASE64 = [
    "==",
    "=",
    "A",
    "AA=",
    "AAAAA",
    "AAE==",
    "A===",
    "AA===",
    "AAE=AA",
    "AA==\n",
    "AAEC\n",
    "not base64!",
    "AA AA",
    "AA==AA==",
]


@pytest.mark.parametrize("value", VALID_BASE64)
def test_bytes_accept_protobuf_base64(value):
    from google.protobuf import json_format, wrappers_pb2

    assert _valid(request_schema(_message(SCALARS)), {"raw": value})
    json_format.ParseDict(value, wrappers_pb2.BytesValue())  # and ParseDict agrees


@pytest.mark.parametrize("value", INVALID_BASE64 + [1, None])
def test_bytes_reject_malformed_base64(value):
    assert not _valid(request_schema(_message(SCALARS)), {"raw": value})


def test_empty_message():
    assert request_schema(_message([])) == {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }


def test_proto2_required_fields_are_required():
    schema = request_schema(
        _message(
            [("id", _F.TYPE_STRING, _F.LABEL_REQUIRED), ("note", _F.TYPE_STRING)], syntax="proto2"
        )
    )
    assert schema["required"] == ["id"]
    assert not _valid(schema, {"note": "x"})
    assert _valid(schema, {"id": "x"})


@pytest.mark.parametrize(
    "fields, extra, fragment",
    [
        ([("tags", _F.TYPE_STRING, _F.LABEL_REPEATED)], None, "repeated"),
        (
            [],
            lambda f, m: (
                f.enum_type.add(name="Color").value.add(name="RED", number=0),
                m.field.add(
                    name="color",
                    number=1,
                    type=_F.TYPE_ENUM,
                    type_name=".t.Color",
                    label=_F.LABEL_OPTIONAL,
                ),
            ),
            "enum",
        ),
        (
            [],
            lambda f, m: (
                f.message_type.add(name="Inner"),
                m.field.add(
                    name="inner",
                    number=1,
                    type=_F.TYPE_MESSAGE,
                    type_name=".t.Inner",
                    label=_F.LABEL_OPTIONAL,
                ),
            ),
            "message",
        ),
        (
            [],
            lambda f, m: (
                m.oneof_decl.add(name="choice"),
                m.field.add(
                    name="a",
                    number=1,
                    type=_F.TYPE_STRING,
                    label=_F.LABEL_OPTIONAL,
                    oneof_index=0,
                ),
            ),
            "oneof",
        ),
    ],
)
def test_shapes_beyond_scalars_are_refused(fields, extra, fragment):
    with pytest.raises(ProtobufSchemaError, match=fragment) as info:
        request_schema(_message(fields, extra=extra))
    assert "t.Req" in str(info.value)
