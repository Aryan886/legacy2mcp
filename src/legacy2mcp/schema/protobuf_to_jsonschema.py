"""
Turns a gRPC request message descriptor into JSON Schema -- the gRPC
adapter's counterpart to graphql_to_jsonschema.py.

Only the *request* type is converted: it's what the caller sends, so the
schema is checked before anything reaches the backend. Responses are
never inspected here; they're converted at call time by
`json_format.MessageToDict`.

The schema describes the protobuf JSON mapping that `json_format.ParseDict`
reads: property names are each field's `json_name` (lowerCamelCase unless
the .proto overrides it), 64-bit integers are decimal strings (a JSON
number loses precision past 2**53), and `bytes` are base64 strings. Every
object is closed with `additionalProperties: false`.

Like the GraphQL mapper there is no permissive fallback: a field this
module can't map yet (repeated, enum, nested message, map, oneof) is an
error, never a free-form `object`.

`google.protobuf` is imported lazily, inside the function, so importing
this module doesn't need the grpc extra.
"""

from __future__ import annotations

from typing import Any

_INT32 = {"type": "integer", "minimum": -(2**31), "maximum": 2**31 - 1}
_UINT32 = {"type": "integer", "minimum": 0, "maximum": 2**32 - 1}
# jsonschema checks `pattern` with Python's re.search, where `$` also
# matches before a trailing newline; `(?!\n)` closes that (and is valid
# ECMA-262 regex for other validators).
_END = "$(?!\\n)"
# The pattern bounds the digit count; ParseDict enforces the exact range.
_INT64 = {"type": "string", "pattern": f"^-?[0-9]{{1,19}}{_END}"}
_UINT64 = {"type": "string", "pattern": f"^[0-9]{{1,20}}{_END}"}
# Base64 in the standard or URL-safe alphabet, padded or unpadded, as
# ParseDict reads it. The structure is checked too: ParseDict silently
# accepts malformed input such as "==" or "AA=", so the schema rejects it.
_B64 = "[A-Za-z0-9+/_-]"
_BYTES = {
    "type": "string",
    "pattern": f"^(?:{_B64}{{4}})*(?:{_B64}{{2}}(?:==)?|{_B64}{{3}}=?)?{_END}",
}


class ProtobufSchemaError(ValueError):
    """The request message can't be exposed as a tool input as written."""


def _scalar_schemas() -> dict[int, dict[str, Any]]:
    from google.protobuf.descriptor import FieldDescriptor as F

    return {
        F.TYPE_STRING: {"type": "string"},
        F.TYPE_BOOL: {"type": "boolean"},
        F.TYPE_BYTES: _BYTES,
        F.TYPE_DOUBLE: {"type": "number"},
        F.TYPE_FLOAT: {"type": "number"},
        F.TYPE_INT32: _INT32,
        F.TYPE_SINT32: _INT32,
        F.TYPE_SFIXED32: _INT32,
        F.TYPE_UINT32: _UINT32,
        F.TYPE_FIXED32: _UINT32,
        F.TYPE_INT64: _INT64,
        F.TYPE_SINT64: _INT64,
        F.TYPE_SFIXED64: _INT64,
        F.TYPE_UINT64: _UINT64,
        F.TYPE_FIXED64: _UINT64,
    }


def _unsupported(field: Any) -> str | None:
    from google.protobuf.descriptor import FieldDescriptor as F

    if field.is_repeated:
        return "repeated"
    if field.containing_oneof is not None:
        return "oneof"
    if field.type == F.TYPE_ENUM:
        return "enum"
    if field.type in (F.TYPE_MESSAGE, F.TYPE_GROUP):
        return "message"
    return None


def request_schema(message: Any) -> dict[str, Any]:
    """JSON Schema for a request message `Descriptor`."""
    scalars = _scalar_schemas()
    properties: dict[str, Any] = {}
    required: list[str] = []
    for field in message.fields:
        kind = _unsupported(field)
        if kind is not None or field.type not in scalars:
            raise ProtobufSchemaError(
                f"{message.full_name}.{field.name}: {kind or 'this'} fields are not supported "
                f"in a gRPC request yet."
            )
        properties[field.json_name] = dict(scalars[field.type])
        if field.is_required:
            required.append(field.json_name)

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema
