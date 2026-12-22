"""
gRPC adapter.

Exposes one MCP tool per unary RPC allowlisted in config. A method is a
read when its name starts with a read verb (see `is_read_method`) or its
operation says `read_only: true`; everything else, and anything marked
`write: true`, is a write, hidden unless `allow_write_operations: true`.
Hidden tools are never put in the tool index, so `invoke()` rejects them
too. Streaming RPCs fail startup. Message types
come from a precompiled FileDescriptorSet (`protoc --descriptor_set_out
--include_imports`, files in any order), loaded into a DescriptorPool of this adapter's own --
never the process-wide default pool -- so request and response types
resolve only against what this backend declared. Each tool's input schema
is the request message's protobuf JSON mapping (see
schema/protobuf_to_jsonschema.py); arguments are encoded with
`json_format.ParseDict` and the response decoded with `MessageToDict`,
both through that pool.

Calls use TLS unless `insecure: true`, with an optional bearer token on
every call. Each has a deadline and a response-size cap, and is never
retried.

Errors never carry backend text: a failed call reports the gRPC status
code name only, and the original exception is dropped (`from None`), so
`details()`, `debug_error_string()` and peer addresses never reach the
caller, the audit log or a traceback.

`grpc` and `google.protobuf` are imported inside methods, so the core
install works without the grpc extra.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from legacy2mcp.adapters.base import AdapterError, BaseAdapter, ToolDefinition
from legacy2mcp.config import GrpcAdapterSettings, GrpcOperationSettings
from legacy2mcp.discovery.heuristics import looks_like_write
from legacy2mcp.schema.protobuf_to_jsonschema import ProtobufSchemaError, request_schema

logger = logging.getLogger("legacy2mcp.grpc")

_READ_VERBS = ("get", "list", "read", "fetch", "find", "search", "describe")
# What may follow a read verb: the start of the next word, or nothing.
_WORD_START = frozenset(string.ascii_uppercase + string.digits + "_")


def is_read_method(name: str) -> bool:
    """True when `name` starts with a read verb as a whole word.

    Only the verb is compared case-insensitively; the character after it
    must be an uppercase ASCII letter, a digit or `_`, or the name must end
    there. So `GetAccount`, `getAccount`, `get_account` and `Get` are reads,
    while `Getaway`, `Listen` and `Fetcher` are not."""
    for verb in _READ_VERBS:
        if name[: len(verb)].lower() == verb:
            rest = name[len(verb) :]
            if not rest or rest[0] in _WORD_START:
                return True
    return False


def _classify(op: GrpcOperationSettings) -> tuple[bool, str]:
    """(is_write, classification_source) for one listed unary operation."""
    if op.write:
        return True, "write_override"
    if op.read_only:
        return False, "read_only_override"
    return not is_read_method(op.method), "verb"


class _DescriptorSetProblem(Exception):
    """Why a set of FileDescriptorProtos can't be ordered for a pool."""


_REBUILD = "Rebuild it with protoc --include_imports."
_MAX_FIELD_NUMBER = 2**29 - 1
# Reserved for the protobuf implementation; protoc refuses them.
_RESERVED_FIELD_NUMBERS = range(19000, 20000)


_NOT_UTF8 = f"has a string that is not valid UTF-8. {_REBUILD}"


def _valid_file_name(name: str) -> bool:
    """Non-empty and free of control characters. File names are only keys
    in the pool, never opened, but they are echoed in error messages and
    the audit log, so they must not be able to break a line. Any other
    Unicode, such as a non-ASCII letter, is fine."""
    return bool(name) and all(ch.isprintable() for ch in name)


def _check_utf8_names(file_proto: Any) -> None:
    """upb parses a file name or import that isn't valid UTF-8 and hands it
    back as `bytes`; the pure-Python runtime refuses it while parsing. Both
    end in the same message."""
    if not isinstance(file_proto.name, str) or not all(
        isinstance(dep, str) for dep in file_proto.dependency
    ):
        raise _DescriptorSetProblem(_NOT_UTF8)


def _check_field_number(where: str, number: int) -> None:
    if not 1 <= number <= _MAX_FIELD_NUMBER or number in _RESERVED_FIELD_NUMBERS:
        raise _DescriptorSetProblem(
            f"{where} has invalid number {number}; field numbers are 1 to "
            f"{_MAX_FIELD_NUMBER}, excluding 19000 to 19999. {_REBUILD}"
        )


def _check_message(file_label: str, message: Any, scope: str) -> None:
    full_name = f"{scope}.{message.name}" if scope else message.name
    numbers: set[int] = set()
    names: set[str] = set()
    for field in message.field:
        where = f"{file_label}: field {field.name!a} in {full_name!a}"
        _check_field_number(where, field.number)
        if field.number in numbers:
            raise _DescriptorSetProblem(
                f"{file_label}: {full_name!a} has two fields numbered {field.number}. {_REBUILD}"
            )
        if field.name in names:
            raise _DescriptorSetProblem(
                f"{file_label}: {full_name!a} has two fields named {field.name!a}. {_REBUILD}"
            )
        numbers.add(field.number)
        names.add(field.name)
        if field.HasField("oneof_index") and not 0 <= field.oneof_index < len(message.oneof_decl):
            raise _DescriptorSetProblem(
                f"{where} has oneof_index {field.oneof_index}, which is out of range. {_REBUILD}"
            )
    for extension in message.extension:
        _check_field_number(f"{file_label}: extension {extension.name!a}", extension.number)
    for nested in message.nested_type:
        _check_message(file_label, nested, full_name)


def _check_structure(files: Any) -> None:
    """Refuse what the two protobuf runtimes treat differently.

    upb rejects these files when they're added; the pure-Python runtime
    accepts some of them silently (zero, out-of-range or duplicate field
    numbers), raises IndexError or KeyError on others (out-of-range
    dependency and oneof indexes, empty import names), and loops forever
    building a class for a negative field number. Checking first gives one
    behaviour and one message under both. Names from inside a file are
    shown escaped (`!a`), so none can break a log line."""
    if not files:
        raise _DescriptorSetProblem(
            "has no files. Build it with protoc --descriptor_set_out --include_imports."
        )
    for position, file_proto in enumerate(files, start=1):
        _check_utf8_names(file_proto)
        if not file_proto.name:
            raise _DescriptorSetProblem(f"has a file with no name (file {position}). {_REBUILD}")
        if not _valid_file_name(file_proto.name):
            raise _DescriptorSetProblem(
                f"has a file name with a control character (file {position}). {_REBUILD}"
            )
        file_label = f"has an invalid file '{file_proto.name}'"
        for dep in file_proto.dependency:
            if not _valid_file_name(dep):
                raise _DescriptorSetProblem(
                    f"{file_label}: an import has no name or a control character. {_REBUILD}"
                )
        for kind in ("public_dependency", "weak_dependency"):
            for index in getattr(file_proto, kind):
                if not 0 <= index < len(file_proto.dependency):
                    raise _DescriptorSetProblem(
                        f"{file_label}: {kind} index {index} is out of range. {_REBUILD}"
                    )
        for extension in file_proto.extension:
            _check_field_number(f"{file_label}: extension {extension.name!a}", extension.number)
        for message in file_proto.message_type:
            _check_message(file_label, message, file_proto.package)


def _dependency_order(files: Any) -> list[Any]:
    """The files in an order `DescriptorPool.Add` accepts: each after
    every file it imports.

    A FileDescriptorSet isn't guaranteed to list imports first, and `Add`
    refuses a file whose imports aren't in the pool yet. Duplicates are
    settled before any ordering: a file repeated identically is used once,
    while two different files with one name are refused, since which one
    wins would otherwise depend on their order in the set. Each file's
    structure is checked first (`_check_structure`)."""
    _check_structure(files)
    by_name: dict[str, Any] = {}
    for file_proto in files:
        seen = by_name.get(file_proto.name)
        if seen is None:
            by_name[file_proto.name] = file_proto
        elif seen != file_proto:
            raise _DescriptorSetProblem(
                f"has two different files named '{file_proto.name}'. "
                f"Rebuild it with protoc --include_imports."
            )

    ordered: list[Any] = []
    added: set[str] = set()
    pending = list(by_name.values())
    while pending:
        ready = [f for f in pending if all(dep in added for dep in f.dependency)]
        if not ready:
            for file_proto in pending:
                for dep in file_proto.dependency:
                    if dep not in by_name:
                        raise _DescriptorSetProblem(
                            f"is missing '{dep}', which '{file_proto.name}' imports. "
                            f"Rebuild it with protoc --include_imports."
                        )
            names = ", ".join(f"'{f.name}'" for f in pending)
            raise _DescriptorSetProblem(
                f"has an import cycle among these files: {names}. protoc refuses import "
                f"cycles, so this set was not built by protoc. {_REBUILD}"
            )
        for file_proto in ready:
            ordered.append(file_proto)
            added.add(file_proto.name)
        pending = [f for f in pending if f.name not in added]
    return ordered


@dataclass
class _Rpc:
    path: str
    request_cls: Any
    response_cls: Any
    request_type: str
    response_type: str


class GrpcAdapter(BaseAdapter):
    adapter_type = "grpc"

    def __init__(self, adapter_id: str, settings: GrpcAdapterSettings):
        super().__init__(adapter_id, settings.model_dump())
        self.settings = settings
        self._pool: Any = None
        self._channel: Any = None
        # Set by discover_tools(); None means plaintext (`insecure: true`).
        self._credentials: Any = None
        # tool name -> resolved RPC; only exposed tools are in here.
        self._tool_index: dict[str, _Rpc] = {}

    def _tool_name(self, method: str) -> str:
        return f"{self.adapter_id}_{method}"

    def _require_grpc_extra(self) -> None:
        try:
            import google.protobuf  # noqa: F401
            import grpc  # noqa: F401
        except ImportError:
            raise AdapterError(
                f"Adapter '{self.adapter_id}': the gRPC adapter needs the grpc extra. "
                f'Install it with: pip install "legacy2mcp[grpc]"'
            ) from None

    def _channel_credentials(self) -> Any:
        """TLS credentials, with the bearer token when one is configured;
        None for plaintext. Reads the environment, so a missing or unusable
        value fails startup."""
        import grpc

        if self.settings.insecure:
            logger.warning(
                "Adapter '%s' uses a plaintext gRPC channel (insecure: true): traffic is "
                "neither encrypted nor authenticated.",
                self.adapter_id,
            )
            return None
        try:
            ca_bundle = self.settings.resolve_ca_bundle()
            token = self.settings.resolve_token()
        except ValueError as exc:  # names the variable, never its value
            raise AdapterError(f"Adapter '{self.adapter_id}': {exc}") from None
        credentials = grpc.ssl_channel_credentials(root_certificates=ca_bundle)
        if token is None:
            return credentials
        return grpc.composite_channel_credentials(
            credentials, grpc.access_token_call_credentials(token)
        )

    # --- discovery --------------------------------------------------------

    def _load_descriptor_set(self) -> Any:
        from google.protobuf import descriptor_pb2, descriptor_pool
        from google.protobuf.message import DecodeError

        path = Path(self.settings.descriptor_set)
        try:
            data = path.read_bytes()
        except (OSError, ValueError):
            # ValueError: a NUL in the path. Settings validation refuses
            # one; this covers a settings object built without validation.
            raise AdapterError(
                f"Adapter '{self.adapter_id}': descriptor_set '{path}' could not be read."
            ) from None
        try:
            descriptor_set = descriptor_pb2.FileDescriptorSet.FromString(data)
        except DecodeError:
            raise AdapterError(
                f"Adapter '{self.adapter_id}': descriptor_set '{path}' is not a FileDescriptorSet."
            ) from None
        except UnicodeDecodeError:
            # The pure-Python runtime checks UTF-8 while parsing; upb leaves
            # it to _check_utf8_names.
            raise AdapterError(
                f"Adapter '{self.adapter_id}': descriptor_set '{path}' {_NOT_UTF8}"
            ) from None

        prefix = f"Adapter '{self.adapter_id}': descriptor_set '{path}'"
        try:
            ordered = _dependency_order(descriptor_set.file)
        except _DescriptorSetProblem as problem:
            raise AdapterError(f"{prefix} {problem}") from None

        pool = descriptor_pool.DescriptorPool()
        for file_proto in ordered:
            try:
                # upb builds the file in Add and returns it. The pure-Python
                # runtime only stores it and returns None, building on first
                # lookup, so look it up now: a broken file then fails here
                # under either runtime, not later as a missing service.
                # (upb's FindFileByName can't find a file with a non-ASCII
                # name, so it is only used when Add returned None.)
                if pool.Add(file_proto) is None:
                    pool.FindFileByName(file_proto.name)
            except Exception:
                # _check_structure covers every known runtime difference;
                # anything else either runtime refuses ends up here, as one
                # controlled message.
                raise AdapterError(
                    f"{prefix} could not be loaded (file '{file_proto.name}'). "
                    f"Rebuild it with protoc --include_imports."
                ) from None
        return pool

    def _resolve(self, pool: Any, op: GrpcOperationSettings) -> Any:
        label = f"{op.service}/{op.method}"
        try:
            service = pool.FindServiceByName(op.service)
        except KeyError:
            raise AdapterError(
                f"Adapter '{self.adapter_id}': service '{op.service}' is not in descriptor_set."
            ) from None
        method = service.methods_by_name.get(op.method)
        if method is None:
            raise AdapterError(
                f"Adapter '{self.adapter_id}': service '{op.service}' has no method '{op.method}'."
            )
        if method.client_streaming or method.server_streaming:
            raise AdapterError(
                f"Adapter '{self.adapter_id}': {label} is a streaming RPC; only unary RPCs "
                f"can be exposed."
            )
        return method

    def discover_tools(self) -> list[ToolDefinition]:
        # Start from nothing: a repeat must not keep a channel holding old
        # credentials, and a failed one must leave no tool callable.
        self.close()
        self._credentials = None
        self._pool = None
        self._tool_index = {}

        self._require_grpc_extra()
        from google.protobuf import message_factory

        self._credentials = self._channel_credentials()
        pool = self._load_descriptor_set()
        tools: list[ToolDefinition] = []
        index: dict[str, _Rpc] = {}
        for op in self.settings.operations:
            # Every listed method must exist and be unary, exposed or not.
            method = self._resolve(pool, op)
            is_write, source = _classify(op)
            label = f"{op.service}/{op.method}"
            if is_write and not self.settings.allow_write_operations:
                logger.info(
                    "Skipping gRPC method %s on adapter '%s': it is a write (%s) and "
                    "allow_write_operations is false.",
                    label,
                    self.adapter_id,
                    source,
                )
                continue
            if op.read_only and looks_like_write(op.method):
                logger.warning(
                    "gRPC method %s on adapter '%s' is marked read_only but its name looks "
                    "like a write; it is exposed as a read.",
                    label,
                    self.adapter_id,
                )
            try:
                schema = request_schema(method.input_type)
            except ProtobufSchemaError as exc:
                raise AdapterError(f"Adapter '{self.adapter_id}': {label}: {exc}") from None
            tool_name = self._tool_name(op.method)
            index[tool_name] = _Rpc(
                path=f"/{op.service}/{op.method}",
                request_cls=message_factory.GetMessageClass(method.input_type),
                response_cls=message_factory.GetMessageClass(method.output_type),
                request_type=method.input_type.full_name,
                response_type=method.output_type.full_name,
            )
            tools.append(
                ToolDefinition(
                    name=tool_name,
                    description=f"gRPC {label} (adapter: {self.adapter_id}).",
                    input_schema=copy.deepcopy(schema),
                    metadata={
                        "adapter_type": "grpc",
                        "adapter_id": self.adapter_id,
                        "grpc_service": op.service,
                        "grpc_method": op.method,
                        "write": is_write,
                        "side_effect": "write" if is_write else "read",
                        "classification_source": source,
                    },
                )
            )
        self._pool = pool
        self._tool_index = index
        return tools

    # --- invocation -------------------------------------------------------

    def _channel_for_calls(self) -> Any:
        if self._channel is None:
            import grpc

            options = [
                ("grpc.max_receive_message_length", self.settings.max_response_bytes),
                # Not even a retry policy the server publishes may repeat a call.
                ("grpc.enable_retries", 0),
            ]
            target = self.settings.target
            if self._credentials is None:
                self._channel = grpc.insecure_channel(target, options=options)
            else:
                self._channel = grpc.secure_channel(target, self._credentials, options=options)
        return self._channel

    async def invoke(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        rpc = self._tool_index.get(tool_name)
        if rpc is None:
            raise AdapterError(f"Unknown tool '{tool_name}' for adapter '{self.adapter_id}'.")

        self._require_grpc_extra()
        import grpc
        from google.protobuf import json_format

        # Encoding and decoding happen here, not in serializer callbacks
        # handed to grpc: grpc logs a callback's exception with its text,
        # which for a malformed response is backend-controlled. The channel
        # only ever carries bytes.
        try:
            request = json_format.ParseDict(
                arguments, rpc.request_cls(), descriptor_pool=self._pool
            )
            request_bytes = request.SerializeToString()
        except Exception:
            raise AdapterError(
                f"{tool_name}: arguments could not be encoded as {rpc.request_type}."
            ) from None

        try:
            call = self._channel_for_calls().unary_unary(rpc.path)
        except Exception:
            raise AdapterError(
                f"{tool_name}: the gRPC channel to {self.settings.target} could not be set up."
            ) from None

        try:
            response_bytes = await asyncio.to_thread(
                call, request_bytes, timeout=self.settings.timeout_seconds
            )
        except grpc.RpcError as exc:
            code = exc.code() if isinstance(exc, grpc.Call) else None
            name = code.name if isinstance(code, grpc.StatusCode) else "UNKNOWN"
            logger.info(
                "gRPC call %s on adapter '%s' returned %s.", rpc.path, self.adapter_id, name
            )
            if code is grpc.StatusCode.DEADLINE_EXCEEDED:
                problem = f"no response within {self.settings.timeout_seconds:g}s ({name})"
            elif code is grpc.StatusCode.RESOURCE_EXHAUSTED:
                # The server's own quota or our max_response_bytes: only the
                # details tell them apart, and those are never read.
                problem = f"backend or transport limit reached ({name})"
            else:
                problem = f"backend returned {name}"
            raise AdapterError(f"{tool_name}: {problem}.") from None
        except Exception:
            raise AdapterError(f"{tool_name}: the call could not be made.") from None

        try:
            response = rpc.response_cls.FromString(response_bytes)
            return json_format.MessageToDict(
                response,
                descriptor_pool=self._pool,
                preserving_proto_field_name=False,
                always_print_fields_with_no_presence=True,
                use_integers_for_enums=False,
            )
        except Exception:
            raise AdapterError(
                f"{tool_name}: response could not be decoded as {rpc.response_type}."
            ) from None

    def close(self) -> None:
        if self._channel is not None:
            self._channel.close()
            self._channel = None
