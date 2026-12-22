from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError as PydanticValidationError

from legacy2mcp.adapters.base import AdapterError
from legacy2mcp.config import (
    AdapterConfig,
    AuditConfig,
    GrpcAdapterSettings,
    Legacy2McpConfig,
    SecurityConfig,
    ServerConfig,
    load_config,
)

# The grpc extra is optional: without it this module is skipped and the
# rest of the suite still runs on the core install.
pytest.importorskip("grpc")

import grpc  # noqa: E402
from google.protobuf import descriptor_pb2  # noqa: E402
from google.protobuf.descriptor_pb2 import FieldDescriptorProto as _FIELD  # noqa: E402

from legacy2mcp.adapters.grpc_adapter import GrpcAdapter, is_read_method  # noqa: E402
from legacy2mcp.capabilities import summarize_capabilities  # noqa: E402
from legacy2mcp.server import Legacy2McpApp  # noqa: E402
from tests.grpc_test_service import (  # noqa: E402
    CA_CERT,
    LEGACY_SERVICE,
    SERVICE,
    AccountServer,
    file_descriptor,
    well_known_files,
    write_descriptor_set,
)


def _config(
    descriptor_set: Path, target: str = "127.0.0.1:50051", **overrides: Any
) -> dict[str, Any]:
    config = {
        "target": target,
        "insecure": True,
        "descriptor_set": str(descriptor_set),
        "timeout_seconds": 5,
        "operations": [{"service": SERVICE, "method": "GetAccount"}],
    }
    config.update(overrides)
    return config


def _adapter(descriptor_set: Path, **overrides: Any) -> GrpcAdapter:
    return GrpcAdapter(
        "bank", GrpcAdapterSettings.model_validate(_config(descriptor_set, **overrides))
    )


@pytest.fixture
def descriptor_set(tmp_path: Path) -> Path:
    return write_descriptor_set(tmp_path / "bank.protoset")


@pytest.fixture
def server() -> Iterator[AccountServer]:
    with AccountServer() as running:
        yield running


# --- settings -------------------------------------------------------------


@pytest.mark.parametrize("timeout", [float("inf"), float("nan"), 0, -1, 301])
def test_timeout_must_be_finite_and_bounded(descriptor_set, timeout):
    with pytest.raises(PydanticValidationError, match="timeout_seconds"):
        GrpcAdapterSettings.model_validate(_config(descriptor_set, timeout_seconds=timeout))


def test_timeout_upper_bound_is_inclusive(descriptor_set):
    settings = GrpcAdapterSettings.model_validate(_config(descriptor_set, timeout_seconds=300))
    assert settings.timeout_seconds == 300


@pytest.mark.parametrize("size", [0, -1, 64 * 1024 * 1024 + 1])
def test_max_response_bytes_is_bounded(descriptor_set, size):
    with pytest.raises(PydanticValidationError, match="max_response_bytes"):
        GrpcAdapterSettings.model_validate(_config(descriptor_set, max_response_bytes=size))


def test_defaults(descriptor_set):
    raw = _config(descriptor_set)
    del raw["insecure"], raw["timeout_seconds"]
    settings = GrpcAdapterSettings.model_validate(raw)
    assert settings.insecure is False
    assert settings.timeout_seconds == 15
    assert settings.max_response_bytes == 4 * 1024 * 1024
    assert settings.allow_write_operations is False


@pytest.mark.parametrize(
    "target",
    [
        "https://bank.example.com:443",
        "dns:///bank:443",
        "bank.example.com",
        "bank:0",
        "bank:65536",
        "",
        # full-string match: no trailing newline or junk
        "bank.example.com:443\n",
        "bank.example.com:443/x",
        " bank.example.com:443",
        # IPv6 must be a real, bracketed address
        "::1:50051",
        "[::1:50051",
        "[::g]:50051",
        "[1:2:3:4:5:6:7:8:9]:50051",
        "[fe80::1%eth0]:50051",
        "[]:50051",
        # IPv4 must be a real address
        "999.1.1.1:443",
        "1.2.3:443",
        "1.2.3.4.5:443",
        # DNS labels
        "-bank.example.com:443",
        "bank-.example.com:443",
        "bank..example.com:443",
        ".bank.example.com:443",
        "bank.example.com.:443",
        "bank_1.example.com:443",
        "b" * 64 + ".example.com:443",
        ".".join(["a" * 63] * 4) + ":443",  # 255 characters
        "user@bank:443",
    ],
)
def test_target_is_host_and_port_only(descriptor_set, target):
    with pytest.raises(PydanticValidationError, match="target"):
        GrpcAdapterSettings.model_validate(_config(descriptor_set, target=target))


@pytest.mark.parametrize(
    "target",
    [
        "bank.example.com:443",
        "localhost:1",
        "bank-1.example.com:65535",
        "127.0.0.1:50051",
        "[::1]:50051",
        "[2001:db8::8a2e:370:7334]:443",
        "[::ffff:192.0.2.1]:443",
        "b" * 63 + ".example.com:443",
        "1bank.example.com:443",
    ],
)
def test_valid_targets(descriptor_set, target):
    assert (
        GrpcAdapterSettings.model_validate(_config(descriptor_set, target=target)).target == target
    )


@pytest.mark.parametrize(
    "operation",
    [
        {"service": "bank/AccountService", "method": "GetAccount"},
        {"service": ".bank.AccountService", "method": "GetAccount"},
        {"service": SERVICE, "method": "Get.Account"},
        {"service": SERVICE, "method": "/GetAccount"},
        {"service": SERVICE, "method": "GetAccount", "unknown": 1},
        # full-string match: a trailing newline is not part of a name
        {"service": SERVICE + "\n", "method": "GetAccount"},
        {"service": SERVICE, "method": "GetAccount\n"},
        {"service": "bank..AccountService", "method": "GetAccount"},
        {"service": "bank.AccountService.", "method": "GetAccount"},
        {"service": "bank.1Account", "method": "GetAccount"},
        {"service": SERVICE, "method": "1GetAccount"},
        {"service": SERVICE, "method": ""},
        {"service": "", "method": "GetAccount"},
    ],
)
def test_operation_names_are_validated(descriptor_set, operation):
    with pytest.raises(PydanticValidationError):
        GrpcAdapterSettings.model_validate(_config(descriptor_set, operations=[operation]))


def test_unknown_keys_are_rejected(descriptor_set):
    with pytest.raises(PydanticValidationError, match="extra"):
        GrpcAdapterSettings.model_validate(_config(descriptor_set, retries=3))


def test_adapter_config_accepts_grpc_type(descriptor_set):
    adapter_config = AdapterConfig(id="bank", type="grpc", config=_config(descriptor_set))
    assert adapter_config.grpc_settings().operations[0].method == "GetAccount"


def test_overrides_default_to_off(descriptor_set):
    [op] = GrpcAdapterSettings.model_validate(_config(descriptor_set)).operations
    assert op.read_only is False
    assert op.write is False


def test_both_overrides_on_one_operation_is_an_error(descriptor_set):
    operation = {"service": SERVICE, "method": "AccountSummary", "read_only": True, "write": True}
    with pytest.raises(PydanticValidationError, match="read_only.*write"):
        GrpcAdapterSettings.model_validate(_config(descriptor_set, operations=[operation]))


@pytest.mark.parametrize(
    "operations",
    [
        # the same method name in two services
        [
            {"service": SERVICE, "method": "GetAccount"},
            {"service": LEGACY_SERVICE, "method": "GetAccount"},
        ],
        # the same operation listed twice
        [
            {"service": SERVICE, "method": "GetAccount"},
            {"service": SERVICE, "method": "GetAccount", "read_only": True},
        ],
    ],
)
def test_duplicate_tool_names_are_an_error(descriptor_set, operations):
    with pytest.raises(PydanticValidationError, match="same tool name.*GetAccount"):
        GrpcAdapterSettings.model_validate(_config(descriptor_set, operations=operations))


# --- tools ----------------------------------------------------------------


def test_get_rpc_becomes_a_tool(descriptor_set):
    adapter = _adapter(descriptor_set)
    try:
        [tool] = adapter.discover_tools()
    finally:
        adapter.close()
    assert tool.name == "bank_GetAccount"
    assert tool.input_schema == {
        "type": "object",
        "properties": {"accountId": {"type": "string"}, "includeClosed": {"type": "boolean"}},
        "additionalProperties": False,
    }
    assert tool.metadata == {
        "adapter_type": "grpc",
        "adapter_id": "bank",
        "grpc_service": SERVICE,
        "grpc_method": "GetAccount",
        "write": False,
        "side_effect": "read",
        "classification_source": "verb",
    }


def test_empty_operations_expose_no_tools(descriptor_set):
    assert _adapter(descriptor_set, operations=[]).discover_tools() == []


# --- exposure and policy --------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "GetAccount",
        "getAccount",
        "get_account",
        "GET_ACCOUNT",
        "Get",
        "Get2",
        "ListAccounts",
        "list_accounts",
        "ReadLedger",
        "FetchRates",
        "FindCustomer",
        "SearchAccounts",
        "DescribeAccount",
        "describe",
    ],
)
def test_read_verbs(name):
    assert is_read_method(name)


@pytest.mark.parametrize(
    "name",
    [
        "Getaway",
        "getaway",
        "Listen",
        "listen",
        "Fetcher",
        "Readme",
        "Finder",
        "Searchlight",
        "Describer",
        "TransferFunds",
        "Process",
        "AccountSummary",
        "Forget",
        "_GetAccount",
        "",
    ],
)
def test_names_without_a_read_verb_are_writes(name):
    assert not is_read_method(name)


def _op(method: str, service: str = SERVICE, **flags: bool) -> dict[str, Any]:
    return {"service": service, "method": method, **flags}


def _discover(descriptor_set: Path, *operations: dict[str, Any], **overrides: Any) -> dict:
    adapter = _adapter(descriptor_set, operations=list(operations), **overrides)
    try:
        return {tool.name: tool.metadata for tool in adapter.discover_tools()}
    finally:
        adapter.close()


# One row per line of the exposure table (listed, unary rows).
@pytest.mark.parametrize(
    ("operation", "write", "source"),
    [
        (_op("GetAndResetBalance", write=True), True, "write_override"),
        (_op("TransferFunds", write=True), True, "write_override"),
        (_op("AccountSummary", read_only=True), False, "read_only_override"),
        (_op("GetAccount", read_only=True), False, "read_only_override"),
        (_op("GetAccount"), False, "verb"),
        (_op("TransferFunds"), True, "verb"),
        (_op("AccountSummary"), True, "verb"),
    ],
)
def test_exposure_table(descriptor_set, operation, write, source):
    tool_name = f"bank_{operation['method']}"
    exposed = _discover(descriptor_set, operation, allow_write_operations=True)
    assert exposed[tool_name]["write"] is write
    assert exposed[tool_name]["side_effect"] == ("write" if write else "read")
    assert exposed[tool_name]["classification_source"] == source

    gated = _discover(descriptor_set, operation)
    assert (tool_name in gated) is not write


def test_unlisted_methods_are_hidden(descriptor_set):
    exposed = _discover(descriptor_set, _op("GetAccount"), allow_write_operations=True)
    assert list(exposed) == ["bank_GetAccount"]


def test_writes_are_skipped_with_an_info_log(descriptor_set, caplog):
    caplog.set_level(logging.INFO, logger="legacy2mcp.grpc")
    exposed = _discover(descriptor_set, _op("GetAccount"), _op("TransferFunds"))
    assert list(exposed) == ["bank_GetAccount"]
    assert any(
        "TransferFunds" in r.getMessage() and "allow_write_operations" in r.getMessage()
        for r in caplog.records
    )


def test_read_only_on_a_write_looking_name_warns(descriptor_set, caplog):
    caplog.set_level(logging.WARNING, logger="legacy2mcp.grpc")
    exposed = _discover(descriptor_set, _op("Process", read_only=True))
    assert exposed["bank_Process"]["write"] is False
    [record] = [r for r in caplog.records if "read_only" in r.getMessage()]
    assert record.levelno == logging.WARNING
    assert f"{SERVICE}/Process" in record.getMessage()


def test_read_only_on_a_plain_name_does_not_warn(descriptor_set, caplog):
    caplog.set_level(logging.WARNING, logger="legacy2mcp.grpc")
    _discover(descriptor_set, _op("AccountSummary", read_only=True))
    assert not [r for r in caplog.records if "read_only" in r.getMessage()]


@pytest.mark.parametrize("method", ["GetAccountStream", "UploadAccounts", "SyncAccounts"])
@pytest.mark.parametrize("flags", [{}, {"read_only": True}, {"write": True}])
def test_streaming_methods_fail_startup(descriptor_set, method, flags):
    adapter = _adapter(
        descriptor_set, operations=[_op(method, **flags)], allow_write_operations=True
    )
    with pytest.raises(AdapterError, match=f"{SERVICE}/{method} is a streaming RPC"):
        adapter.discover_tools()


def test_hidden_write_must_still_exist(descriptor_set):
    adapter = _adapter(descriptor_set, operations=[_op("DeleteEverything")])
    with pytest.raises(AdapterError) as info:
        adapter.discover_tools()
    assert str(info.value) == (
        f"Adapter 'bank': service '{SERVICE}' has no method 'DeleteEverything'."
    )


def test_describe_capabilities_shows_side_effect_only(descriptor_set):
    adapter = _adapter(
        descriptor_set,
        operations=[_op("GetAccount"), _op("TransferFunds")],
        allow_write_operations=True,
    )
    try:
        tools = {tool.name: (adapter, tool) for tool in adapter.discover_tools()}
    finally:
        adapter.close()
    summary = {op["name"]: op for op in summarize_capabilities(tools)["tools"]}
    assert summary["bank_GetAccount"]["side_effect"] == "read"
    assert summary["bank_TransferFunds"]["side_effect"] == "write"
    assert all("classification_source" not in op for op in summary.values())


def test_exposed_write_is_callable(descriptor_set, server):
    adapter = _adapter(
        descriptor_set,
        target=server.target,
        operations=[_op("TransferFunds")],
        allow_write_operations=True,
    )
    try:
        adapter.discover_tools()
        result = asyncio.run(adapter.invoke("bank_TransferFunds", {"accountId": "A-1"}))
    finally:
        adapter.close()
    assert result["accountId"] == "A-1"
    assert server.calls_by_method == {"TransferFunds": 1}


@pytest.mark.parametrize("tool", ["bank_TransferFunds", "bank_GetAndResetBalance"])
def test_hidden_write_is_rejected_by_invoke(descriptor_set, server, tool):
    adapter = _adapter(
        descriptor_set,
        target=server.target,
        operations=[_op("GetAccount"), _op("TransferFunds"), _op("GetAndResetBalance", write=True)],
    )
    try:
        assert [t.name for t in adapter.discover_tools()] == ["bank_GetAccount"]
        with pytest.raises(AdapterError, match="Unknown tool"):
            asyncio.run(adapter.invoke(tool, {"accountId": "A-1"}))
    finally:
        adapter.close()
    assert server.calls == 0


def test_missing_method_fails_startup(descriptor_set):
    adapter = _adapter(descriptor_set, operations=[{"service": SERVICE, "method": "GetNothing"}])
    with pytest.raises(AdapterError) as info:
        adapter.discover_tools()
    assert str(info.value) == f"Adapter 'bank': service '{SERVICE}' has no method 'GetNothing'."
    assert info.value.__cause__ is None


@pytest.mark.parametrize("service", ["bank.MissingService", "bank.Account", "other.AccountService"])
def test_missing_service_fails_startup(descriptor_set, service):
    # bank.Account exists, but as a message, not a service.
    adapter = _adapter(descriptor_set, operations=[{"service": service, "method": "GetAccount"}])
    with pytest.raises(AdapterError) as info:
        adapter.discover_tools()
    assert str(info.value) == f"Adapter 'bank': service '{service}' is not in descriptor_set."
    assert info.value.__cause__ is None


def test_unreadable_descriptor_set_is_a_clear_error(tmp_path):
    adapter = _adapter(tmp_path / "missing.protoset")
    with pytest.raises(AdapterError, match="descriptor_set"):
        adapter.discover_tools()


# --- descriptor sets --------------------------------------------------------


def _write_set(path: Path, files: list[Any]) -> Path:
    from google.protobuf import descriptor_pb2

    path.write_bytes(descriptor_pb2.FileDescriptorSet(file=files).SerializeToString())
    return path


def _bank_files() -> dict[str, Any]:
    """bank.proto and its imports, by name: empty, timestamp, bank."""
    return {
        "empty": well_known_files()[0],
        "timestamp": well_known_files()[1],
        "bank": file_descriptor(),
    }


def _altered_bank() -> Any:
    """A different file that is also named bank/bank.proto."""
    altered = file_descriptor()
    altered.message_type.add(name="Extra")
    return altered


def _load_error(path: Path) -> AdapterError:
    adapter = _adapter(path)
    with pytest.raises(AdapterError) as info:
        adapter.discover_tools()
    assert info.value.__cause__ is None
    assert adapter._channel is None
    return info.value


def test_descriptor_set_loads_without_a_server(descriptor_set):
    # Nothing listens on the target, and reflection is never asked:
    # discovery comes from the file alone.
    assert [tool.name for tool in _adapter(descriptor_set).discover_tools()] == ["bank_GetAccount"]


@pytest.mark.parametrize("order", list(itertools.permutations(["empty", "timestamp", "bank"])))
def test_files_load_in_any_order(tmp_path, server, order):
    files = _bank_files()
    path = _write_set(tmp_path / "shuffled.protoset", [files[name] for name in order])
    adapter = _adapter(
        path, target=server.target, operations=[_op("GetAccount"), _op("GetServerTime")]
    )
    try:
        assert [t.name for t in adapter.discover_tools()] == [
            "bank_GetAccount",
            "bank_GetServerTime",
        ]
        result = asyncio.run(adapter.invoke("bank_GetServerTime", {}))
    finally:
        adapter.close()
    assert result == {"now": "2026-01-01T00:00:00Z"}


def test_a_dependency_chain_loads_in_reverse_order(tmp_path):
    from google.protobuf import descriptor_pb2

    def chain_file(name: str, *deps: str) -> Any:
        proto = descriptor_pb2.FileDescriptorProto(
            name=f"{name}.proto", package=name, syntax="proto3"
        )
        proto.dependency.extend(f"{dep}.proto" for dep in deps)
        proto.message_type.add(name="M")
        return proto

    top = chain_file("top", "mid", "base")
    top.message_type[0].field.add(
        name="mid",
        number=1,
        type=_FIELD.TYPE_MESSAGE,
        label=_FIELD.LABEL_OPTIONAL,
        type_name=".mid.M",
    )
    top.service.add(name="S").method.add(name="GetM", input_type=".top.M", output_type=".base.M")
    path = _write_set(
        tmp_path / "chain.protoset", [top, chain_file("mid", "base"), chain_file("base")]
    )
    adapter = _adapter(path, operations=[{"service": "top.S", "method": "GetM"}])
    assert [t.name for t in adapter.discover_tools()] == ["bank_GetM"]


@pytest.mark.parametrize(
    ("dropped", "missing"),
    [("timestamp", "google/protobuf/timestamp.proto"), ("empty", "google/protobuf/empty.proto")],
)
def test_a_missing_import_is_named(tmp_path, dropped, missing):
    files = _bank_files()
    del files[dropped]
    path = _write_set(tmp_path / "partial.protoset", list(files.values()))
    assert str(_load_error(path)) == (
        f"Adapter 'bank': descriptor_set '{path}' is missing '{missing}', which "
        f"'bank/bank.proto' imports. Rebuild it with protoc --include_imports."
    )


def test_an_import_cycle_is_reported(tmp_path):
    from google.protobuf import descriptor_pb2

    a = descriptor_pb2.FileDescriptorProto(name="a.proto", dependency=["b.proto"])
    b = descriptor_pb2.FileDescriptorProto(name="b.proto", dependency=["a.proto"])
    path = _write_set(tmp_path / "cycle.protoset", [*well_known_files(), file_descriptor(), a, b])
    assert str(_load_error(path)) == (
        f"Adapter 'bank': descriptor_set '{path}' has an import cycle among these files: "
        f"'a.proto', 'b.proto'. protoc refuses import cycles, so this set was not built by "
        f"protoc. Rebuild it with protoc --include_imports."
    )


def test_a_file_with_an_unknown_type_is_a_clear_error(tmp_path):
    # Every import is present, but the file names a type none of them declares.
    files = _bank_files()
    files["bank"].message_type[0].field.add(
        name="ghost",
        number=99,
        type=_FIELD.TYPE_MESSAGE,
        label=_FIELD.LABEL_OPTIONAL,
        type_name=".bank.Ghost",
    )
    path = _write_set(tmp_path / "broken.protoset", list(files.values()))
    assert str(_load_error(path)) == (
        f"Adapter 'bank': descriptor_set '{path}' could not be loaded (file 'bank/bank.proto'). "
        f"Rebuild it with protoc --include_imports."
    )


def test_bytes_that_are_not_a_descriptor_set_are_a_clear_error(tmp_path):
    path = tmp_path / "garbage.protoset"
    path.write_bytes(b"\xff\xff\xff")
    assert str(_load_error(path)) == (
        f"Adapter 'bank': descriptor_set '{path}' is not a FileDescriptorSet."
    )


def test_an_identical_duplicate_file_is_used_once(tmp_path):
    files = _bank_files()
    path = _write_set(
        tmp_path / "dup.protoset",
        [files["bank"], files["empty"], files["timestamp"], file_descriptor(), files["empty"]],
    )
    assert [t.name for t in _adapter(path).discover_tools()] == ["bank_GetAccount"]


@pytest.mark.parametrize(
    "layout",
    [
        # Both copies would load on their own; the second must not be dropped silently.
        ["empty", "timestamp", "bank", "altered"],
        ["altered", "empty", "timestamp", "bank"],
        # An import is missing too: the duplicate is reported first.
        ["altered", "bank", "empty"],
    ],
)
def test_two_different_files_with_one_name_are_refused(tmp_path, layout):
    files = {**_bank_files(), "altered": _altered_bank()}
    path = _write_set(tmp_path / "conflict.protoset", [files[name] for name in layout])
    assert str(_load_error(path)) == (
        f"Adapter 'bank': descriptor_set '{path}' has two different files named "
        f"'bank/bank.proto'. Rebuild it with protoc --include_imports."
    )


# The duplicate checks again under each protobuf runtime: the runtime is
# fixed at import time, so each one gets a fresh interpreter.
_DUPLICATES_SCRIPT = """
import sys
from pathlib import Path

from google.protobuf.internal import api_implementation

from legacy2mcp.adapters.base import AdapterError
from legacy2mcp.adapters.grpc_adapter import GrpcAdapter
from legacy2mcp.config import GrpcAdapterSettings
from tests.test_grpc_adapter import _altered_bank, _bank_files, _config, _write_set

assert api_implementation.Type() == sys.argv[1], api_implementation.Type()
tmp = Path(sys.argv[2])
files = _bank_files()

def discover(name, layout):
    path = _write_set(tmp / name, layout)
    adapter = GrpcAdapter("bank", GrpcAdapterSettings.model_validate(_config(path)))
    return path, [tool.name for tool in adapter.discover_tools()]

_, tools = discover("same.protoset", [files["bank"], *files.values()])
assert tools == ["bank_GetAccount"], tools

for layout in (
    [*files.values(), _altered_bank()],
    [_altered_bank(), files["bank"], files["empty"]],
):
    try:
        path, tools = discover("conflict.protoset", layout)
    except AdapterError as exc:
        expected = (
            f"Adapter 'bank': descriptor_set '{tmp / 'conflict.protoset'}' has two different "
            f"files named 'bank/bank.proto'. Rebuild it with protoc --include_imports."
        )
        assert str(exc) == expected, str(exc)
        assert exc.__cause__ is None
    else:
        raise AssertionError(f"conflicting duplicate loaded: {tools}")
print("ok")
"""


@pytest.mark.parametrize("runtime", ["upb", "python"])
def test_duplicate_files_under_each_protobuf_runtime(tmp_path, runtime):
    env = {**os.environ, "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": runtime}
    result = subprocess.run(
        [sys.executable, "-c", _DUPLICATES_SCRIPT, runtime, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


# Malformed descriptor sets. upb refuses most of these when a file is
# added; the pure-Python runtime accepts some silently, raises IndexError
# or KeyError on others, and loops forever on a negative field number. The
# adapter checks first, so both give the same controlled error. Each case
# is (build the set's bytes, expected text after "descriptor_set '<path>' ");
# None means the set loads.

_REBUILD = "Rebuild it with protoc --include_imports."
_NUMBER_RULE = "field numbers are 1 to 536870911, excluding 19000 to 19999."
_BANK_FILE = "has an invalid file 'bank/bank.proto'"
_NOT_UTF8 = f"has a string that is not valid UTF-8. {_REBUILD}"


def _bank_set(change: Any = None) -> bytes:
    """The bank set, with `change(bank_file)` applied to bank.proto first."""
    from google.protobuf import descriptor_pb2

    bank = file_descriptor()
    if change is not None:
        change(bank)
    return descriptor_pb2.FileDescriptorSet(file=[*well_known_files(), bank]).SerializeToString()


def _message(bank: Any, name: str) -> Any:
    return next(m for m in bank.message_type if m.name == name)


def _set_number(number: int) -> Any:
    def change(bank: Any) -> None:
        _message(bank, "GetAccountRequest").field[0].number = number

    return change


def _number_error(number: int) -> str:
    return (
        f"{_BANK_FILE}: field 'account_id' in 'bank.GetAccountRequest' has invalid number "
        f"{number}; {_NUMBER_RULE} {_REBUILD}"
    )


def _rename_bank(name: str) -> Any:
    def change(bank: Any) -> None:
        bank.name = name

    return change


def _add_import(name: str) -> Any:
    def change(bank: Any) -> None:
        bank.dependency.append(name)

    return change


def _index(kind: str, index: int) -> Any:
    def change(bank: Any) -> None:
        getattr(bank, kind).append(index)

    return change


def _oneof_index(index: int) -> Any:
    def change(bank: Any) -> None:
        # AccountQuery declares two oneofs (indexes 0 and 1).
        [iban] = [f for f in _message(bank, "AccountQuery").field if f.name == "iban"]
        iban.oneof_index = index

    return change


def _nested_field_zero(bank: Any) -> None:
    inner = _message(bank, "GetAccountRequest").nested_type.add(name="Inner")
    inner.field.add(name="z", number=0, type=_FIELD.TYPE_INT32, label=_FIELD.LABEL_OPTIONAL)


def _file_extension_zero(bank: Any) -> None:
    bank.extension.add(
        name="ext",
        number=0,
        type=_FIELD.TYPE_INT32,
        label=_FIELD.LABEL_OPTIONAL,
        extendee=".bank.Account",
    )


def _nested_extension_zero(bank: Any) -> None:
    _message(bank, "Account").extension.add(
        name="inner_ext",
        number=0,
        type=_FIELD.TYPE_INT32,
        label=_FIELD.LABEL_OPTIONAL,
        extendee=".bank.Account",
    )


def _duplicate_number(bank: Any) -> None:
    _message(bank, "GetAccountRequest").field.add(
        name="other", number=1, type=_FIELD.TYPE_STRING, label=_FIELD.LABEL_OPTIONAL
    )


def _duplicate_name(bank: Any) -> None:
    _message(bank, "GetAccountRequest").field.add(
        name="account_id", number=9, type=_FIELD.TYPE_STRING, label=_FIELD.LABEL_OPTIONAL
    )


def _hostile_field_name(bank: Any) -> None:
    field = _message(bank, "GetAccountRequest").field[0]
    field.name = "a\nFORGED b"
    field.number = 0


def _replace_once(data: bytes, old: bytes, new: bytes) -> bytes:
    """Swap one string for another of the same length, so the wire format
    (every length prefix) stays intact and only the UTF-8 is wrong."""
    assert data.count(old) == 1 and len(old) == len(new)
    return data.replace(old, new)


def _invalid_utf8_file_name() -> bytes:
    return _replace_once(_bank_set(), b"bank/bank.proto", b"bank/ban\xff.proto")


def _invalid_utf8_import() -> bytes:
    data = _bank_set(_add_import("extra/dep.proto"))
    return _replace_once(data, b"extra/dep.proto", b"extra/de\xff.proto")


def _corrupt_wire() -> bytes:
    # Cut short inside the last file: a broken wire format with nothing to
    # do with UTF-8, so both runtimes report it as DecodeError.
    return _bank_set()[:-3]


def _unicode_names(bank: Any) -> None:
    # A non-ASCII file name, and an import of one: empty.proto is renamed to
    # match in _unicode_set.
    bank.name = "bank/caf\u00e9.proto"
    bank.dependency[0] = "google/protobuf/\u00e9mpty.proto"


def _unicode_set() -> bytes:
    from google.protobuf import descriptor_pb2

    empty, timestamp = well_known_files()
    empty.name = "google/protobuf/\u00e9mpty.proto"
    bank = file_descriptor()
    assert bank.dependency[0] == "google/protobuf/empty.proto"
    _unicode_names(bank)
    return descriptor_pb2.FileDescriptorSet(file=[bank, timestamp, empty]).SerializeToString()


def _unicode_set_with_bad_number() -> bytes:
    from google.protobuf import descriptor_pb2

    files = descriptor_pb2.FileDescriptorSet.FromString(_unicode_set())
    bank = files.file[0]
    _message(bank, "GetAccountRequest").field[0].number = 0
    return files.SerializeToString()


def _empty_set() -> bytes:
    return b""


def _unnamed_set() -> bytes:
    return _bank_set(_rename_bank(""))


MALFORMED_CASES: dict[str, tuple[Any, str | None]] = {
    "empty set": (
        _empty_set,
        "has no files. Build it with protoc --descriptor_set_out --include_imports.",
    ),
    "unnamed file": (_unnamed_set, f"has a file with no name (file 3). {_REBUILD}"),
    "newline in file name": (
        lambda: _bank_set(_rename_bank("bank/bank\n.proto")),
        f"has a file name with a control character (file 3). {_REBUILD}",
    ),
    "NUL in file name": (
        lambda: _bank_set(_rename_bank("bank/bank\x00.proto")),
        f"has a file name with a control character (file 3). {_REBUILD}",
    ),
    "corrupt wire format": (_corrupt_wire, "is not a FileDescriptorSet."),
    "invalid UTF-8 in a file name": (_invalid_utf8_file_name, _NOT_UTF8),
    "invalid UTF-8 in an import": (_invalid_utf8_import, _NOT_UTF8),
    "non-ASCII file and import names are valid": (_unicode_set, None),
    "non-ASCII file name in an error": (
        _unicode_set_with_bad_number,
        "has an invalid file 'bank/caf\u00e9.proto': field 'account_id' in "
        f"'bank.GetAccountRequest' has invalid number 0; {_NUMBER_RULE} {_REBUILD}",
    ),
    "empty import name": (
        lambda: _bank_set(_add_import("")),
        f"{_BANK_FILE}: an import has no name or a control character. {_REBUILD}",
    ),
    "control character in import": (
        lambda: _bank_set(_add_import("evil\n.proto")),
        f"{_BANK_FILE}: an import has no name or a control character. {_REBUILD}",
    ),
    "public_dependency past the end": (
        lambda: _bank_set(_index("public_dependency", 2)),
        f"{_BANK_FILE}: public_dependency index 2 is out of range. {_REBUILD}",
    ),
    "public_dependency negative": (
        lambda: _bank_set(_index("public_dependency", -1)),
        f"{_BANK_FILE}: public_dependency index -1 is out of range. {_REBUILD}",
    ),
    "weak_dependency past the end": (
        lambda: _bank_set(_index("weak_dependency", 7)),
        f"{_BANK_FILE}: weak_dependency index 7 is out of range. {_REBUILD}",
    ),
    "oneof_index past the end": (
        lambda: _bank_set(_oneof_index(2)),
        f"{_BANK_FILE}: field 'iban' in 'bank.AccountQuery' has oneof_index 2, which is out "
        f"of range. {_REBUILD}",
    ),
    "oneof_index negative": (
        lambda: _bank_set(_oneof_index(-1)),
        f"{_BANK_FILE}: field 'iban' in 'bank.AccountQuery' has oneof_index -1, which is out "
        f"of range. {_REBUILD}",
    ),
    **{
        f"field number {number}": (
            lambda number=number: _bank_set(_set_number(number)),
            _number_error(number),
        )
        for number in (0, -1, -(2**31), 2**29, 19000, 19999)
    },
    **{
        f"field number {number} is valid": (
            lambda number=number: _bank_set(_set_number(number)),
            None,
        )
        for number in (1, 18999, 20000, 2**29 - 1)
    },
    "nested message field number 0": (
        lambda: _bank_set(_nested_field_zero),
        f"{_BANK_FILE}: field 'z' in 'bank.GetAccountRequest.Inner' has invalid number 0; "
        f"{_NUMBER_RULE} {_REBUILD}",
    ),
    "file extension number 0": (
        lambda: _bank_set(_file_extension_zero),
        f"{_BANK_FILE}: extension 'ext' has invalid number 0; {_NUMBER_RULE} {_REBUILD}",
    ),
    "message extension number 0": (
        lambda: _bank_set(_nested_extension_zero),
        f"{_BANK_FILE}: extension 'inner_ext' has invalid number 0; {_NUMBER_RULE} {_REBUILD}",
    ),
    "duplicate field number": (
        lambda: _bank_set(_duplicate_number),
        f"{_BANK_FILE}: 'bank.GetAccountRequest' has two fields numbered 1. {_REBUILD}",
    ),
    "duplicate field name": (
        lambda: _bank_set(_duplicate_name),
        f"{_BANK_FILE}: 'bank.GetAccountRequest' has two fields named 'account_id'. {_REBUILD}",
    ),
    "name from inside a file is escaped": (
        lambda: _bank_set(_hostile_field_name),
        f"{_BANK_FILE}: field 'a\\nFORGED b' in 'bank.GetAccountRequest' has invalid number 0; "
        f"{_NUMBER_RULE} {_REBUILD}",
    ),
}


def check_malformed_case(tmp_dir: Path, case: str) -> None:
    """Load one MALFORMED_CASES set; assert its error, or that it loads."""
    build, expected = MALFORMED_CASES[case]
    path = tmp_dir / f"case-{sorted(MALFORMED_CASES).index(case)}.protoset"
    path.write_bytes(build())
    if expected is None:
        # GetServerTime also needs empty.proto and timestamp.proto resolved.
        operations = [_op("GetAccount"), _op("GetServerTime")]
        adapter = GrpcAdapter(
            "bank", GrpcAdapterSettings.model_validate(_config(path, operations=operations))
        )
        tools = [t.name for t in adapter.discover_tools()]
        assert tools == ["bank_GetAccount", "bank_GetServerTime"], case
        return
    adapter = GrpcAdapter("bank", GrpcAdapterSettings.model_validate(_config(path)))
    try:
        adapter.discover_tools()
    except AdapterError as exc:
        message = str(exc)
        assert message == f"Adapter 'bank': descriptor_set '{path}' {expected}", (case, message)
        assert "\n" not in message and "\x00" not in message, case
        assert exc.__cause__ is None, case
        assert adapter._channel is None, case
    else:
        raise AssertionError(f"{case}: loaded")


def check_load_backstop(tmp_dir: Path) -> None:
    """Any other exception from the pool becomes the controlled message."""
    from google.protobuf import descriptor_pool

    class RefusingPool:
        def Add(self, file_proto: Any) -> None:
            raise RuntimeError("SECRET-RUNTIME-TEXT")

    path = write_descriptor_set(tmp_dir / "backstop.protoset")
    original = descriptor_pool.DescriptorPool
    descriptor_pool.DescriptorPool = RefusingPool
    try:
        GrpcAdapter("bank", GrpcAdapterSettings.model_validate(_config(path))).discover_tools()
    except AdapterError as exc:
        # The first file in the set is google/protobuf/empty.proto.
        assert str(exc) == (
            f"Adapter 'bank': descriptor_set '{path}' could not be loaded (file "
            f"'google/protobuf/empty.proto'). {_REBUILD}"
        ), str(exc)
        assert exc.__cause__ is None
    else:
        raise AssertionError("backstop: loaded")
    finally:
        descriptor_pool.DescriptorPool = original


@pytest.mark.parametrize("case", list(MALFORMED_CASES))
def test_malformed_descriptor_sets(tmp_path, case):
    check_malformed_case(tmp_path, case)


def test_unexpected_pool_errors_are_controlled(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    check_load_backstop(tmp_path)
    assert "SECRET-RUNTIME-TEXT" not in caplog.text


_MALFORMED_SCRIPT = """
import sys
from pathlib import Path

from google.protobuf.internal import api_implementation

from tests.test_grpc_adapter import MALFORMED_CASES, check_load_backstop, check_malformed_case

assert api_implementation.Type() == sys.argv[1], api_implementation.Type()
tmp = Path(sys.argv[2])
for case in MALFORMED_CASES:
    check_malformed_case(tmp, case)
check_load_backstop(tmp)
print(len(MALFORMED_CASES))
"""


@pytest.mark.parametrize("runtime", ["upb", "python"])
def test_malformed_descriptor_sets_under_each_protobuf_runtime(tmp_path, runtime):
    # A timeout, so a regression of the pure-Python hang on a negative field
    # number fails the test instead of stalling the suite.
    env = {**os.environ, "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": runtime}
    result = subprocess.run(
        [sys.executable, "-c", _MALFORMED_SCRIPT, runtime, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(len(MALFORMED_CASES))


def test_non_ascii_file_names_load_and_serve_calls(tmp_path, server):
    # upb's FindFileByName can't find a non-ASCII name; the loader must not
    # depend on it.
    path = tmp_path / "unicode.protoset"
    path.write_bytes(_unicode_set())
    adapter = _adapter(
        path, target=server.target, operations=[_op("GetAccount"), _op("GetServerTime")]
    )
    try:
        adapter.discover_tools()
        assert asyncio.run(adapter.invoke("bank_GetServerTime", {})) == {
            "now": "2026-01-01T00:00:00Z"
        }
        assert (
            asyncio.run(adapter.invoke("bank_GetAccount", {"accountId": "A-5"}))["accountId"]
            == "A-5"
        )
    finally:
        adapter.close()


@pytest.mark.parametrize("value", ["bank\x00.protoset", "\x00", "protos/\x00/bank.protoset"])
def test_nul_in_descriptor_set_is_refused_by_settings(value):
    with pytest.raises(PydanticValidationError, match="must not contain a NUL character"):
        GrpcAdapterSettings.model_validate(_config(Path(value)))


def test_nul_in_descriptor_set_from_yaml_is_refused(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "server: {name: test}\n"
        "adapters:\n"
        "  - id: bank\n"
        "    type: grpc\n"
        "    config:\n"
        "      target: '127.0.0.1:50051'\n"
        '      descriptor_set: "protos/bank\\0.protoset"\n',
        encoding="utf-8",
    )
    # load_config leaves the value alone instead of failing in resolve()...
    [adapter_config] = load_config(str(config_path)).adapters
    assert adapter_config.config["descriptor_set"] == "protos/bank\x00.protoset"
    # ...and the settings refuse it, the way every adapter's settings errors surface.
    with pytest.raises(PydanticValidationError, match="must not contain a NUL character"):
        adapter_config.grpc_settings()
    with pytest.raises(PydanticValidationError, match="must not contain a NUL character"):
        Legacy2McpApp(load_config(str(config_path)))


def test_nul_in_unvalidated_settings_is_still_a_clean_error():
    # model_copy(update=...) skips validation, like a settings object built
    # without it.
    settings = GrpcAdapterSettings.model_validate(_config(Path("x.protoset"))).model_copy(
        update={"descriptor_set": "bank\x00.protoset"}
    )
    with pytest.raises(AdapterError) as info:
        GrpcAdapter("bank", settings).discover_tools()
    assert (
        str(info.value) == "Adapter 'bank': descriptor_set 'bank\x00.protoset' could not be read."
    )
    assert info.value.__cause__ is None


def test_relative_descriptor_set_resolves_next_to_the_config_file(tmp_path, monkeypatch, server):
    config_dir = tmp_path / "conf"
    (config_dir / "protos").mkdir(parents=True)
    write_descriptor_set(config_dir / "protos" / "bank.protoset")
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "server:\n"
        "  name: test\n"
        "adapters:\n"
        "  - id: bank\n"
        "    type: grpc\n"
        "    config:\n"
        f"      target: '{server.target}'\n"
        "      insecure: true\n"
        "      descriptor_set: protos/bank.protoset\n"
        "      operations:\n"
        f"        - {{service: {SERVICE}, method: GetAccount}}\n",
        encoding="utf-8",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    [adapter_config] = load_config(str(config_path)).adapters
    settings = adapter_config.grpc_settings()
    assert settings.descriptor_set == str((config_dir / "protos" / "bank.protoset").resolve())
    adapter = GrpcAdapter(adapter_config.id, settings)
    try:
        assert [t.name for t in adapter.discover_tools()] == ["bank_GetAccount"]
        assert (
            asyncio.run(adapter.invoke("bank_GetAccount", {"accountId": "A-3"}))["accountId"]
            == "A-3"
        )
    finally:
        adapter.close()


def test_absolute_descriptor_set_is_kept_by_load_config(tmp_path, descriptor_set):
    config_path = tmp_path / "sub" / "config.yaml"
    config_path.parent.mkdir()
    config_path.write_text(
        "server: {name: test}\n"
        "adapters:\n"
        "  - id: bank\n"
        "    type: grpc\n"
        "    config:\n"
        "      target: '127.0.0.1:50051'\n"
        f"      descriptor_set: '{descriptor_set.resolve()}'\n",
        encoding="utf-8",
    )
    [adapter_config] = load_config(str(config_path)).adapters
    assert adapter_config.grpc_settings().descriptor_set == str(descriptor_set.resolve())


def test_relative_descriptor_set_without_a_config_file_uses_the_working_directory(
    tmp_path, monkeypatch
):
    write_descriptor_set(tmp_path / "bank.protoset")
    monkeypatch.chdir(tmp_path)
    adapter = _adapter(Path("bank.protoset"))
    assert adapter.settings.descriptor_set == "bank.protoset"
    assert [t.name for t in adapter.discover_tools()] == ["bank_GetAccount"]


# --- invocation -----------------------------------------------------------


def test_invoke_returns_json(descriptor_set, server):
    adapter = _adapter(descriptor_set, target=server.target)
    try:
        adapter.discover_tools()
        result = asyncio.run(adapter.invoke("bank_GetAccount", {"accountId": "A-1"}))
    finally:
        adapter.close()
    assert result == {
        "accountId": "A-1",
        "owner": "Ada",
        "balanceCents": "9007199254740993",
        "interestRate": 0.25,
        "active": True,
        "tag": "AAE=",
    }
    assert server.calls == 1
    assert server.last_request.account_id == "A-1"


def test_backend_status_is_reported_without_details(descriptor_set, server):
    server.fail_with = grpc.StatusCode.NOT_FOUND
    server.fail_details = "SECRET-DETAIL-123"
    adapter = _adapter(descriptor_set, target=server.target)
    try:
        adapter.discover_tools()
        with pytest.raises(AdapterError) as info:
            asyncio.run(adapter.invoke("bank_GetAccount", {"accountId": "A-1"}))
    finally:
        adapter.close()
    assert str(info.value) == "bank_GetAccount: backend returned NOT_FOUND."
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__ is True


def test_malformed_response_is_sanitized_and_not_logged(descriptor_set, server, caplog):
    # A truncated length-delimited field: tag for field 2 (owner), length 100, 1 byte.
    server.malformed_response = b"\x12\x64S"
    adapter = _adapter(descriptor_set, target=server.target)
    caplog.set_level(logging.DEBUG)
    try:
        adapter.discover_tools()
        with pytest.raises(AdapterError) as info:
            asyncio.run(adapter.invoke("bank_GetAccount", {"accountId": "A-1"}))
    finally:
        adapter.close()
    assert str(info.value) == ("bank_GetAccount: response could not be decoded as bank.Account.")
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__ is True
    for record in caplog.records:
        text = record.getMessage() + (str(record.exc_info[1]) if record.exc_info else "")
        assert "Exception deserializing" not in text
        assert "DecodeError" not in text and "parse" not in text.lower(), text
        assert record.exc_info is None, record.name


@pytest.mark.parametrize("module", ["grpc", "google.protobuf"])
def test_missing_extra_gives_an_install_hint(descriptor_set, monkeypatch, module):
    adapter = _adapter(descriptor_set)
    adapter.discover_tools()
    monkeypatch.setitem(sys.modules, module, None)  # makes `import <module>` fail
    for attempt in (
        lambda: asyncio.run(adapter.invoke("bank_GetAccount", {})),
        adapter.discover_tools,  # last: a failed discovery drops the tools
    ):
        with pytest.raises(AdapterError, match=r'pip install "legacy2mcp\[grpc\]"') as info:
            attempt()
        assert info.value.__cause__ is None and info.value.__suppress_context__


def test_channel_setup_failure_is_a_clean_error(descriptor_set, monkeypatch):
    adapter = _adapter(descriptor_set)
    adapter.discover_tools()

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("SECRET-DETAIL-123")

    monkeypatch.setattr(grpc, "insecure_channel", broken)
    with pytest.raises(AdapterError) as info:
        asyncio.run(adapter.invoke("bank_GetAccount", {}))
    assert str(info.value) == (
        "bank_GetAccount: the gRPC channel to 127.0.0.1:50051 could not be set up."
    )
    assert info.value.__cause__ is None and info.value.__suppress_context__


def test_unknown_tool_is_rejected(descriptor_set, server):
    adapter = _adapter(descriptor_set, target=server.target)
    try:
        adapter.discover_tools()
        with pytest.raises(AdapterError, match="Unknown tool"):
            asyncio.run(adapter.invoke("bank_TransferFunds", {}))
    finally:
        adapter.close()
    assert server.calls == 0


def test_close_releases_the_channel(descriptor_set, server):
    adapter = _adapter(descriptor_set, target=server.target)
    adapter.discover_tools()
    asyncio.run(adapter.invoke("bank_GetAccount", {"accountId": "A-1"}))
    adapter.close()
    assert adapter._channel is None
    adapter.close()  # idempotent


# --- deadline, response cap, retries ----------------------------------------


def _call_error(descriptor_set: Path, server: AccountServer, **overrides: Any) -> str:
    adapter = _adapter(descriptor_set, target=server.target, **overrides)
    try:
        adapter.discover_tools()
        with pytest.raises(AdapterError) as info:
            asyncio.run(adapter.invoke("bank_GetAccount", {"accountId": "A-1"}))
    finally:
        adapter.close()
    assert info.value.__cause__ is None and info.value.__suppress_context__
    return str(info.value)


def test_deadline_is_enforced(descriptor_set, server):
    server.delay = 30
    started = time.monotonic()
    error = _call_error(descriptor_set, server, timeout_seconds=0.5)
    assert 0.4 < time.monotonic() - started < 5
    assert server.calls == 1  # it reached the handler, which then held it
    assert error == "bank_GetAccount: no response within 0.5s (DEADLINE_EXCEEDED)."


def test_response_cap_and_server_quota_give_the_same_message(descriptor_set, server):
    over_cap = _call_error(descriptor_set, server, max_response_bytes=10)
    assert server.calls == 1
    server.fail_with = grpc.StatusCode.RESOURCE_EXHAUSTED
    server.fail_details = "SECRET-DETAIL-123"
    assert _call_error(descriptor_set, server) == over_cap
    assert over_cap == ("bank_GetAccount: backend or transport limit reached (RESOURCE_EXHAUSTED).")


@pytest.mark.parametrize("retries_off, calls", [(True, 1), (False, 3)])
def test_a_retry_policy_cannot_repeat_a_call(
    descriptor_set, server, monkeypatch, retries_off, calls
):
    # The policy a server could publish. The second case drops the adapter's
    # option, showing the policy does retry when nothing disables it.
    policy = {
        "maxAttempts": 3,
        "initialBackoff": "0.01s",
        "maxBackoff": "0.01s",
        "backoffMultiplier": 1,
        "retryableStatusCodes": ["UNAVAILABLE"],
    }
    service_config = json.dumps({"methodConfig": [{"name": [{}], "retryPolicy": policy}]})
    real_channel = grpc.insecure_channel

    def channel(target: str, options: Any) -> Any:
        kept = [o for o in options if retries_off or o[0] != "grpc.enable_retries"]
        return real_channel(target, options=[*kept, ("grpc.service_config", service_config)])

    monkeypatch.setattr(grpc, "insecure_channel", channel)
    server.fail_with = grpc.StatusCode.UNAVAILABLE
    error = _call_error(descriptor_set, server)
    assert error == "bank_GetAccount: backend returned UNAVAILABLE."
    assert server.calls == calls


# --- transport --------------------------------------------------------------

TOKEN = "SECRET-TOKEN-123"


@pytest.fixture
def tls_server() -> Iterator[AccountServer]:
    with AccountServer(tls=True, token=TOKEN) as running:
        yield running


@pytest.fixture
def tls_env(monkeypatch) -> dict[str, Any]:
    """Config for `tls_server`, with the variables it names set."""
    monkeypatch.setenv("BANK_CA", str(CA_CERT))
    monkeypatch.setenv("BANK_TOKEN", TOKEN)
    return {"insecure": False, "ca_bundle_env": "BANK_CA", "token_env": "BANK_TOKEN"}


def test_token_over_plaintext_is_refused(descriptor_set):
    with pytest.raises(PydanticValidationError, match="token_env can't be used with insecure"):
        _adapter(descriptor_set, token_env="BANK_TOKEN")


def test_plaintext_warns(descriptor_set, caplog):
    _adapter(descriptor_set).discover_tools()
    [record] = [r for r in caplog.records if "insecure: true" in r.getMessage()]
    assert record.levelno == logging.WARNING


def test_tls_is_the_default_and_verifies_the_server(descriptor_set, tls_env, tls_server):
    # No ca_bundle_env: the default roots don't include the test CA.
    config = _config(descriptor_set, target=tls_server.target, token_env="BANK_TOKEN")
    del config["insecure"]
    adapter = GrpcAdapter("bank", GrpcAdapterSettings.model_validate(config))
    try:
        adapter.discover_tools()
        with pytest.raises(AdapterError, match="backend returned UNAVAILABLE"):
            asyncio.run(adapter.invoke("bank_GetAccount", {}))
    finally:
        adapter.close()
    assert tls_server.calls == 0


def test_a_server_that_needs_a_token_refuses_a_call_without_one(
    descriptor_set, tls_env, tls_server
):
    error = _call_error(descriptor_set, tls_server, **{**tls_env, "token_env": None})
    assert error == "bank_GetAccount: backend returned UNAUTHENTICATED."
    assert tls_server.calls == 0


def test_token_over_tls_end_to_end_leaks_nothing(
    tmp_path, descriptor_set, tls_env, tls_server, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("BANK_TOKEN", f"{TOKEN}\n")  # as read from a file
    app = _app(tmp_path, descriptor_set, tls_server.target, **tls_env)
    try:
        [content] = asyncio.run(app._dispatch("bank_GetAccount", {"accountId": "A-7"}))
        assert json.loads(content.text)["accountId"] == "A-7"
        tls_server.fail_with = grpc.StatusCode.PERMISSION_DENIED
        tls_server.fail_details = "SECRET-DETAIL-123"
        with pytest.raises(ValueError, match="backend returned PERMISSION_DENIED") as info:
            asyncio.run(app._dispatch("bank_GetAccount", {"accountId": "A-8"}))
    finally:
        app.close()
    assert tls_server.calls == 2
    audit = app.audit.path.read_text()
    assert "PERMISSION_DENIED" in audit
    for text in (str(info.value), audit, caplog.text):
        for leak in (TOKEN, "SECRET-DETAIL-123", "debug_error_string", tls_server.target):
            assert leak not in text


@pytest.mark.parametrize(
    "variable, value, problem",
    [
        ("BANK_TOKEN", None, "is not set"),
        ("BANK_TOKEN", " \n", "is not set"),
        ("BANK_TOKEN", "SECRET\nTOKEN", "has a character that can't be sent"),
        ("BANK_TOKEN", "SECRET-caf\u00e9", "has a character that can't be sent"),
        ("BANK_CA", None, "is not set"),
        ("BANK_CA", "SECRET-missing.pem", "does not exist"),
        ("BANK_CA", __file__, "is not a PEM CA bundle"),
    ],
)
def test_bad_environment_values_fail_startup(
    descriptor_set, tls_env, monkeypatch, variable, value, problem
):
    if value is None:
        monkeypatch.delenv(variable)
    else:
        monkeypatch.setenv(variable, value)
    adapter = _adapter(descriptor_set, **tls_env)
    with pytest.raises(AdapterError, match=problem) as info:
        adapter.discover_tools()
    assert f"'{variable}'" in str(info.value)
    assert "SECRET" not in str(info.value) and __file__ not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__
    assert adapter._channel is None


@pytest.mark.parametrize("method", ["is_file", "read_bytes"])
def test_ca_bundle_filesystem_errors_do_not_leak_the_path(
    descriptor_set, tls_env, monkeypatch, method
):
    real = getattr(Path, method)

    def denied(self: Path) -> Any:
        if self == CA_CERT:
            raise PermissionError(13, "Permission denied", str(self))
        return real(self)

    monkeypatch.setattr(Path, method, denied)
    adapter = _adapter(descriptor_set, **tls_env)
    with pytest.raises(AdapterError) as info:
        adapter.discover_tools()
    assert str(info.value) == (
        "Adapter 'bank': File named by environment variable 'BANK_CA' could not be read."
    )
    assert info.value.__cause__ is None and info.value.__suppress_context__


def _ca_settings(descriptor_set: Path, path: Path, monkeypatch: Any) -> GrpcAdapterSettings:
    monkeypatch.setenv("BANK_CA", str(path))
    return _adapter(descriptor_set, insecure=False, ca_bundle_env="BANK_CA").settings


def test_the_validated_ca_bytes_are_the_ones_returned(descriptor_set, tmp_path, monkeypatch):
    # One read: a file swapped after it can't get past the check.
    data = "# caf\u00e9 CA\n".encode() + CA_CERT.read_bytes()
    path = tmp_path / "ca.pem"
    path.write_bytes(data)
    settings = _ca_settings(descriptor_set, path, monkeypatch)
    reads = []
    real = Path.read_bytes

    def read_then_swap(self: Path) -> bytes:
        content = real(self)
        if self == path:
            reads.append(self)
            self.write_bytes(b"swapped")
        return content

    monkeypatch.setattr(Path, "read_bytes", read_then_swap)
    assert settings.resolve_ca_bundle() == data
    assert reads == [path]


@pytest.mark.parametrize(
    "prefix", [None, b"\xef\xbb\xbf", b"# \x00\n"], ids=["empty", "byte-order mark", "NUL"]
)
def test_ca_bytes_grpc_cannot_use_are_refused(descriptor_set, tmp_path, monkeypatch, prefix):
    path = tmp_path / "ca.pem"
    path.write_bytes(b"" if prefix is None else prefix + CA_CERT.read_bytes())
    settings = _ca_settings(descriptor_set, path, monkeypatch)
    with pytest.raises(ValueError, match="'BANK_CA' is not a PEM CA bundle"):
        settings.resolve_ca_bundle()


# --- repeated discovery -----------------------------------------------------


def _get_account(adapter: GrpcAdapter) -> Any:
    return asyncio.run(adapter.invoke("bank_GetAccount", {"accountId": "A-1"}))


def test_rediscovery_uses_a_rotated_token(descriptor_set, tls_env, tls_server, monkeypatch):
    adapter = _adapter(descriptor_set, target=tls_server.target, **tls_env)
    try:
        for token, accepted in [("OLD-TOKEN", False), (TOKEN, True), ("OLD-TOKEN", False)]:
            monkeypatch.setenv("BANK_TOKEN", token)
            adapter.discover_tools()
            if accepted:
                assert _get_account(adapter)["accountId"] == "A-1"
            else:
                with pytest.raises(AdapterError, match="backend returned UNAUTHENTICATED"):
                    _get_account(adapter)
    finally:
        adapter.close()
    assert tls_server.calls == 1


@pytest.mark.parametrize("failure", ["token", "ca", "descriptor_set", "method", "extra"])
def test_failed_rediscovery_leaves_nothing_usable(
    descriptor_set, tls_env, tls_server, monkeypatch, failure
):
    adapter = _adapter(descriptor_set, target=tls_server.target, **tls_env)
    try:
        adapter.discover_tools()
        _get_account(adapter)
        old_channel = adapter._channel

        with monkeypatch.context() as broken:
            if failure == "token":
                broken.delenv("BANK_TOKEN")
            elif failure == "ca":
                broken.setenv("BANK_CA", __file__)
            elif failure == "descriptor_set":
                broken.setattr(adapter.settings, "descriptor_set", "missing.protoset")
            elif failure == "method":
                broken.setattr(adapter.settings.operations[0], "method", "GetNothing")
            else:
                broken.setitem(sys.modules, "grpc", None)
            with pytest.raises(AdapterError):
                adapter.discover_tools()

        with pytest.raises(AdapterError, match="Unknown tool"):
            _get_account(adapter)
        assert adapter._channel is None and adapter._pool is None
        with pytest.raises(ValueError, match="closed channel"):
            old_channel.unary_unary(f"/{SERVICE}/GetAccount")(b"", timeout=5)
        assert tls_server.calls == 1

        adapter.discover_tools()  # and it recovers once the cause is fixed
        _get_account(adapter)
    finally:
        adapter.close()
    assert tls_server.calls == 2


# --- request shapes ---------------------------------------------------------

_INT64 = {"type": "string", "pattern": "^-?[0-9]{1,19}$(?!\\n)"}
_MONEY = {
    "type": "object",
    "properties": {"currency": {"type": "string"}, "units": _INT64},
    "additionalProperties": False,
}
_KIND = {"type": "string", "enum": ["ACCOUNT_KIND_UNSPECIFIED", "CHECKING", "SAVINGS"]}

# What `inspect` prints for bank_SearchAccounts.
SEARCH_ACCOUNTS_SCHEMA = {
    "type": "object",
    "properties": {
        "owner": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "kind": _KIND,
        "kinds": {"type": "array", "items": _KIND},
        "minBalance": _MONEY,
        "limits": {"type": "array", "items": _MONEY},
        "balancesByCurrency": {
            "type": "object",
            "patternProperties": {"^[\\s\\S]*$": _INT64},
            "additionalProperties": False,
        },
        "moneyByBranch": {
            "type": "object",
            "patternProperties": {"^(?:0|-?[1-9][0-9]*)$(?!\\n)": _MONEY},
            "additionalProperties": False,
        },
        "cursor": {"type": "string", "pattern": "^[0-9]{1,20}$(?!\\n)"},
        "accountId": {"type": "string"},
        "iban": {"type": "string"},
        "pageSize": {"type": "integer", "minimum": -(2**31), "maximum": 2**31 - 1},
        "branch": {"type": "string"},
    },
    "additionalProperties": False,
    "allOf": [{"not": {"anyOf": [{"required": ["accountId", "iban"]}]}}],
}

# Every field set to a non-default value, so the echoed response (which
# prints fields without presence even when they're defaults) comes back
# exactly as sent.
SEARCH_QUERY = {
    "owner": "Ada",
    "tags": ["vip", "eu"],
    "kind": "SAVINGS",
    "kinds": ["CHECKING", "SAVINGS"],
    "minBalance": {"currency": "EUR", "units": "9007199254740993"},
    "limits": [{"currency": "USD", "units": "-5"}],
    "balancesByCurrency": {"EUR": "-9223372036854775808"},
    "moneyByBranch": {"7": {"currency": "GBP", "units": "1"}},
    "cursor": "18446744073709551615",
    "iban": "DE00123",
    "pageSize": 25,
    "branch": "B-1",
}


def _shape_ops() -> list[dict[str, Any]]:
    return [_op("SearchAccounts"), _op("GetServerTime")]


def test_request_shapes_become_exact_tool_schemas(descriptor_set):
    adapter = _adapter(descriptor_set, operations=_shape_ops())
    try:
        tools = {tool.name: tool for tool in adapter.discover_tools()}
    finally:
        adapter.close()
    assert tools["bank_SearchAccounts"].input_schema == SEARCH_ACCOUNTS_SCHEMA
    assert tools["bank_GetServerTime"].input_schema == {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }


@pytest.mark.parametrize(
    "arguments",
    [
        {"minBalance": {"currency": "EUR", "extra": 1}},
        {"limits": [{"currency": "EUR", "units": 5}]},
        {"moneyByBranch": {"seven": {"currency": "EUR"}}},
        {"accountId": "A-1", "iban": "DE00"},
        {"kind": "GOLD"},
        {"branchCode": "B-1"},
        {"page_size": 1},
    ],
)
def test_bad_shapes_are_rejected_before_the_backend(tmp_path, descriptor_set, server, arguments):
    app = _app(tmp_path, descriptor_set, server.target, operations=_shape_ops())
    try:
        with pytest.raises(ValueError, match="schema validation"):
            asyncio.run(app._dispatch("bank_SearchAccounts", arguments))
    finally:
        app.close()
    assert server.calls == 0


# Two spellings ParseDict reads as the same int32 key: it would silently
# merge the two message values into one backend entry.
@pytest.mark.parametrize(
    "keys",
    [("1", "01"), ("0", "-0"), ("7", "007"), ("-3", "-03"), ("0", "00")],
)
def test_colliding_map_keys_are_rejected_before_the_backend(tmp_path, descriptor_set, server, keys):
    first, second = keys
    arguments = {
        "moneyByBranch": {
            first: {"currency": "EUR"},
            second: {"units": "5"},
        }
    }
    app = _app(tmp_path, descriptor_set, server.target, operations=_shape_ops())
    try:
        with pytest.raises(ValueError, match="schema validation"):
            asyncio.run(app._dispatch("bank_SearchAccounts", arguments))
        # The canonical spelling alone still goes through.
        asyncio.run(app._dispatch("bank_SearchAccounts", {"moneyByBranch": {first: {}}}))
    finally:
        app.close()
    assert server.calls == 1
    assert list(server.last_request.money_by_branch) == [int(first)]


def test_request_shapes_round_trip(descriptor_set, server):
    from google.protobuf import descriptor_pool

    adapter = _adapter(descriptor_set, target=server.target, operations=_shape_ops())
    try:
        adapter.discover_tools()
        result = asyncio.run(adapter.invoke("bank_SearchAccounts", SEARCH_QUERY))
    finally:
        adapter.close()
    assert result == SEARCH_QUERY

    request = server.last_request
    assert request.branch_code == "B-1"  # custom json_name
    assert request.money_by_branch[7].currency == "GBP"
    assert request.min_balance.units == 9007199254740993
    assert request.cursor == 2**64 - 1
    assert request.WhichOneof("lookup") == "iban"
    assert request.HasField("page_size")
    # The request types exist only in the adapter's own pool.
    with pytest.raises(KeyError):
        descriptor_pool.Default().FindMessageTypeByName("bank.AccountQuery")


def test_unset_optional_and_oneof_fields_stay_unset(descriptor_set, server):
    adapter = _adapter(descriptor_set, target=server.target, operations=_shape_ops())
    try:
        adapter.discover_tools()
        result = asyncio.run(adapter.invoke("bank_SearchAccounts", {"accountId": "A-1"}))
    finally:
        adapter.close()
    assert result["accountId"] == "A-1"
    assert "iban" not in result and "pageSize" not in result and "minBalance" not in result
    assert result["kind"] == "ACCOUNT_KIND_UNSPECIFIED"
    assert result["cursor"] == "0"
    assert not server.last_request.HasField("page_size")


def test_empty_request_and_timestamp_response(tmp_path, descriptor_set, server):
    app = _app(tmp_path, descriptor_set, server.target, operations=_shape_ops())
    try:
        [content] = asyncio.run(app._dispatch("bank_GetServerTime", {}))
    finally:
        app.close()
    assert json.loads(content.text) == {"now": "2026-01-01T00:00:00Z"}
    assert server.calls_by_method == {"GetServerTime": 1}


def test_out_of_range_map_key_is_a_controlled_error(descriptor_set, server, caplog):
    caplog.set_level(logging.DEBUG)
    adapter = _adapter(descriptor_set, target=server.target, operations=_shape_ops())
    try:
        adapter.discover_tools()
        # Matches the key pattern; only ParseDict knows int32 stops at 2**31 - 1.
        with pytest.raises(AdapterError) as info:
            asyncio.run(
                adapter.invoke("bank_SearchAccounts", {"moneyByBranch": {"99999999999": {}}})
            )
    finally:
        adapter.close()
    assert str(info.value) == (
        "bank_SearchAccounts: arguments could not be encoded as bank.AccountQuery."
    )
    assert info.value.__cause__ is None
    assert "99999999999" not in caplog.text
    assert server.calls == 0


@pytest.mark.parametrize(
    "tool, arguments", [("bank_SearchAccounts", {}), ("bank_GetServerTime", {})]
)
def test_failure_switches_apply_to_the_shape_rpcs(descriptor_set, server, tool, arguments):
    adapter = _adapter(descriptor_set, target=server.target, operations=_shape_ops())
    try:
        adapter.discover_tools()
        server.fail_with = grpc.StatusCode.INTERNAL
        with pytest.raises(AdapterError, match="backend returned INTERNAL"):
            asyncio.run(adapter.invoke(tool, arguments))
        server.fail_with = None
        server.malformed_response = b"\xff"
        with pytest.raises(AdapterError, match="response could not be decoded"):
            asyncio.run(adapter.invoke(tool, arguments))
    finally:
        adapter.close()
    assert server.calls == 2


def _clock_descriptor_set(tmp_path: Path) -> Path:
    """A service whose request type is a google.protobuf.Timestamp."""
    from google.protobuf import descriptor_pb2

    clock = descriptor_pb2.FileDescriptorProto(name="clock.proto", package="clock", syntax="proto3")
    clock.dependency.extend(["google/protobuf/empty.proto", "google/protobuf/timestamp.proto"])
    clock.service.add(name="Clock").method.add(
        name="GetAt", input_type=".google.protobuf.Timestamp", output_type=".google.protobuf.Empty"
    )
    descriptor_set = descriptor_pb2.FileDescriptorSet()
    descriptor_set.file.extend([*well_known_files(), clock])
    path = tmp_path / "clock.protoset"
    path.write_bytes(descriptor_set.SerializeToString())
    return path


def test_unsupported_request_type_fails_startup(tmp_path):
    adapter = _adapter(
        _clock_descriptor_set(tmp_path), operations=[{"service": "clock.Clock", "method": "GetAt"}]
    )
    with pytest.raises(AdapterError) as info:
        adapter.discover_tools()
    assert str(info.value) == (
        "Adapter 'bank': clock.Clock/GetAt: request type: google.protobuf.Timestamp is a "
        "well-known type that is not supported in a gRPC request."
    )


# --- reflection -------------------------------------------------------------


def _reflecting(target: str, **overrides: Any) -> GrpcAdapter:
    """An adapter with no descriptor_set, so it uses server reflection."""
    config = _config(Path("unused"), target=target, **overrides)
    del config["descriptor_set"]
    return GrpcAdapter("bank", GrpcAdapterSettings.model_validate(config))


@pytest.fixture
def reflecting_server() -> Iterator[AccountServer]:
    with AccountServer(reflection="test") as running:
        yield running


def _reflection_error(adapter: GrpcAdapter) -> str:
    try:
        with pytest.raises(AdapterError) as info:
            adapter.discover_tools()
    finally:
        adapter.close()
    assert info.value.__cause__ is None and info.value.__suppress_context__
    assert adapter._channel is None and adapter._pool is None and not adapter._tool_index
    return str(info.value)


def _closed_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_descriptor_set_is_optional():
    settings = GrpcAdapterSettings.model_validate(
        {"target": "bank:443", "operations": [{"service": SERVICE, "method": "GetAccount"}]}
    )
    assert settings.descriptor_set is None
    assert GrpcAdapterSettings.model_validate({"target": "bank:443", "descriptor_set": None})


@pytest.mark.parametrize("mode", ["test", "stock"])
def test_reflection_builds_the_same_tools_and_serves_calls(descriptor_set, mode):
    operations = [_op("GetAccount"), *_shape_ops()]
    from_set = _adapter(descriptor_set, operations=operations)
    expected = from_set.discover_tools()
    from_set.close()

    with AccountServer(reflection=mode) as server:
        adapter = _reflecting(server.target, operations=operations)
        try:
            tools = adapter.discover_tools()
            assert adapter._channel is None  # the reflection channel is closed
            assert [(t.name, t.input_schema, t.metadata) for t in tools] == [
                (t.name, t.input_schema, t.metadata) for t in expected
            ]
            echoed = asyncio.run(adapter.invoke("bank_SearchAccounts", SEARCH_QUERY))
            assert echoed["owner"] == SEARCH_QUERY["owner"]
            now = asyncio.run(adapter.invoke("bank_GetServerTime", {}))
            assert now == {"now": "2026-01-01T00:00:00Z"}
        finally:
            adapter.close()
    if mode == "test":
        # One file per answer: the two imports had to be fetched by name.
        assert server.reflection_requests == [
            "file_containing_symbol",
            "file_by_filename",
            "file_by_filename",
        ]


def test_reflection_types_stay_out_of_the_default_pool(reflecting_server):
    from google.protobuf import descriptor_pool

    adapter = _reflecting(reflecting_server.target)
    try:
        adapter.discover_tools()
    finally:
        adapter.close()
    with pytest.raises(KeyError):
        descriptor_pool.Default().FindMessageTypeByName("bank.GetAccountRequest")


def test_no_reflection_points_at_descriptor_set(server):
    error = _reflection_error(_reflecting(server.target))
    assert error == (
        f"Adapter 'bank': Server reflection is not available on {server.target}. Set "
        f"descriptor_set to a FileDescriptorSet built with protoc --include_imports."
    )
    assert server.calls == 0


def test_an_unreachable_target_does_not_mention_descriptor_sets():
    target = f"127.0.0.1:{_closed_port()}"
    error = _reflection_error(_reflecting(target))
    assert error == f"Adapter 'bank': Could not reach {target} for server reflection (UNAVAILABLE)."


def test_a_service_the_server_does_not_have_is_named(reflecting_server, caplog):
    caplog.set_level(logging.DEBUG)
    target = reflecting_server.target
    adapter = _reflecting(target, operations=[_op("GetAccount", service="bank.NoSuchService")])
    assert _reflection_error(adapter) == (
        f"Adapter 'bank': Service bank.NoSuchService was not found on {target}."
    )
    # The test servicer puts the marker in every ErrorResponse's error_message.
    assert "SECRET-DETAIL-123" not in caplog.text


def test_a_method_the_service_does_not_have_is_named(reflecting_server):
    adapter = _reflecting(reflecting_server.target, operations=[_op("GetNothing")])
    assert _reflection_error(adapter) == (
        f"Adapter 'bank': service '{SERVICE}' has no method 'GetNothing'."
    )


def test_reflection_found_symbol_that_is_not_a_service(reflecting_server):
    # bank.Account is a message: its file is served, but no service by that name.
    target = reflecting_server.target
    adapter = _reflecting(target, operations=[_op("GetAccount", service="bank.Account")])
    assert _reflection_error(adapter) == (
        f"Adapter 'bank': Service bank.Account was not found on {target}."
    )


@pytest.mark.parametrize(
    "code, problem",
    [
        ("PERMISSION_DENIED", "was refused (PERMISSION_DENIED). Check token_env."),
        ("INTERNAL", "failed (INTERNAL)."),
        ("UNIMPLEMENTED", "is not available"),
    ],
)
def test_reflection_error_responses_give_only_the_code(
    reflecting_server, monkeypatch, caplog, code, problem
):
    from grpc_reflection.v1alpha import reflection_pb2

    def refuse(request: Any) -> Any:
        return reflection_pb2.ServerReflectionResponse(
            error_response=reflection_pb2.ErrorResponse(
                error_code=getattr(grpc.StatusCode, code).value[0],
                error_message="SECRET-DETAIL-123",
            )
        )

    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(reflecting_server, "_reflect", refuse)
    error = _reflection_error(_reflecting(reflecting_server.target))
    assert problem in error
    assert "SECRET-DETAIL-123" not in error + caplog.text


def test_authenticated_reflection_end_to_end(tmp_path, tls_env, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    with AccountServer(tls=True, token=TOKEN, reflection="test") as server:
        refused = _reflection_error(_reflecting(server.target, **{**tls_env, "token_env": None}))
        assert refused == (
            f"Adapter 'bank': Server reflection on {server.target} was refused "
            f"(UNAUTHENTICATED). Check token_env."
        )
        assert server.reflection_requests == []  # refused before the servicer

        config = _config(Path("unused"), target=server.target, **tls_env)
        del config["descriptor_set"]
        app = Legacy2McpApp(
            Legacy2McpConfig(
                server=ServerConfig(name="test"),
                adapters=[AdapterConfig(id="bank", type="grpc", config=config)],
                security=SecurityConfig(
                    audit=AuditConfig(enabled=True, path=str(tmp_path / "audit.log"))
                ),
            )
        )
        try:
            [content] = asyncio.run(app._dispatch("bank_GetAccount", {"accountId": "A-7"}))
            assert json.loads(content.text)["accountId"] == "A-7"
        finally:
            app.close()
    audit = app.audit.path.read_text()
    assert [json.loads(line)["event"] for line in audit.splitlines()] == [
        "tool_call_start",
        "tool_call_success",
    ]
    for text in (refused, audit, caplog.text):
        assert TOKEN not in text


def test_a_slow_reflection_server_cannot_hang_startup(reflecting_server):
    reflecting_server.reflection_delay = 30
    started = time.monotonic()
    error = _reflection_error(_reflecting(reflecting_server.target, timeout_seconds=0.5))
    assert 0.4 < time.monotonic() - started < 5
    assert error == (
        f"Adapter 'bank': Server reflection on {reflecting_server.target} did not finish "
        f"within 0.5s."
    )


def test_the_deadline_covers_all_of_reflection(reflecting_server):
    # Each answer alone is well within the timeout; the three needed are not.
    reflecting_server.reflection_delay = 0.3
    started = time.monotonic()
    error = _reflection_error(_reflecting(reflecting_server.target, timeout_seconds=0.5))
    assert time.monotonic() - started < 3
    assert error.endswith("did not finish within 0.5s.")
    assert len(reflecting_server.reflection_requests) == 2


def _hostile_bank() -> Any:
    bank = file_descriptor()
    _message(bank, "Account").field.add(
        name="SECRET\nfield", number=-1, type=_FIELD.TYPE_STRING, label=_FIELD.LABEL_OPTIONAL
    )
    return bank


def _bank_importing(name: str) -> Any:
    bank = file_descriptor()
    bank.dependency.append(name)
    return bank


@pytest.mark.parametrize(
    "change",
    [
        "missing_import",
        "hostile_field",
        "unknown_type",
        "import_cycle",
        "wrong_answer_kind",
        "not_a_descriptor",
    ],
)
def test_unloadable_reflected_descriptors_echo_nothing(reflecting_server, monkeypatch, change):
    from grpc_reflection.v1alpha import reflection_pb2

    files = reflecting_server.reflection_files
    if change == "missing_import":
        del files["google/protobuf/timestamp.proto"]
    elif change == "hostile_field":
        files["bank/bank.proto"] = _hostile_bank()
    elif change == "unknown_type":
        bank = file_descriptor()
        _message(bank, "Account").field[0].type_name = ".bank.SECRETMissing"
        _message(bank, "Account").field[0].type = _FIELD.TYPE_MESSAGE
        files["bank/bank.proto"] = bank
    elif change == "import_cycle":
        files["bank/bank.proto"] = _bank_importing("SECRET/loop.proto")
        loop = descriptor_pb2.FileDescriptorProto(name="SECRET/loop.proto", package="loop")
        loop.dependency.append("bank/bank.proto")
        files["SECRET/loop.proto"] = loop
    else:
        real = reflecting_server._reflect

        def answer(request: Any) -> Any:
            if change == "wrong_answer_kind":
                return reflection_pb2.ServerReflectionResponse(
                    list_services_response=reflection_pb2.ListServiceResponse()
                )
            response = real(request)
            response.file_descriptor_response.file_descriptor_proto[0] = b"\xffSECRET"
            return response

        monkeypatch.setattr(reflecting_server, "_reflect", answer)

    target = reflecting_server.target
    error = _reflection_error(_reflecting(target))
    assert error == (
        f"Adapter 'bank': Server reflection on {target} returned descriptors that could not "
        f"be loaded."
    )


def test_the_number_of_reflected_files_is_capped(reflecting_server, monkeypatch):
    from legacy2mcp.adapters import grpc_adapter

    monkeypatch.setattr(grpc_adapter, "_MAX_REFLECTED_FILES", 2)
    target = reflecting_server.target
    assert _reflection_error(_reflecting(target)) == (
        f"Adapter 'bank': Server reflection on {target} returned more than 2 descriptor files."
    )
    assert len(reflecting_server.reflection_requests) == 3


def test_the_receive_cap_applies_to_reflection(reflecting_server):
    error = _reflection_error(_reflecting(reflecting_server.target, max_response_bytes=10))
    assert error.endswith("failed (RESOURCE_EXHAUSTED).")


@pytest.mark.parametrize("failure", ["unimplemented", "not_found", "timeout", "unloadable"])
def test_a_failed_reflection_closes_its_channel(monkeypatch, failure):
    opened: list[Any] = []
    real_channel = grpc.insecure_channel

    def channel(target: str, options: Any) -> Any:
        opened.append(real_channel(target, options=options))
        return opened[-1]

    monkeypatch.setattr(grpc, "insecure_channel", channel)
    with AccountServer(reflection=None if failure == "unimplemented" else "test") as server:
        operations = [_op("GetAccount", service="bank.Nope" if failure == "not_found" else SERVICE)]
        if failure == "timeout":
            server.reflection_delay = 30
        if failure == "unloadable":
            del server.reflection_files["google/protobuf/empty.proto"]
        _reflection_error(_reflecting(server.target, operations=operations, timeout_seconds=0.5))
    assert len(opened) == 1
    with pytest.raises(ValueError, match="closed channel"):
        opened[0].unary_unary(f"/{SERVICE}/GetAccount")(b"", timeout=5)


def test_missing_reflection_package_gives_an_install_hint(reflecting_server, monkeypatch):
    monkeypatch.setitem(sys.modules, "grpc_reflection.v1alpha", None)
    error = _reflection_error(_reflecting(reflecting_server.target))
    assert 'pip install "legacy2mcp[grpc]"' in error


# --- reflection: review fixes ---------------------------------------------

_UNLOADABLE = "returned descriptors that could not be loaded."


def _answer(request: Any, *files: Any) -> Any:
    from grpc_reflection.v1alpha import reflection_pb2

    return reflection_pb2.ServerReflectionResponse(
        original_request=request,
        file_descriptor_response=reflection_pb2.FileDescriptorResponse(
            file_descriptor_proto=[f.SerializeToString() for f in files]
        ),
    )


@pytest.mark.parametrize("answer", ["empty", "unrelated", "already_received"])
def test_a_dependency_answer_without_the_requested_file_fails_at_once(
    reflecting_server, monkeypatch, answer
):
    real = reflecting_server._reflect
    unrelated = descriptor_pb2.FileDescriptorProto(name="other/other.proto", package="other")

    def reflect(request: Any) -> Any:
        if request.WhichOneof("message_request") != "file_by_filename":
            return real(request)
        if answer == "empty":
            return _answer(request)
        if answer == "unrelated":
            return _answer(request, unrelated)
        return _answer(request, reflecting_server.reflection_files["bank/bank.proto"])

    monkeypatch.setattr(reflecting_server, "_reflect", reflect)
    error = _reflection_error(_reflecting(reflecting_server.target))
    assert error.endswith(_UNLOADABLE)
    assert reflecting_server.reflection_requests == ["file_containing_symbol", "file_by_filename"]


def test_an_empty_service_answer_fails_at_once(reflecting_server, monkeypatch):
    monkeypatch.setattr(reflecting_server, "_reflect", lambda request: _answer(request))
    assert _reflection_error(_reflecting(reflecting_server.target)).endswith(_UNLOADABLE)
    assert reflecting_server.reflection_requests == ["file_containing_symbol"]


def test_bundled_answers_need_no_further_requests(reflecting_server):
    reflecting_server.reflection_bundle = True
    adapter = _reflecting(reflecting_server.target, operations=_shape_ops())
    try:
        assert len(adapter.discover_tools()) == 2
        assert asyncio.run(adapter.invoke("bank_GetServerTime", {})) == {
            "now": "2026-01-01T00:00:00Z"
        }
    finally:
        adapter.close()
    assert reflecting_server.reflection_requests == ["file_containing_symbol"]


def test_imports_bundled_into_a_dependency_answer_are_not_requested_again(
    reflecting_server, monkeypatch
):
    real = reflecting_server._reflect
    files = reflecting_server.reflection_files

    def reflect(request: Any) -> Any:
        if request.file_by_filename == "google/protobuf/empty.proto":
            return _answer(
                request,
                files["google/protobuf/empty.proto"],
                files["google/protobuf/timestamp.proto"],
            )
        return real(request)

    monkeypatch.setattr(reflecting_server, "_reflect", reflect)
    adapter = _reflecting(reflecting_server.target)
    try:
        assert [t.name for t in adapter.discover_tools()] == ["bank_GetAccount"]
    finally:
        adapter.close()
    assert reflecting_server.reflection_requests == ["file_containing_symbol", "file_by_filename"]


def _recursive_request(bank: Any) -> None:
    _message(bank, "GetAccountRequest").field.add(
        name="SECRETself",
        number=9,
        type=_FIELD.TYPE_MESSAGE,
        type_name=".bank.GetAccountRequest",
        label=_FIELD.LABEL_OPTIONAL,
    )


def _timestamp_request(bank: Any) -> None:
    _message(bank, "GetAccountRequest").field.add(
        name="SECRETwhen",
        number=9,
        type=_FIELD.TYPE_MESSAGE,
        type_name=".google.protobuf.Timestamp",
        label=_FIELD.LABEL_OPTIONAL,
    )


@pytest.mark.parametrize(
    "change, reason",
    [
        (_recursive_request, "recursive messages are not supported in a gRPC request."),
        (
            _timestamp_request,
            "well-known types other than google.protobuf.Empty are not supported in a gRPC "
            "request.",
        ),
    ],
)
def test_reflected_schema_errors_name_no_backend_type(reflecting_server, change, reason):
    bank = file_descriptor()
    change(bank)
    reflecting_server.reflection_files["bank/bank.proto"] = bank
    error = _reflection_error(_reflecting(reflecting_server.target))
    assert error == (
        f"Adapter 'bank': {SERVICE}/GetAccount: the request type from server reflection "
        f"can't be used: {reason}"
    )
    assert "SECRET" not in error and "GetAccountRequest" not in error


def test_descriptor_set_schema_errors_keep_their_detail(tmp_path):
    bank = file_descriptor()
    _recursive_request(bank)
    path = _write_set(tmp_path / "recursive.protoset", [*well_known_files(), bank])
    with pytest.raises(AdapterError) as info:
        _adapter(path).discover_tools()
    assert "bank.GetAccountRequest is recursive" in str(info.value)


def test_reflected_type_names_stay_out_of_call_errors(reflecting_server):
    adapter = _reflecting(reflecting_server.target, operations=[_op("GetAccount"), *_shape_ops()])
    try:
        adapter.discover_tools()
        with pytest.raises(AdapterError) as encode:
            asyncio.run(
                adapter.invoke("bank_SearchAccounts", {"moneyByBranch": {"99999999999": {}}})
            )
        reflecting_server.malformed_response = b"\x12\x64S"
        with pytest.raises(AdapterError) as decode:
            asyncio.run(adapter.invoke("bank_GetAccount", {"accountId": "A-1"}))
    finally:
        adapter.close()
    assert str(encode.value) == (
        f"bank_SearchAccounts: arguments could not be encoded as the request type of "
        f"{SERVICE}/SearchAccounts."
    )
    assert str(decode.value) == (
        f"bank_GetAccount: response could not be decoded as the response type of "
        f"{SERVICE}/GetAccount."
    )


@pytest.mark.parametrize("raw", [b"\xff\xff\xff", b"\x12\x64S", b"\x0a\x02\xff\xfe"])
def test_a_malformed_reflection_answer_is_not_logged(reflecting_server, caplog, raw):
    caplog.set_level(logging.DEBUG)
    reflecting_server.reflection_raw = raw
    assert _reflection_error(_reflecting(reflecting_server.target)).endswith(_UNLOADABLE)
    for record in caplog.records:
        text = record.getMessage() + (str(record.exc_info[1]) if record.exc_info else "")
        assert "Exception deserializing" not in text
        assert "DecodeError" not in text and "parse" not in text.lower(), text
        assert record.exc_info is None, record.name


class _Clock:
    """time.monotonic plus an offset a test moves forward."""

    def __init__(self) -> None:
        self.offset = 0.0

    def __call__(self) -> float:
        return time.monotonic() + self.offset


@pytest.mark.parametrize("step", ["_check_structure", "_build_pool", "request_schema"])
@pytest.mark.parametrize("source", ["reflection", "descriptor_set"])
def test_local_processing_counts_against_the_reflection_deadline(
    reflecting_server, descriptor_set, monkeypatch, step, source
):
    from legacy2mcp.adapters import grpc_adapter

    clock = _Clock()
    real = getattr(grpc_adapter, step)

    def slow(*args: Any, **kwargs: Any) -> Any:
        result = real(*args, **kwargs)
        clock.offset += 0.45  # as if this step took 0.45 s
        return result

    monkeypatch.setattr(grpc_adapter, "_clock", clock)
    monkeypatch.setattr(grpc_adapter, step, slow)
    if source == "descriptor_set":
        # No reflection, no deadline on reading a local file.
        adapter = _adapter(descriptor_set, target=reflecting_server.target, timeout_seconds=0.35)
        assert [t.name for t in adapter.discover_tools()] == ["bank_GetAccount"]
        return
    adapter = _reflecting(reflecting_server.target, timeout_seconds=0.35)
    assert _reflection_error(adapter) == (
        f"Adapter 'bank': Server reflection on {reflecting_server.target} did not finish "
        f"within 0.35s."
    )


def test_reflection_with_no_operations_opens_no_channel(monkeypatch, tls_env):
    opened: list[str] = []
    monkeypatch.setattr(grpc, "insecure_channel", lambda *a, **k: opened.append("insecure"))
    monkeypatch.setattr(grpc, "secure_channel", lambda *a, **k: opened.append("secure"))
    target = f"127.0.0.1:{_closed_port()}"
    assert _reflecting(target, operations=[]).discover_tools() == []
    assert _reflecting(target, operations=[], **tls_env).discover_tools() == []
    assert opened == []
    # Settings and the environment are still checked.
    monkeypatch.delenv("BANK_TOKEN")
    with pytest.raises(AdapterError, match="'BANK_TOKEN' is not set"):
        _reflecting(target, operations=[], **tls_env).discover_tools()


@pytest.mark.parametrize("transport", [True, False])
@pytest.mark.parametrize("kind", ["file_containing_symbol", "file_by_filename"])
def test_not_found_depends_on_what_was_asked(
    reflecting_server, monkeypatch, caplog, transport, kind
):
    caplog.set_level(logging.DEBUG)
    target = reflecting_server.target
    if transport:
        reflecting_server.reflection_abort = {kind: grpc.StatusCode.NOT_FOUND}
    elif kind == "file_containing_symbol":
        monkeypatch.setitem(reflecting_server.__dict__, "_pool", descriptor_pool_without_bank())
    else:
        del reflecting_server.reflection_files["google/protobuf/empty.proto"]
    error = _reflection_error(_reflecting(target))
    if kind == "file_containing_symbol":
        assert error == f"Adapter 'bank': Service {SERVICE} was not found on {target}."
    else:
        assert error.endswith(_UNLOADABLE)
    assert "SECRET-DETAIL-123" not in error + caplog.text


def descriptor_pool_without_bank() -> Any:
    from google.protobuf import descriptor_pool

    return descriptor_pool.DescriptorPool()


# --- end to end -----------------------------------------------------------


def _app(tmp_path: Path, descriptor_set: Path, target: str, **overrides: Any) -> Legacy2McpApp:
    config = Legacy2McpConfig(
        server=ServerConfig(name="test"),
        adapters=[
            AdapterConfig(
                id="bank",
                type="grpc",
                config=_config(descriptor_set, target=target, **overrides),
            )
        ],
        security=SecurityConfig(audit=AuditConfig(enabled=True, path=str(tmp_path / "audit.log"))),
    )
    return Legacy2McpApp(config)


def test_end_to_end_call_is_audit_logged(tmp_path, descriptor_set, server):
    app = _app(tmp_path, descriptor_set, server.target)
    try:
        [content] = asyncio.run(app._dispatch("bank_GetAccount", {"accountId": "A-7"}))
        assert json.loads(content.text)["accountId"] == "A-7"

        server.fail_with = grpc.StatusCode.UNAVAILABLE
        server.fail_details = "SECRET-DETAIL-123"
        with pytest.raises(ValueError, match="backend returned UNAVAILABLE"):
            asyncio.run(app._dispatch("bank_GetAccount", {"accountId": "A-8"}))

        # Rejected by the schema before the backend is called.
        with pytest.raises(ValueError, match="schema validation"):
            asyncio.run(app._dispatch("bank_GetAccount", {"account_id": "A-9"}))
    finally:
        app.close()

    log = app.audit.path.read_text()
    events = [json.loads(line)["event"] for line in log.splitlines()]
    assert events == [
        "tool_call_start",
        "tool_call_success",
        "tool_call_start",
        "tool_call_error",
        "tool_call_start",
        "tool_call_error",
    ]
    assert "SECRET-DETAIL-123" not in log
    assert server.calls == 2


def test_hidden_write_is_rejected_by_dispatch(tmp_path, descriptor_set, server):
    app = _app(
        tmp_path,
        descriptor_set,
        server.target,
        operations=[_op("GetAccount"), _op("TransferFunds"), _op("GetAndResetBalance", write=True)],
    )
    try:
        for tool in ("bank_TransferFunds", "bank_GetAndResetBalance"):
            with pytest.raises(ValueError, match="Unknown tool"):
                asyncio.run(app._dispatch(tool, {"accountId": "A-1"}))
    finally:
        app.close()
    assert server.calls == 0


# --- optional dependency --------------------------------------------------


def test_importing_the_adapter_does_not_import_grpc():
    code = (
        "import sys, legacy2mcp.server, legacy2mcp.adapters.grpc_adapter, "
        "legacy2mcp.schema.protobuf_to_jsonschema; "
        "loaded = [m for m in ('grpc', 'grpc_reflection', 'google.protobuf') if m in sys.modules]; "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
