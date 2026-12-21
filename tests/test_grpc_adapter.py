from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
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
)

# The grpc extra is optional: without it this module is skipped and the
# rest of the suite still runs on the core install.
pytest.importorskip("grpc")

import grpc  # noqa: E402

from legacy2mcp.adapters.grpc_adapter import GrpcAdapter, is_read_method  # noqa: E402
from legacy2mcp.capabilities import summarize_capabilities  # noqa: E402
from legacy2mcp.server import Legacy2McpApp  # noqa: E402
from tests.grpc_test_service import (  # noqa: E402
    LEGACY_SERVICE,
    SERVICE,
    AccountServer,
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
    [record] = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert f"{SERVICE}/Process" in record.getMessage()
    assert "read_only" in record.getMessage()


def test_read_only_on_a_plain_name_does_not_warn(descriptor_set, caplog):
    caplog.set_level(logging.WARNING, logger="legacy2mcp.grpc")
    _discover(descriptor_set, _op("AccountSummary", read_only=True))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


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
    with pytest.raises(AdapterError, match=f"{SERVICE}/DeleteEverything"):
        adapter.discover_tools()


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
    with pytest.raises(AdapterError, match=f"{SERVICE}/GetNothing"):
        adapter.discover_tools()


def test_unreadable_descriptor_set_is_a_clear_error(tmp_path):
    adapter = _adapter(tmp_path / "missing.protoset")
    with pytest.raises(AdapterError, match="descriptor_set"):
        adapter.discover_tools()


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
        adapter.discover_tools,
        lambda: asyncio.run(adapter.invoke("bank_GetAccount", {})),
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
