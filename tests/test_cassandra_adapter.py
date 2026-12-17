from __future__ import annotations

import asyncio
import json
import threading
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from uuid import UUID

import pytest

from legacy2mcp.adapters.base import AdapterError
from legacy2mcp.adapters.cassandra_adapter import (
    CassandraAdapter,
    _build_session,
    _jsonable,
)
from legacy2mcp.config import (
    AdapterConfig,
    AuditConfig,
    CassandraAdapterSettings,
    Legacy2McpConfig,
    SecurityConfig,
    ServerConfig,
)
from legacy2mcp.server import Legacy2McpApp

KEYSPACE = "shop"
TABLE = "orders"

# What `system_schema.columns` returns for shop.orders: a composite partition
# key of one column, two clustering columns, and two regular columns.
SCHEMA = {
    (KEYSPACE, TABLE): [
        {"column_name": "tenant", "kind": "partition_key", "position": 0, "type": "text"},
        {"column_name": "created_at", "kind": "clustering", "position": 0, "type": "timestamp"},
        {"column_name": "order_id", "kind": "clustering", "position": 1, "type": "uuid"},
        {"column_name": "total", "kind": "regular", "position": -1, "type": "decimal"},
        {"column_name": "tags", "kind": "regular", "position": -1, "type": "set<text>"},
    ]
}

ROW = {
    "tenant": "acme",
    "created_at": datetime(2026, 12, 1, 9, 30, tzinfo=timezone.utc),
    "order_id": UUID("2f9c9b8e-1f4a-4a9a-9f0e-6a1f0d6f2c11"),
    "total": Decimal("42.50"),
    "tags": {"priority", "eu"},
}


class FakePrepared:
    """Stands in for a driver PreparedStatement: it only carries the CQL."""

    def __init__(self, cql: str):
        self.cql = cql


class FakeSession:
    """An in-process stand-in for cassandra.cluster.Session.

    Raw statements (introspection against system_schema) are answered from
    `schema`; prepared statements are recorded with their bound values and
    return `rows`.
    """

    def __init__(self, schema=None, rows=None, error: Exception | None = None):
        self.schema = schema if schema is not None else dict(SCHEMA)
        self.rows = rows if rows is not None else [dict(ROW)]
        self.error = error
        self.prepared_cql: list[str] = []
        self.executed: list[tuple[str, list]] = []
        self.raw_queries: list[tuple[str, tuple]] = []
        #: Threads the driver calls ran on, to prove they leave the event loop.
        self.prepare_threads: list[int] = []
        self.execute_threads: list[int] = []

    def prepare(self, cql: str) -> FakePrepared:
        self.prepare_threads.append(threading.get_ident())
        self.prepared_cql.append(cql)
        return FakePrepared(cql)

    def execute(self, statement, parameters=None):
        if isinstance(statement, str):
            self.raw_queries.append((statement, parameters))
            keyspace, table = parameters
            if statement.startswith("SELECT table_name"):
                return [{"table_name": table}] if (keyspace, table) in self.schema else []
            if statement.startswith("SELECT column_name"):
                return [dict(column) for column in self.schema.get((keyspace, table), [])]
            raise AssertionError(f"unexpected raw query: {statement}")
        if self.error is not None:
            raise self.error
        self.execute_threads.append(threading.get_ident())
        self.executed.append((statement.cql, list(parameters or [])))
        return [dict(row) for row in self.rows]


def _settings(**overrides) -> CassandraAdapterSettings:
    config = {
        "hosts": ["cassandra.internal"],
        "keyspace": KEYSPACE,
        "tables": [
            {
                "name": TABLE,
                "columns": ["tenant", "created_at", "order_id", "total"],
                "max_rows": 50,
            }
        ],
    }
    config.update(overrides)
    return CassandraAdapterSettings.model_validate(config)


def _adapter(**overrides) -> tuple[CassandraAdapter, FakeSession]:
    session = FakeSession()
    return CassandraAdapter("orders", _settings(**overrides), session=session), session


def test_discovers_one_select_tool_per_allowlisted_table():
    adapter, session = _adapter()

    tools = adapter.discover_tools()

    assert [tool.name for tool in tools] == ["orders_select_orders"]
    # Discovery reads the catalog and nothing else.
    assert [query for query, _ in session.raw_queries][0].startswith("SELECT table_name")
    assert session.executed == []


def test_input_schema_requires_the_whole_partition_key():
    adapter, _ = _adapter()

    (tool,) = adapter.discover_tools()

    assert tool.input_schema["required"] == ["tenant"]
    assert tool.input_schema["additionalProperties"] is False
    assert tool.input_schema["properties"] == {
        "tenant": {"type": "string"},
        "created_at_min": {"type": "string", "format": "date-time"},
        "created_at_max": {"type": "string", "format": "date-time"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 50},
    }
    assert tool.output_schema["items"]["properties"] == {
        "tenant": {"type": "string"},
        "created_at": {"type": "string", "format": "date-time"},
        "order_id": {"type": "string", "format": "uuid"},
        "total": {"type": "number"},
    }


def test_invoke_binds_the_partition_key_and_caps_the_limit():
    adapter, session = _adapter()
    adapter.discover_tools()

    rows = asyncio.run(adapter.invoke("orders_select_orders", {"tenant": "acme"}))

    assert [row["tenant"] for row in rows] == ["acme"]
    cql, values = session.executed[0]
    assert values == ["acme", 50]
    assert cql.endswith("LIMIT ?")
    assert '"shop"."orders"' in cql


def test_a_clustering_range_adds_its_own_prepared_statement():
    adapter, session = _adapter()
    adapter.discover_tools()

    asyncio.run(
        adapter.invoke(
            "orders_select_orders",
            {
                "tenant": "acme",
                "created_at_min": "2026-12-01T00:00:00Z",
                "created_at_max": "2026-12-31T23:59:59Z",
            },
        )
    )

    cql, values = session.executed[0]
    assert values == [
        "acme",
        datetime(2026, 12, 1, tzinfo=timezone.utc),
        datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
        50,
    ]
    assert '"created_at" >= ?' in cql
    assert '"created_at" <= ?' in cql


def test_limit_cannot_exceed_the_configured_row_cap():
    adapter, session = _adapter()
    adapter.discover_tools()

    asyncio.run(adapter.invoke("orders_select_orders", {"tenant": "acme", "limit": 5000}))

    assert session.executed[0][1] == ["acme", 50]


def test_every_select_runs_as_a_prepared_statement():
    adapter, session = _adapter()
    adapter.discover_tools()

    asyncio.run(adapter.invoke("orders_select_orders", {"tenant": "acme"}))
    asyncio.run(
        adapter.invoke("orders_select_orders", {"tenant": "acme", "created_at_min": "2026-12-01"})
    )

    # Two shapes, prepared once each, and both executed from the prepared form.
    assert len(session.prepared_cql) == 2
    assert session.executed[0][0] == session.prepared_cql[0]
    assert session.executed[1][0] == session.prepared_cql[1]
    assert all(query.startswith("SELECT") for query, _ in session.raw_queries)


def test_a_configured_column_missing_from_the_schema_is_refused():
    adapter, _ = _adapter(tables=[{"name": TABLE, "columns": ["tenant", "nope"]}])

    with pytest.raises(AdapterError, match="not found in the live schema"):
        adapter.discover_tools()


def test_a_table_missing_from_the_catalog_is_skipped():
    adapter, _ = _adapter(tables=[{"name": "ghost", "columns": None}])

    assert adapter.discover_tools() == []


def test_backend_failure_surfaces_as_adapter_error():
    adapter = CassandraAdapter(
        "orders", _settings(), session=FakeSession(error=RuntimeError("no hosts available"))
    )
    adapter.discover_tools()

    with pytest.raises(AdapterError, match="no hosts available"):
        asyncio.run(adapter.invoke("orders_select_orders", {"tenant": "acme"}))


def test_unknown_tool_is_refused():
    adapter, _ = _adapter()
    adapter.discover_tools()

    with pytest.raises(AdapterError, match="Unknown tool"):
        asyncio.run(adapter.invoke("orders_drop_orders", {"tenant": "acme"}))


def test_no_write_tools_exist_even_when_writes_are_enabled():
    adapter, _ = _adapter(allow_write_operations=True)

    names = [tool.name for tool in adapter.discover_tools()]

    assert names == ["orders_select_orders"]
    assert not any(name.startswith(("orders_insert", "orders_update", "orders_delete")) for name in names)


def test_rows_are_json_serializable():
    adapter, _ = _adapter(tables=[{"name": TABLE, "max_rows": 50}])
    adapter.discover_tools()

    rows = asyncio.run(adapter.invoke("orders_select_orders", {"tenant": "acme"}))

    encoded = json.loads(json.dumps(rows))
    assert encoded[0]["order_id"] == "2f9c9b8e-1f4a-4a9a-9f0e-6a1f0d6f2c11"
    assert encoded[0]["total"] == "42.50"
    assert sorted(encoded[0]["tags"]) == ["eu", "priority"]
    assert encoded[0]["created_at"].startswith("2026-12-01T09:30")


def test_the_column_allowlist_projects_the_returned_rows():
    adapter, _ = _adapter()
    (tool,) = adapter.discover_tools()

    rows = asyncio.run(adapter.invoke("orders_select_orders", {"tenant": "acme"}))

    assert set(rows[0]) == {"tenant", "created_at", "order_id", "total"}
    assert "tags" not in tool.output_schema["items"]["properties"]


def test_jsonable_covers_driver_value_types():
    assert _jsonable(b"\x00\x01") == "AAE="
    assert _jsonable(Decimal("1.5")) == "1.5"
    assert _jsonable({"a": {1, 2}}) == {"a": [1, 2]}
    assert _jsonable(None) is None


# -- value conversion ----------------------------------------------------

#: (CQL type, the JSON value a caller sends, the object the driver needs).
BOUND_VALUES = [
    ("uuid", "2f9c9b8e-1f4a-4a9a-9f0e-6a1f0d6f2c11", UUID("2f9c9b8e-1f4a-4a9a-9f0e-6a1f0d6f2c11")),
    ("timeuuid", "d2177dd0-eaa2-11de-a572-001b779c76e3", UUID("d2177dd0-eaa2-11de-a572-001b779c76e3")),
    ("timestamp", "2026-12-01T00:00:00Z", datetime(2026, 12, 1, tzinfo=timezone.utc)),
    (
        "timestamp",
        "2026-12-01T07:30:00+08:00",
        datetime(2026, 12, 1, 7, 30, tzinfo=timezone(timedelta(hours=8))),
    ),
    ("date", "2026-12-01", date(2026, 12, 1)),
    ("time", "12:34:56.789", time(12, 34, 56, 789000)),
    ("blob", "AAE=", b"\x00\x01"),
    ("decimal", "42.50", Decimal("42.50")),
    ("inet", "10.0.0.7", "10.0.0.7"),
]

#: Values that do not parse as their CQL type, so the adapter has to refuse them.
UNPARSEABLE_VALUES = [
    ("uuid", "not-a-uuid"),
    ("timeuuid", "not-a-uuid"),
    ("timestamp", "yesterday"),
    ("date", "2026-13-01"),
    ("time", "half past"),
    ("blob", "not base64!"),
    ("decimal", "not-a-number"),
    ("inet", "999.1.1.1"),
]


def _key_adapter(cql_type: str, name: str = "pk") -> tuple[CassandraAdapter, FakeSession]:
    """An adapter whose only table has one partition-key column of `cql_type`."""
    schema = {
        (KEYSPACE, TABLE): [{"column_name": name, "kind": "partition_key", "position": 0, "type": cql_type}]
    }
    session = FakeSession(schema=schema)
    adapter = CassandraAdapter("orders", _settings(tables=[{"name": TABLE}]), session=session)
    adapter.discover_tools()
    return adapter, session


def _bound_value(cql_type: str, argument_value) -> object:
    adapter, session = _key_adapter(cql_type)
    asyncio.run(adapter.invoke("orders_select_orders", {"pk": argument_value}))
    cql, values = session.executed[0]
    assert cql.endswith("LIMIT ?")
    return values[0]


@pytest.mark.parametrize("cql_type, json_value, expected", BOUND_VALUES)
def test_a_key_value_is_converted_to_the_type_the_driver_needs(cql_type, json_value, expected):
    bound = _bound_value(cql_type, json_value)

    assert isinstance(bound, type(expected))
    assert bound == expected


@pytest.mark.parametrize("cql_type, json_value, expected", BOUND_VALUES)
def test_the_real_drivers_serializer_accepts_the_bound_value(cql_type, json_value, expected):
    # The fake session takes any value, so the conversion is only proven
    # against the driver's own serializers; skipped when the extra is absent.
    cqltypes = pytest.importorskip("cassandra.cqltypes")
    serializers = {
        "uuid": cqltypes.UUIDType,
        "timeuuid": cqltypes.TimeUUIDType,
        "timestamp": cqltypes.TimestampType,
        "date": cqltypes.SimpleDateType,
        "time": cqltypes.TimeType,
        "blob": cqltypes.BytesType,
        "decimal": cqltypes.DecimalType,
        "inet": cqltypes.InetAddressType,
    }

    bound = _bound_value(cql_type, json_value)

    assert serializers[cql_type].serialize(bound, 4)


@pytest.mark.parametrize("cql_type, bad_value", UNPARSEABLE_VALUES)
def test_an_unparseable_value_is_an_adapter_error_naming_the_argument(cql_type, bad_value):
    adapter, session = _key_adapter(cql_type)

    with pytest.raises(AdapterError, match="argument 'pk'"):
        asyncio.run(adapter.invoke("orders_select_orders", {"pk": bad_value}))

    # Refused before anything reached the cluster.
    assert session.executed == []


def test_a_frozen_scalar_key_is_converted_like_the_scalar_itself():
    bound = _bound_value("frozen<uuid>", "2f9c9b8e-1f4a-4a9a-9f0e-6a1f0d6f2c11")

    assert bound == UUID("2f9c9b8e-1f4a-4a9a-9f0e-6a1f0d6f2c11")


# -- the event loop ------------------------------------------------------


def test_prepare_and_execute_run_off_the_event_loop():
    adapter, session = _adapter()
    adapter.discover_tools()
    loop_thread = threading.get_ident()

    asyncio.run(adapter.invoke("orders_select_orders", {"tenant": "acme"}))

    assert session.prepare_threads and session.execute_threads
    assert loop_thread not in session.prepare_threads
    assert loop_thread not in session.execute_threads


# -- catalog spelling ----------------------------------------------------


def test_a_config_name_in_another_case_finds_the_catalog_table():
    # system_schema stores unquoted names lower-cased, so a config written the
    # way a DBA says it (`Shop.Orders`) still has to find `shop.orders`.
    session = FakeSession()
    adapter = CassandraAdapter(
        "orders", _settings(keyspace="Shop", tables=[{"name": "Orders"}]), session=session
    )

    (tool,) = adapter.discover_tools()
    asyncio.run(adapter.invoke(tool.name, {"tenant": "acme"}))

    assert tool.name == "orders_select_Orders"
    assert '"shop"."orders"' in session.executed[0][0]


def test_a_quoted_mixed_case_table_is_found_by_its_exact_name():
    schema = {
        (KEYSPACE, "Orders"): [
            {"column_name": "tenant", "kind": "partition_key", "position": 0, "type": "text"}
        ]
    }
    session = FakeSession(schema=schema)
    adapter = CassandraAdapter("orders", _settings(tables=[{"name": "Orders"}]), session=session)

    (tool,) = adapter.discover_tools()
    asyncio.run(adapter.invoke(tool.name, {"tenant": "acme"}))

    assert '"shop"."Orders"' in session.executed[0][0]


def test_settings_reject_a_username_without_a_password_env():
    with pytest.raises(ValueError, match="password_env is required"):
        _settings(username="app")


def test_settings_reject_a_repeated_table():
    with pytest.raises(ValueError, match="more than once"):
        _settings(tables=[{"name": TABLE}, {"name": TABLE}])


def test_missing_password_environment_variable_is_reported(monkeypatch):
    settings = _settings(username="app", password_env="CASSANDRA_PASSWORD")
    monkeypatch.delenv("CASSANDRA_PASSWORD", raising=False)

    with pytest.raises(ValueError, match="CASSANDRA_PASSWORD"):
        settings.resolve_password()

    monkeypatch.setenv("CASSANDRA_PASSWORD", "secret")
    assert settings.resolve_password() == "secret"


def test_the_driver_is_only_needed_when_connecting():
    # cassandra-driver is an optional extra, so it is not installed here: the
    # adapter must say so instead of raising ImportError from somewhere deep.
    with pytest.raises(AdapterError, match=r"legacy2mcp\[cassandra\]"):
        _build_session(_settings())


def test_end_to_end_call_is_audit_logged(tmp_path, monkeypatch):
    import legacy2mcp.adapters.cassandra_adapter as cassandra_module

    fake = FakeSession()
    monkeypatch.setattr(cassandra_module, "_build_session", lambda settings: fake)

    config = Legacy2McpConfig(
        server=ServerConfig(name="test"),
        adapters=[
            AdapterConfig(
                id="orders",
                type="cassandra",
                enabled=True,
                config={
                    "hosts": ["cassandra.internal"],
                    "keyspace": KEYSPACE,
                    "tables": [{"name": TABLE, "max_rows": 10}],
                },
            )
        ],
        security=SecurityConfig(audit=AuditConfig(enabled=True, path=str(tmp_path / "audit.log"))),
    )
    app = Legacy2McpApp(config)

    result = asyncio.run(app._dispatch("orders_select_orders", {"tenant": "acme"}))

    assert json.loads(result[0].text)[0]["tenant"] == "acme"
    events = [json.loads(line)["event"] for line in app.audit.path.read_text().strip().splitlines()]
    assert "tool_call_start" in events
    assert "tool_call_success" in events
    app.close()


def test_the_server_rejects_a_call_without_the_partition_key(tmp_path, monkeypatch):
    import legacy2mcp.adapters.cassandra_adapter as cassandra_module

    monkeypatch.setattr(cassandra_module, "_build_session", lambda settings: FakeSession())
    config = Legacy2McpConfig(
        server=ServerConfig(name="test"),
        adapters=[
            AdapterConfig(
                id="orders",
                type="cassandra",
                enabled=True,
                config={"hosts": ["cassandra.internal"], "keyspace": KEYSPACE, "tables": [{"name": TABLE}]},
            )
        ],
        security=SecurityConfig(audit=AuditConfig(enabled=False, path=str(tmp_path / "audit.log"))),
    )
    app = Legacy2McpApp(config)

    with pytest.raises(ValueError, match="failed schema validation"):
        asyncio.run(app._dispatch("orders_select_orders", {}))
    app.close()
