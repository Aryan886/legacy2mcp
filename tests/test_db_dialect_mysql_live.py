"""
MySqlDialect against a real MySQL and/or MariaDB server. Each test gets a
scratch database of its own and drops it afterwards. Skipped unless
PyMySQL is installed and LEGACY2MCP_TEST_MYSQL_DSN and/or
LEGACY2MCP_TEST_MARIADB_DSN hold the DSN of a user that may create and
drop databases, e.g.:

    pip install -e ".[dev,db-mysql]"
    docker run -d --rm -p 53306:3306 -e MYSQL_ROOT_PASSWORD=pw mysql:8.4
    docker run -d --rm -p 53307:3306 -e MARIADB_ROOT_PASSWORD=pw mariadb:lts
    LEGACY2MCP_TEST_MYSQL_DSN=mysql://root:pw@127.0.0.1:53306/ \\
    LEGACY2MCP_TEST_MARIADB_DSN=mysql://root:pw@127.0.0.1:53307/ \\
        pytest tests/test_db_dialect_mysql_live.py
"""

from __future__ import annotations

import os
import sys
import uuid
from contextlib import closing
from decimal import Decimal
from urllib.parse import urlsplit, urlunsplit

import pytest

from legacy2mcp import cli
from legacy2mcp.adapters.base import AdapterError
from legacy2mcp.adapters.db_adapter import DbAdapter
from legacy2mcp.adapters.db_dialects import ColumnInfo, MySqlDialect
from legacy2mcp.config import DbAdapterSettings, load_config
from legacy2mcp.discovery.storedproc import contract_from_stored_procedures

pymysql = pytest.importorskip("pymysql")

SERVERS = ["LEGACY2MCP_TEST_MYSQL_DSN", "LEGACY2MCP_TEST_MARIADB_DSN"]

SCHEMA = """
CREATE TABLE orders (
    id INT AUTO_INCREMENT PRIMARY KEY,
    status VARCHAR(20) NOT NULL DEFAULT 'open',
    total DECIMAL(10, 2) NOT NULL,
    note TEXT,
    doubled DECIMAL(12, 2) AS (total * 2) VIRTUAL,
    ratio DOUBLE
);
INSERT INTO orders (status, total, note) VALUES ('open', 10.50, 'rush 50%'), ('closed', 20.00, NULL);
CREATE VIEW open_orders AS SELECT * FROM orders WHERE status = 'open';
"""


@pytest.fixture(params=SERVERS)
def server_dsn(request):
    dsn = os.environ.get(request.param)
    if not dsn:
        pytest.skip(f"{request.param} is not set")
    return dsn


@pytest.fixture()
def dsn(server_dsn):
    """The DSN of a fresh database holding SCHEMA."""
    name = f"l2m_{uuid.uuid4().hex[:8]}"
    with closing(_raw(server_dsn)) as conn, conn.cursor() as cur:
        cur.execute(f"CREATE DATABASE `{name}`")
        cur.execute(f"USE `{name}`")
        for statement in filter(str.strip, SCHEMA.split(";")):
            cur.execute(statement)
    yield _with_database(server_dsn, name)
    with closing(_raw(server_dsn)) as conn, conn.cursor() as cur:
        cur.execute(f"DROP DATABASE `{name}`")


def _with_database(dsn: str, name: str) -> str:
    return urlunsplit(urlsplit(dsn)._replace(path=f"/{name}"))


def _raw(dsn: str):
    """A plain read-write PyMySQL connection, outside the dialect."""
    url = urlsplit(dsn)
    return pymysql.connect(
        host=url.hostname,
        port=url.port or 3306,
        user=url.username,
        password=url.password or "",
        database=url.path.lstrip("/") or None,
        autocommit=True,
    )


def _rows(dsn: str, sql: str) -> list[tuple]:
    with closing(_raw(dsn)) as conn, conn.cursor() as cur:
        cur.execute(sql)
        return list(cur.fetchall())


def _statuses(dsn: str) -> list[str]:
    return [r[0] for r in _rows(dsn, "SELECT status FROM orders ORDER BY id")]


def _is_mariadb(dsn: str) -> bool:
    return "mariadb" in _rows(dsn, "SELECT VERSION()")[0][0].lower()


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "UPDATE orders SET status = 'closed'",
        "CREATE TABLE sneaky (x INT)",
        "CREATE TEMPORARY TABLE sneaky (x INT)",
    ],
)
def test_the_session_is_read_only_by_default(dsn, sql):
    dialect = MySqlDialect()
    with closing(dialect.connect(dsn, 5)) as conn:
        with pytest.raises(pymysql.err.OperationalError, match="READ ONLY"):
            dialect.execute_named(conn, sql, {})

    assert _statuses(dsn) == ["open", "closed"]
    assert [r[0] for r in _rows(dsn, "SHOW TABLES")] == ["open_orders", "orders"]


def test_the_session_takes_writes_when_they_are_allowed(dsn):
    dialect = MySqlDialect(allow_writes=True)
    with closing(dialect.connect(dsn, 5)) as conn:
        dialect.execute_named(conn, "INSERT INTO orders (total) VALUES (:total)", {"total": 5})

    # autocommit: the row is there for every other connection straight away
    assert _statuses(dsn) == ["open", "closed", "open"]


def test_list_tables_is_the_base_tables_of_the_dsn_database(dsn, server_dsn):
    dialect = MySqlDialect()
    other = urlsplit(dsn).path.lstrip("/")
    with closing(dialect.connect(dsn, 5)) as conn:
        assert dialect.list_tables(conn, None) == ["orders"]  # no view
        assert dialect.list_tables(conn, other) == ["orders"]
        assert dialect.list_tables(conn, "no_such_database") == []

    # with no database in the DSN, a schema has to be named
    with closing(dialect.connect(server_dsn, 5)) as conn:
        assert dialect.list_tables(conn, other) == ["orders"]


def test_a_mariadb_system_versioned_table_is_listed(dsn):
    if not _is_mariadb(dsn):
        pytest.skip("system-versioned tables are MariaDB's")
    with closing(_raw(dsn)) as conn, conn.cursor() as cur:
        cur.execute("CREATE TABLE history (x INT) WITH SYSTEM VERSIONING")
        cur.execute("CREATE SEQUENCE order_numbers")

    dialect = MySqlDialect()
    with closing(dialect.connect(dsn, 5)) as conn:
        assert dialect.list_tables(conn, None) == ["history", "orders"]  # not the sequence


def test_introspect_columns_maps_the_catalog_to_column_info(dsn):
    dialect = MySqlDialect()
    with closing(dialect.connect(dsn, 5)) as conn:
        columns = dialect.introspect_columns(conn, "orders", None)

        assert columns == [
            ColumnInfo(name="id", sql_type="int", nullable=False, has_default=True),
            ColumnInfo(name="status", sql_type="varchar", nullable=False, has_default=True),
            ColumnInfo(name="total", sql_type="decimal", nullable=False, has_default=False),
            ColumnInfo(name="note", sql_type="text", nullable=True, has_default=False),
            ColumnInfo(name="doubled", sql_type="decimal", nullable=True, has_default=True),
            ColumnInfo(name="ratio", sql_type="double", nullable=True, has_default=False),
        ]
        assert dialect.introspect_columns(conn, "orders", urlsplit(dsn).path.lstrip("/")) == columns
        assert dialect.introspect_columns(conn, "no_such_table", None) == []


def test_awkward_identifiers_are_quoted_and_read_back_as_named(dsn):
    table, column = "order `items`", "unit price"
    with closing(_raw(dsn)) as conn, conn.cursor() as cur:
        cur.execute("CREATE TABLE `order ``items``` (`unit price` DECIMAL(6, 2))")
        cur.execute("INSERT INTO `order ``items``` VALUES (9.50)")

    dialect = MySqlDialect()
    with closing(dialect.connect(dsn, 5)) as conn:
        assert table in dialect.list_tables(conn, None)
        assert [c.name for c in dialect.introspect_columns(conn, table, None)] == [column]
        sql = f"SELECT {dialect.quote_ident(column)} FROM {dialect.qualify(table, urlsplit(dsn).path.lstrip('/'))}"
        assert dialect.execute_named(conn, sql, {}) == [{column: Decimal("9.50")}]


def test_execute_named_binds_values_and_keeps_a_literal_percent(dsn):
    dialect = MySqlDialect()
    with closing(dialect.connect(dsn, 5)) as conn:
        assert dialect.execute_named(
            conn, "SELECT id FROM orders WHERE status = :status AND note LIKE '%50\\%'", {"status": "open"}
        ) == [{"id": 1}]
        # a value is data, never SQL
        assert dialect.execute_named(
            conn, "SELECT id FROM orders WHERE status = :status", {"status": "open' OR '1'='1"}
        ) == []


def test_two_statements_in_one_query_are_refused(dsn):
    dialect = MySqlDialect(allow_writes=True)
    with closing(dialect.connect(dsn, 5)) as conn:
        with pytest.raises(pymysql.err.ProgrammingError):
            dialect.execute_named(conn, "SELECT 1; DELETE FROM orders", {})

    assert _statuses(dsn) == ["open", "closed"]


def test_a_failed_write_does_not_leave_rows_locked(dsn):
    dialect = MySqlDialect(allow_writes=True)
    with closing(dialect.connect(dsn, 5)) as conn:
        with pytest.raises(pymysql.err.IntegrityError):
            dialect.execute_named(conn, "INSERT INTO orders (id, total) VALUES (:id, :total)", {"id": 1, "total": 1})

        # The duplicate-key check share-locks row 1. Left in an open
        # transaction, that lock would make this update wait and time out.
        with closing(_raw(dsn)) as other, other.cursor() as cur:
            cur.execute("SET SESSION innodb_lock_wait_timeout = 1")
            cur.execute("UPDATE orders SET note = 'still writable' WHERE id = 1")


def test_stored_procedures_and_functions_are_read_from_the_catalog(dsn):
    with closing(_raw(dsn)) as conn, conn.cursor() as cur:
        cur.execute(
            "CREATE PROCEDURE apply_discount(IN p_order_id INT, INOUT p_note VARCHAR(50), "
            "OUT p_new_total DECIMAL(10, 2)) SELECT total INTO p_new_total FROM orders WHERE id = p_order_id"
        )
        cur.execute(
            "CREATE FUNCTION order_total(p_order_id INT) RETURNS DECIMAL(10, 2) READS SQL DATA "
            "RETURN (SELECT total FROM orders WHERE id = p_order_id)"
        )
        cur.execute("CREATE PROCEDURE ping() SELECT 1")
        # the same name in another database, whose parameter must not leak in
        other = f"{urlsplit(dsn).path.lstrip('/')}_other"
        cur.execute(f"CREATE DATABASE `{other}`")
        cur.execute(f"CREATE PROCEDURE `{other}`.ping(IN p_echo INT) SELECT p_echo")

    dialect = MySqlDialect()
    try:
        with closing(dialect.connect(dsn, 5)) as conn:
            procs = {p.name: p for p in dialect.introspect_stored_procedures(conn, None)}
    finally:
        _rows(dsn, f"DROP DATABASE `{other}`")

    assert sorted(procs) == ["apply_discount", "order_total", "ping"]
    assert procs["apply_discount"].kind == "procedure"
    assert [(p.name, p.sql_type, p.mode) for p in procs["apply_discount"].params] == [
        ("p_order_id", "int", "IN"),
        ("p_note", "varchar", "INOUT"),
        ("p_new_total", "decimal", "OUT"),
    ]
    assert procs["order_total"].kind == "function"
    assert [(p.name, p.mode) for p in procs["order_total"].params] == [("p_order_id", "IN")]
    assert procs["ping"].params == []

    contract = contract_from_stored_procedures("mysql", dsn)
    assert sorted(op.name for op in contract.operations) == ["apply_discount", "order_total", "ping"]


def _adapter(monkeypatch, dsn, **config) -> DbAdapter:
    monkeypatch.setenv("LEGACY_DB_DSN", dsn)
    settings = DbAdapterSettings.model_validate({"dialect": "mysql", "dsn_env": "LEGACY_DB_DSN", **config})
    return DbAdapter("db", settings)


@pytest.mark.asyncio
async def test_adapter_selects_through_the_mysql_dialect(monkeypatch, dsn):
    table = {"name": "orders", "columns": ["id", "status", "total", "ratio"], "filterable_columns": ["status"]}
    adapter = _adapter(monkeypatch, dsn, tables=[table])

    [tool] = adapter.discover_tools()
    assert tool.name == "db_select_orders"
    assert tool.input_schema["properties"]["status"] == {"type": "string"}
    assert tool.output_schema["items"]["properties"]["total"] == {"type": "number"}
    assert tool.output_schema["items"]["properties"]["ratio"] == {"type": "number"}

    rows = await adapter.invoke("db_select_orders", {"status": "open"})
    assert rows == [{"id": 1, "status": "open", "total": Decimal("10.50"), "ratio": None}]
    adapter.close()


@pytest.mark.asyncio
async def test_adapter_inserts_only_with_allow_write_operations(monkeypatch, dsn):
    table = {"name": "orders", "operations": ["select", "insert"], "columns": ["status", "total", "doubled"]}
    adapter = _adapter(monkeypatch, dsn, tables=[table], allow_write_operations=True)

    insert = next(t for t in adapter.discover_tools() if t.name == "db_insert_orders")
    assert insert.input_schema["required"] == ["total"]  # a default and a generated column

    assert await adapter.invoke("db_insert_orders", {"total": 5}) == {"inserted": True}
    adapter.close()
    assert _rows(dsn, "SELECT status, doubled FROM orders WHERE id = 3") == [("open", Decimal("10.00"))]


@pytest.mark.asyncio
async def test_a_write_in_a_query_not_marked_write_is_refused_by_the_server(monkeypatch, dsn):
    # Not marked `write: true`, so the adapter exposes it with writes off;
    # the read-only session is what stops it.
    query = {"name": "close_all", "sql": "UPDATE orders SET status = 'closed'"}
    adapter = _adapter(monkeypatch, dsn, queries=[query])
    adapter.discover_tools()

    with pytest.raises(AdapterError, match="READ ONLY"):
        await adapter.invoke("db_query_close_all", {})

    adapter.close()
    assert _statuses(dsn) == ["open", "closed"]


def test_init_db_dialect_mysql_writes_a_select_only_config(tmp_path, monkeypatch, dsn):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setenv("LEGACY_DB_DSN", dsn)
    out_path = tmp_path / "config.yaml"
    monkeypatch.setattr(
        sys,
        "argv",
        ["legacy2mcp", "init", "--db-dialect", "mysql", "--db-dsn-env", "LEGACY_DB_DSN",
         "--scan-only", "--no-html-report", "--out", str(out_path)],
    )

    cli.main()

    text = out_path.read_text(encoding="utf-8")
    assert urlsplit(dsn).netloc not in text  # nor the user, password or host
    config = load_config(str(out_path)).adapters[0].config
    assert config["dialect"] == "mysql"
    assert config["dsn_env"] == "LEGACY_DB_DSN"
    assert config["allow_write_operations"] is False
    assert config["tables"] == [
        {"name": "orders", "operations": ["select"], "columns": ["id", "status", "total", "note", "doubled", "ratio"]}
    ]
