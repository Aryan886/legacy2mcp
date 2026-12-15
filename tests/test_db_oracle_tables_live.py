"""
Table tools against a real Oracle: the column lookup at startup has to run,
and a call has to reach the table that lookup read, whether the config
spells the table and schema in upper or lower case. Goes through the same
dispatch path an MCP tools/call takes.
Skipped unless oracledb is installed and LEGACY2MCP_TEST_ORACLE_DSN is an
ordinary (unquoted) user with CREATE SESSION, CREATE TABLE and tablespace
quota, which creates and drops scratch tables in its own schema, e.g.:

    pip install -e ".[dev,db-oracle]"
    LEGACY2MCP_TEST_ORACLE_DSN=scott/pw@localhost:1521/FREEPDB1 \
        pytest tests/test_db_oracle_tables_live.py
"""

from __future__ import annotations

import json
import os
import uuid

import pytest

from legacy2mcp.config import (
    AdapterConfig,
    AuditConfig,
    Legacy2McpConfig,
    SecurityConfig,
    ServerConfig,
)
from legacy2mcp.server import Legacy2McpApp

oracledb = pytest.importorskip("oracledb")

DSN_ENV = "LEGACY2MCP_TEST_ORACLE_DSN"
pytestmark = pytest.mark.skipif(not os.environ.get(DSN_ENV), reason=f"{DSN_ENV} is not set")


@pytest.fixture()
def table():
    """(owner, table) of a scratch table in the DSN user's own schema."""
    name = f"L2M_ORD_{uuid.uuid4().hex[:8].upper()}"
    conn = oracledb.connect(os.environ[DSN_ENV])
    cur = conn.cursor()
    try:
        cur.execute("SELECT USER FROM dual")
        owner = cur.fetchone()[0]
        cur.execute(f"CREATE TABLE {name} (ID NUMBER PRIMARY KEY, STATUS VARCHAR2(20) NOT NULL)")
        try:
            cur.execute(f"INSERT INTO {name} VALUES (1, 'open')")
            cur.execute(f"INSERT INTO {name} VALUES (2, 'closed')")
            conn.commit()
            yield owner, name
        finally:
            cur.execute(f"DROP TABLE {name} PURGE")
    finally:
        conn.close()


def _app(tmp_path, table_config):
    return Legacy2McpApp(
        Legacy2McpConfig(
            server=ServerConfig(name="oracle-tables-live"),
            adapters=[
                AdapterConfig(
                    id="legacy",
                    type="db",
                    config={
                        "dialect": "oracle",
                        "dsn_env": DSN_ENV,
                        "tables": [{**table_config, "filterable_columns": ["STATUS"]}],
                    },
                )
            ],
            security=SecurityConfig(audit=AuditConfig(enabled=True, path=str(tmp_path / "audit.log"))),
        )
    )


async def _select(app, arguments):
    [name] = [n for n in app._tools if n.startswith("legacy_select_")]
    [content] = await app._dispatch(name, arguments)
    return sorted(json.loads(content.text), key=lambda row: row["ID"])


@pytest.mark.parametrize(
    "spell",
    [
        lambda owner, name: {"name": name},
        lambda owner, name: {"name": name.lower()},
        lambda owner, name: {"name": name, "schema": owner},
        lambda owner, name: {"name": name.lower(), "schema": owner.lower()},
    ],
    ids=["own-schema", "own-schema-lower-case", "named-schema", "named-schema-lower-case"],
)
async def test_select_reaches_the_table_the_startup_lookup_read(tmp_path, table, spell):
    owner, name = table
    app = _app(tmp_path, spell(owner, name))
    try:
        assert await _select(app, {}) == [{"ID": 1, "STATUS": "open"}, {"ID": 2, "STATUS": "closed"}]
        assert await _select(app, {"STATUS": "closed"}) == [{"ID": 2, "STATUS": "closed"}]
    finally:
        app.close()


async def test_lower_case_name_does_not_reach_a_quoted_lower_case_twin(tmp_path, table):
    # Same name, two Oracle objects: L2M_ORD_x (what the startup lookup
    # reads) and a quoted lower-case "l2m_ord_x" beside it.
    _owner, name = table
    twin = f'"{name.lower()}"'
    conn = oracledb.connect(os.environ[DSN_ENV])
    cur = conn.cursor()
    try:
        cur.execute(f"CREATE TABLE {twin} (ID NUMBER PRIMARY KEY, STATUS VARCHAR2(20) NOT NULL)")
        try:
            cur.execute(f"INSERT INTO {twin} VALUES (9, 'twin')")
            conn.commit()
            app = _app(tmp_path, {"name": name.lower()})
            try:
                assert await _select(app, {}) == [{"ID": 1, "STATUS": "open"}, {"ID": 2, "STATUS": "closed"}]
            finally:
                app.close()
        finally:
            cur.execute(f"DROP TABLE {twin} PURGE")
    finally:
        conn.close()
