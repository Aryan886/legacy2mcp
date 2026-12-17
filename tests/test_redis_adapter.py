"""
Redis adapter tests. No Redis server and no `redis` package needed: the
adapter runs against `fakeredis`, which speaks the same protocol in memory.

The last test drives a real `Legacy2McpApp` (with `build_adapter` patched to
hand back this fake client) to prove a call is audit-logged end to end.
"""

from __future__ import annotations

import asyncio
import json

import fakeredis
import pytest
from pydantic import ValidationError

from legacy2mcp import server
from legacy2mcp.adapters.base import AdapterError, ToolDefinition
from legacy2mcp.adapters.redis_adapter import RedisAdapter
from legacy2mcp.config import (
    AdapterConfig,
    AuditConfig,
    Legacy2McpConfig,
    RedisAdapterSettings,
    RedisKeySettings,
    SecurityConfig,
    ServerConfig,
)
from legacy2mcp.server import Legacy2McpApp


def make_settings(**overrides) -> RedisAdapterSettings:
    base = {
        "url_env": "TEST_REDIS_URL",
        "keys": [
            {"name": "profile", "key_pattern": "user:{id}:profile", "type": "string"},
            {"name": "session", "key_pattern": "sess:{sid}", "type": "hash"},
            {"name": "recent", "key_pattern": "recent:{uid}", "type": "list", "max_items": 3},
            {"name": "tags", "key_pattern": "tags:{uid}", "type": "set", "max_items": 2},
        ],
    }
    base.update(overrides)
    return RedisAdapterSettings.model_validate(base)


def make_adapter(settings: RedisAdapterSettings | None = None, client=None) -> RedisAdapter:
    adapter = RedisAdapter(
        "kv", settings or make_settings(), client=client or fakeredis.FakeRedis()
    )
    # The server discovers tools at startup and only then can invoke them; tests
    # follow the same order so the tool index is built.
    adapter.discover_tools()
    return adapter


def by_name(adapter: RedisAdapter) -> dict[str, ToolDefinition]:
    return {tool.name: tool for tool in adapter.discover_tools()}


# -- discovery --------------------------------------------------------------


def test_discovers_read_only_tools_for_every_allowlisted_key():
    tools = by_name(make_adapter())
    assert set(tools) == {
        "kv_get_profile",
        "kv_ttl_profile",
        "kv_get_session",
        "kv_ttl_session",
        "kv_get_recent",
        "kv_ttl_recent",
        "kv_get_tags",
        "kv_ttl_tags",
    }


def test_placeholder_becomes_the_only_argument():
    schema = by_name(make_adapter())["kv_get_profile"].input_schema
    assert schema["properties"] == {
        "id": {
            "type": "string",
            "minLength": 1,
            "pattern": "^[A-Za-z0-9_.@-]+$",
            "description": "One key segment: letters, digits, '_', '.', '@' or '-' only.",
        }
    }
    assert schema["required"] == ["id"]
    assert schema["additionalProperties"] is False


def test_list_and_set_tools_take_a_bounded_limit():
    tools = by_name(make_adapter())
    assert tools["kv_get_recent"].input_schema["properties"]["limit"]["maximum"] == 3
    assert tools["kv_get_tags"].input_schema["properties"]["limit"]["maximum"] == 2
    assert "limit" not in tools["kv_get_profile"].input_schema["properties"]


def test_write_tools_are_absent_by_default():
    names = set(by_name(make_adapter()))
    assert not any(name.split("_")[1] in {"set", "delete"} for name in names)


def test_write_tools_need_both_the_adapter_flag_and_the_key_flag():
    settings = make_settings(
        allow_write_operations=True,
        keys=[
            {
                "name": "profile",
                "key_pattern": "user:{id}:profile",
                "type": "string",
                "writes": True,
            },
            {"name": "session", "key_pattern": "sess:{sid}", "type": "hash", "writes": False},
            {"name": "recent", "key_pattern": "recent:{uid}", "type": "list", "writes": True},
        ],
    )
    names = set(by_name(make_adapter(settings)))
    assert {"kv_set_profile", "kv_delete_profile", "kv_delete_recent"} <= names
    # The hash did not opt in, and a set tool is never offered for a list.
    assert "kv_delete_session" not in names
    assert "kv_set_recent" not in names


def test_settings_reject_wildcards_malformed_placeholders_and_collisions():
    with pytest.raises(ValidationError, match="wildcards are not allowed"):
        RedisKeySettings(name="all", key_pattern="user:*")
    with pytest.raises(ValidationError, match="malformed placeholder"):
        RedisKeySettings(name="bad", key_pattern="user:{id")

    for pattern in ("l:{limit}", "p:{value}", "s:{ttl_seconds}"):
        with pytest.raises(ValidationError, match="collide with generated tool arguments"):
            RedisKeySettings(name="x", key_pattern=pattern)

    with pytest.raises(ValidationError, match="same tool name"):
        RedisAdapterSettings(
            url_env="TEST_REDIS_URL",
            keys=[
                {"name": "user-profile", "key_pattern": "a:{id}"},
                {"name": "user_profile", "key_pattern": "b:{id}"},
            ],
        )


# -- reads ------------------------------------------------------------------


async def test_reads_a_string_and_reports_a_missing_key():
    client = fakeredis.FakeRedis()
    client.set("user:7:profile", "hello")
    adapter = make_adapter(client=client)

    found = await adapter.invoke("kv_get_profile", {"id": "7"})
    assert found == {"key": "user:7:profile", "found": True, "value": "hello", "truncated": False}
    assert (await adapter.invoke("kv_get_profile", {"id": "8"}))["found"] is False


async def test_a_placeholder_value_cannot_move_the_key_boundary():
    client = fakeredis.FakeRedis()
    client.set("user:1:admin:token:profile", "secret")
    adapter = make_adapter(client=client)

    for bad in ["", "1:admin:token", "1 admin", "1\nadmin", 7]:
        with pytest.raises(AdapterError, match="Invalid value for key placeholder 'id'"):
            await adapter.invoke("kv_get_profile", {"id": bad})
    with pytest.raises(AdapterError, match="Invalid value for key placeholder 'sid'"):
        await adapter.invoke("kv_get_session", {"sid": "abc:other"})

    # Values a real id uses still pass.
    client.set("user:user-1.a@b:profile", "ok")
    assert (await adapter.invoke("kv_get_profile", {"id": "user-1.a@b"}))["value"] == "ok"


async def test_string_cap_counts_utf8_bytes_not_characters():
    client = fakeredis.FakeRedis()
    client.set("user:7:profile", "é" * 10)  # 20 bytes
    adapter = make_adapter(make_settings(max_value_bytes=7), client=client)

    result = await adapter.invoke("kv_get_profile", {"id": "7"})
    assert result["truncated"] is True
    assert len(result["value"].encode("utf-8")) <= 7
    assert result["value"] == "é" * 3


async def test_reads_a_hash_as_fields():
    client = fakeredis.FakeRedis()
    client.hset("sess:abc", mapping={"user": "7", "role": "admin"})
    result = await make_adapter(client=client).invoke("kv_get_session", {"sid": "abc"})
    assert result["fields"] == {"role": "admin", "user": "7"}
    assert result["count"] == 2
    assert result["truncated"] is False


async def test_caps_each_hash_value_at_max_value_bytes():
    client = fakeredis.FakeRedis()
    client.hset(
        "sess:abc",
        mapping={"user": "7", "blob": "x" * 40, "utf": "é" * 10},
    )
    adapter = make_adapter(make_settings(max_value_bytes=8), client=client)

    result = await adapter.invoke("kv_get_session", {"sid": "abc"})
    assert result["truncated"] is True
    assert result["fields"]["blob"] == "x" * 8
    assert result["fields"]["user"] == "7"
    assert len(result["fields"]["utf"].encode("utf-8")) <= 8


async def test_caps_a_hash_to_the_keys_max_items():
    client = fakeredis.FakeRedis()
    client.hset("sess:abc", mapping={f"f{i}": str(i) for i in range(5)})
    settings = make_settings(
        keys=[{"name": "session", "key_pattern": "sess:{sid}", "type": "hash", "max_items": 2}]
    )
    result = await make_adapter(settings, client=client).invoke("kv_get_session", {"sid": "abc"})
    assert list(result["fields"]) == ["f0", "f1"]
    assert result["count"] == 5
    assert result["truncated"] is True


async def test_caps_a_list_and_flags_truncation():
    client = fakeredis.FakeRedis()
    client.rpush("recent:7", "a", "b", "c", "d", "e")
    result = await make_adapter(client=client).invoke("kv_get_recent", {"uid": "7"})
    assert result["items"] == ["a", "b", "c"]
    assert result["count"] == 3
    assert result["truncated"] is True


async def test_a_list_of_exactly_limit_items_is_not_flagged_truncated():
    client = fakeredis.FakeRedis()
    client.rpush("recent:7", "a", "b", "c")
    result = await make_adapter(client=client).invoke("kv_get_recent", {"uid": "7"})
    assert result["items"] == ["a", "b", "c"]
    assert result["truncated"] is False


async def test_caps_list_and_set_elements_at_max_value_bytes():
    client = fakeredis.FakeRedis()
    client.rpush("recent:7", "x" * 50)
    client.sadd("tags:7", "y" * 50)
    adapter = make_adapter(make_settings(max_value_bytes=6), client=client)

    recent = await adapter.invoke("kv_get_recent", {"uid": "7"})
    tags = await adapter.invoke("kv_get_tags", {"uid": "7"})
    assert recent["items"] == ["x" * 6]
    assert recent["truncated"] is True
    assert tags["values"] == ["y" * 6]
    assert tags["truncated"] is True


async def test_caps_a_set_and_counts_everything():
    client = fakeredis.FakeRedis()
    client.sadd("tags:7", "one", "two", "three")
    result = await make_adapter(client=client).invoke("kv_get_tags", {"uid": "7"})
    assert result["values"] == ["one", "three"]
    assert result["count"] == 3
    assert result["truncated"] is True


async def test_ttl_reports_expiry_and_missing_keys():
    client = fakeredis.FakeRedis()
    client.set("user:7:profile", "hello", ex=60)
    adapter = make_adapter(client=client)

    ttl = await adapter.invoke("kv_ttl_profile", {"id": "7"})
    assert ttl["exists"] is True
    assert 0 < ttl["ttl_seconds"] <= 60

    missing = await adapter.invoke("kv_ttl_profile", {"id": "8"})
    assert missing == {"key": "user:8:profile", "exists": False, "ttl_seconds": -2}


# -- writes -----------------------------------------------------------------


async def test_set_and_delete_only_exist_when_enabled():
    settings = make_settings(
        allow_write_operations=True,
        keys=[
            {
                "name": "profile",
                "key_pattern": "user:{id}:profile",
                "type": "string",
                "writes": True,
            },
            {"name": "recent", "key_pattern": "recent:{uid}", "type": "list", "writes": True},
        ],
    )
    client = fakeredis.FakeRedis()
    adapter = make_adapter(settings, client=client)
    client.rpush("recent:7", "a")

    assert (await adapter.invoke("kv_set_profile", {"id": "7", "value": "new"}))["written"] is True
    assert client.get("user:7:profile") == b"new"
    assert (await adapter.invoke("kv_delete_recent", {"uid": "7"}))["deleted"] is True
    assert client.exists("recent:7") == 0


# -- failure paths ----------------------------------------------------------


async def test_unknown_tool_and_missing_placeholder_raise_adapter_error():
    adapter = make_adapter()
    with pytest.raises(AdapterError, match="Unknown tool"):
        await adapter.invoke("kv_get_nope", {"id": "7"})
    with pytest.raises(AdapterError, match="Missing key placeholder"):
        await adapter.invoke("kv_get_profile", {})


async def test_backend_failure_surfaces_as_adapter_error_not_a_stack_trace():
    class ExplodingClient:
        def get(self, key):
            raise RuntimeError("connection reset")

        def close(self):
            pass

    with pytest.raises(AdapterError) as caught:
        await make_adapter(client=ExplodingClient()).invoke("kv_get_profile", {"id": "7"})
    assert "Redis error on tool 'kv_get_profile'" in str(caught.value)
    assert "RuntimeError" in str(caught.value)


async def test_missing_url_env_is_reported_without_echoing_a_url(monkeypatch):
    monkeypatch.delenv("TEST_REDIS_URL", raising=False)
    adapter = RedisAdapter("kv", make_settings())
    # Listing still works: no connection is made during discovery.
    assert "kv_get_profile" in by_name(adapter)
    with pytest.raises(AdapterError, match="TEST_REDIS_URL"):
        await adapter.invoke("kv_get_profile", {"id": "7"})


# -- end to end -------------------------------------------------------------


def test_build_adapter_builds_a_redis_adapter():
    config = AdapterConfig(id="kv", type="redis", config=make_settings().model_dump())
    adapter = server.build_adapter(config)
    assert isinstance(adapter, RedisAdapter)


def test_a_call_through_the_server_is_audit_logged(tmp_path, monkeypatch):
    client = fakeredis.FakeRedis()
    client.set("user:7:profile", "hello")
    settings = make_settings()

    monkeypatch.setattr(
        server,
        "build_adapter",
        lambda adapter_config: RedisAdapter(
            adapter_config.id, adapter_config.redis_settings(), client=client
        ),
    )
    config = Legacy2McpConfig(
        server=ServerConfig(name="test"),
        adapters=[AdapterConfig(id="kv", type="redis", config=settings.model_dump())],
        security=SecurityConfig(audit=AuditConfig(enabled=True, path=str(tmp_path / "audit.log"))),
    )
    app = Legacy2McpApp(config)
    try:
        result = asyncio.run(app._dispatch("kv_get_profile", {"id": "7"}))
        assert "hello" in result[0].text
        events = [
            json.loads(line)["event"] for line in app.audit.path.read_text().strip().splitlines()
        ]
        assert "tool_call_start" in events
        assert "tool_call_success" in events
    finally:
        app.close()
