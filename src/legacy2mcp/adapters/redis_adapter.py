"""
Redis adapter: allowlisted keys, read-only by default.

Every key in `config:` becomes fixed tools for its declared type, and nothing
else is reachable:

  * `get_<name>` -- read-only. `string` uses GET, `hash` HGETALL, `list`
    LRANGE (capped), `set` SMEMBERS (capped).
  * `ttl_<name>` -- read-only. Returns the remaining expiry in seconds.
  * `set_<name>` / `delete_<name>` -- writes. They exist only when the
    adapter's `allow_write_operations` **and** that key's `writes` are true,
    and `set_` is only offered for `string` keys.

The model never supplies a key name. A key's `{placeholders}` become the only
arguments its tools accept, so `user:{id}:profile` can read `user:42:profile`
and nothing else. Each placeholder value is a single path segment: it must be
non-empty and match `[A-Za-z0-9_.@-]+`, so a colon cannot move the boundary.
Commands that would escape the allowlist (KEYS, SCAN, EVAL, CONFIG, FLUSH*) are
not implemented at all.

The `redis` client is imported lazily, inside `_client()`, so the core install
and `inspect`/tool listing work without it. Tests inject a fake client.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from legacy2mcp.adapters.base import AdapterError, BaseAdapter, ToolDefinition
from legacy2mcp.config import RedisAdapterSettings, RedisKeySettings, redis_tool_suffix

logger = logging.getLogger("legacy2mcp.redis")

_READ_OPERATIONS = {
    "string": "GET",
    "hash": "HGETALL",
    "list": "LRANGE",
    "set": "SMEMBERS",
}

# A placeholder fills exactly one path segment. Colons are the separator that
# gives a pattern its shape, so a value containing one would move the boundary
# (``user:{id}:profile`` with ``id = "1:admin:token"`` reaches
# ``user:1:admin:token:profile``), and whitespace or control characters make
# keys that are painful to audit. Everything else a normal id uses is allowed.
_PLACEHOLDER_VALUE_RE = re.compile(r"^[A-Za-z0-9_.@-]+$")
_PLACEHOLDER_VALUE_HELP = "letters, digits, '_', '.', '@' or '-' only"


def _text(value: Any) -> str:
    """Redis returns bytes; decode without ever raising on odd byte sequences."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _truncate_bytes(text: str, limit: int) -> tuple[str, bool]:
    """Cut ``text`` to at most ``limit`` UTF-8 bytes without splitting a
    codepoint. The character count is not the byte count: a page of emoji is
    far larger on the wire than ``len(text)`` suggests."""
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text, False
    return encoded[:limit].decode("utf-8", errors="ignore"), True


class RedisAdapter(BaseAdapter):
    adapter_type = "redis"

    def __init__(
        self,
        adapter_id: str,
        settings: RedisAdapterSettings,
        client: Any | None = None,
    ):
        super().__init__(adapter_id, settings.model_dump())
        self.settings = settings
        self._injected_client = client
        self._client_instance: Any | None = None
        # tool name -> (kind, key settings)
        self._tool_index: dict[str, tuple[str, RedisKeySettings]] = {}

    # -- connection ---------------------------------------------------------

    def _client(self) -> Any:
        """The lazily-built client. The URL is read from the environment on
        first use, so listing tools works without Redis credentials."""
        if self._injected_client is not None:
            return self._injected_client
        if self._client_instance is not None:
            return self._client_instance
        try:
            import redis
        except ImportError as exc:
            raise AdapterError(
                "The redis adapter needs the redis client: pip install 'legacy2mcp[redis]'"
            ) from exc
        try:
            url = self.settings.resolve_url()
        except ValueError as exc:
            raise AdapterError(str(exc)) from exc
        try:
            self._client_instance = redis.Redis.from_url(
                url,
                socket_timeout=self.settings.timeout_seconds,
                socket_connect_timeout=self.settings.timeout_seconds,
            )
        except Exception as exc:
            # Don't echo the URL: it may carry a password.
            raise AdapterError(
                f"The Redis URL in '{self.settings.url_env}' could not be parsed."
            ) from exc
        return self._client_instance

    # -- discovery ----------------------------------------------------------

    def _tool_name(self, action: str, key: RedisKeySettings) -> str:
        return f"{self.adapter_id}_{action}_{redis_tool_suffix(key.name)}"

    def _limit(self, key: RedisKeySettings) -> int:
        return min(key.max_items, self.settings.max_items)

    def discover_tools(self) -> list[ToolDefinition]:
        tools: list[ToolDefinition] = []
        for key in self.settings.keys:
            tools.append(self._get_tool(key))
            tools.append(self._ttl_tool(key))
            if self.settings.allow_write_operations and key.writes:
                if key.type == "string":
                    tools.append(self._set_tool(key))
                tools.append(self._delete_tool(key))
            elif key.writes:
                logger.info(
                    "Skipping write tools for key '%s' on adapter '%s': writes need "
                    "allow_write_operations: true.",
                    key.name,
                    self.adapter_id,
                )
        return tools

    def _key_arguments(self, key: RedisKeySettings) -> dict[str, Any]:
        properties = {
            name: {
                "type": "string",
                "minLength": 1,
                "pattern": "^[A-Za-z0-9_.@-]+$",
                "description": f"One key segment: {_PLACEHOLDER_VALUE_HELP}.",
            }
            for name in key.placeholders
        }
        return {
            "type": "object",
            "properties": properties,
            "required": list(key.placeholders),
            "additionalProperties": False,
        }

    def _metadata(self, key: RedisKeySettings, operation: str, write: bool) -> dict[str, Any]:
        return {
            "adapter_type": "redis",
            "adapter_id": self.adapter_id,
            "key_name": key.name,
            "key_pattern": key.key_pattern,
            "redis_operation": operation,
            "value_type": key.type,
            "write": write,
            "side_effect": "write" if write else "read",
        }

    def _get_tool(self, key: RedisKeySettings) -> ToolDefinition:
        name = self._tool_name("get", key)
        self._tool_index[name] = ("get", key)
        schema = self._key_arguments(key)
        if key.type in ("list", "set"):
            schema["properties"]["limit"] = {
                "type": "integer",
                "minimum": 1,
                "maximum": self._limit(key),
                "description": f"At most {self._limit(key)} item(s).",
            }
        return ToolDefinition(
            name=name,
            description=(
                f"Read the Redis {key.type} at '{key.key_pattern}' (adapter: {self.adapter_id}) "
                f"using {_READ_OPERATIONS[key.type]}. Read-only. {key.description}"
            ).strip(),
            input_schema=schema,
            output_schema={
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "found": {"type": "boolean"},
                    "truncated": {"type": "boolean"},
                },
            },
            metadata=self._metadata(key, "get", write=False),
        )

    def _ttl_tool(self, key: RedisKeySettings) -> ToolDefinition:
        name = self._tool_name("ttl", key)
        self._tool_index[name] = ("ttl", key)
        return ToolDefinition(
            name=name,
            description=(
                f"Return the remaining expiry of the Redis key at '{key.key_pattern}' in seconds "
                f"(adapter: {self.adapter_id}). Read-only."
            ),
            input_schema=self._key_arguments(key),
            output_schema={
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "exists": {"type": "boolean"},
                    "ttl_seconds": {"type": "integer"},
                },
            },
            metadata=self._metadata(key, "ttl", write=False),
        )

    def _set_tool(self, key: RedisKeySettings) -> ToolDefinition:
        name = self._tool_name("set", key)
        self._tool_index[name] = ("set", key)
        schema = self._key_arguments(key)
        schema["properties"]["value"] = {"type": "string"}
        schema["properties"]["ttl_seconds"] = {
            "type": "integer",
            "minimum": 1,
            "description": "Optional expiry for the new value.",
        }
        schema["required"] = [*schema["required"], "value"]
        return ToolDefinition(
            name=name,
            description=(
                f"Overwrite the Redis string at '{key.key_pattern}' (adapter: {self.adapter_id}). "
                f"This is a write. {key.description}"
            ).strip(),
            input_schema=schema,
            output_schema={
                "type": "object",
                "properties": {"key": {"type": "string"}, "written": {"type": "boolean"}},
            },
            metadata=self._metadata(key, "set", write=True),
        )

    def _delete_tool(self, key: RedisKeySettings) -> ToolDefinition:
        name = self._tool_name("delete", key)
        self._tool_index[name] = ("delete", key)
        return ToolDefinition(
            name=name,
            description=(
                f"Delete the Redis {key.type} at '{key.key_pattern}' (adapter: {self.adapter_id}). "
                f"This is a write. {key.description}"
            ).strip(),
            input_schema=self._key_arguments(key),
            output_schema={
                "type": "object",
                "properties": {"key": {"type": "string"}, "deleted": {"type": "boolean"}},
            },
            metadata=self._metadata(key, "delete", write=True),
        )

    # -- invocation ---------------------------------------------------------

    def _resolve_key(self, key: RedisKeySettings, arguments: dict[str, Any]) -> str:
        values: dict[str, str] = {}
        missing: list[str] = []
        for name in key.placeholders:
            value = arguments.get(name)
            if value is None:
                missing.append(name)
                continue
            # The schema advertises this, but an adapter can be invoked outside
            # a schema-validating client, so the boundary is enforced here too.
            if not isinstance(value, str) or not _PLACEHOLDER_VALUE_RE.fullmatch(value):
                raise AdapterError(
                    f"Invalid value for key placeholder '{name}' on '{key.name}': "
                    f"{_PLACEHOLDER_VALUE_HELP}."
                )
            values[name] = value
        if missing:
            raise AdapterError(
                f"Missing key placeholder(s) for '{key.name}': {', '.join(missing)}."
            )
        try:
            return key.key_pattern.format(**values)
        except (KeyError, IndexError, ValueError) as exc:
            raise AdapterError(
                f"Could not build the key for '{key.name}' from its pattern."
            ) from exc

    async def invoke(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if tool_name not in self._tool_index:
            raise AdapterError(f"Unknown tool '{tool_name}' for adapter '{self.adapter_id}'.")
        kind, key = self._tool_index[tool_name]
        try:
            return await asyncio.to_thread(self._invoke_sync, kind, key, arguments)
        except AdapterError:
            raise
        except Exception as exc:
            # redis-py raises RedisError subclasses; the class name is enough to
            # tell a wrong-type or connection failure from a bug in this adapter.
            raise AdapterError(
                f"Redis error on tool '{tool_name}': {type(exc).__name__}: {exc}"
            ) from exc

    def _invoke_sync(self, kind: str, key: RedisKeySettings, arguments: dict[str, Any]) -> Any:
        redis_key = self._resolve_key(key, arguments)
        client = self._client()
        if kind == "get":
            return self._read(key, redis_key, arguments, client)
        if kind == "ttl":
            ttl = int(client.ttl(redis_key))
            return {"key": redis_key, "exists": ttl != -2, "ttl_seconds": ttl}
        if kind == "set":
            value = arguments.get("value")
            if not isinstance(value, str):
                raise AdapterError("'value' must be a string.")
            ttl = arguments.get("ttl_seconds")
            written = client.set(redis_key, value, ex=ttl) if ttl else client.set(redis_key, value)
            return {"key": redis_key, "written": bool(written)}
        if kind == "delete":
            deleted = int(client.delete(redis_key))
            return {"key": redis_key, "deleted": deleted > 0}
        raise AdapterError(f"Unsupported Redis operation '{kind}'.")

    def _read(
        self,
        key: RedisKeySettings,
        redis_key: str,
        arguments: dict[str, Any],
        client: Any,
    ) -> dict[str, Any]:
        if key.type == "string":
            raw = client.get(redis_key)
            if raw is None:
                return {"key": redis_key, "found": False, "value": None, "truncated": False}
            text, cut = _truncate_bytes(_text(raw), self.settings.max_value_bytes)
            return {
                "key": redis_key,
                "found": True,
                "value": text,
                "truncated": cut,
            }

        if key.type == "hash":
            raw = client.hgetall(redis_key) or {}
            fields = {_text(name): _text(value) for name, value in raw.items()}
            limit = self._limit(key)
            names = sorted(fields)
            kept: dict[str, str] = {}
            cut_value = False
            for name in names[:limit]:
                kept[name], cut = _truncate_bytes(
                    fields[name], self.settings.max_value_bytes
                )
                cut_value = cut_value or cut
            return {
                "key": redis_key,
                "found": bool(fields),
                "fields": kept,
                "count": len(fields),
                "truncated": len(fields) > limit or cut_value,
            }

        limit = min(int(arguments.get("limit", self._limit(key))), self._limit(key))
        if key.type == "list":
            # Fetch one extra so an exact-length page is not reported as cut.
            raw_items = client.lrange(redis_key, 0, limit)
            items: list[str] = []
            cut_item = False
            for item in raw_items[:limit]:
                text, cut = _truncate_bytes(_text(item), self.settings.max_value_bytes)
                items.append(text)
                cut_item = cut_item or cut
            return {
                "key": redis_key,
                "found": bool(items),
                "items": items,
                "count": len(items),
                "truncated": len(raw_items) > limit or cut_item,
            }

        values = sorted(_text(item) for item in client.smembers(redis_key))
        kept: list[str] = []
        cut_item = False
        for item in values[:limit]:
            text, cut = _truncate_bytes(item, self.settings.max_value_bytes)
            kept.append(text)
            cut_item = cut_item or cut
        return {
            "key": redis_key,
            "found": bool(values),
            "values": kept,
            "count": len(values),
            "truncated": len(values) > limit or cut_item,
        }

    def close(self) -> None:
        client = self._injected_client or self._client_instance
        if client is None:
            return
        close = getattr(client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # pragma: no cover - best-effort cleanup
                pass
