"""A small gRPC service for the gRPC adapter tests, built from Python
descriptors (no .proto files, no grpcio-tools).

`write_descriptor_set()` writes the FileDescriptorSet the adapter loads,
the way `protoc --descriptor_set_out --include_imports` would. The server
side builds its own message classes from a separate pool, so the adapter
never shares types with it -- exactly as against a real backend.
"""

from __future__ import annotations

import threading
from concurrent import futures
from pathlib import Path
from typing import Any

import grpc
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

PACKAGE = "bank"
SERVICE = "bank.AccountService"

_F = descriptor_pb2.FieldDescriptorProto


def _field(message: Any, name: str, number: int, field_type: int, **extra: Any) -> None:
    message.field.add(name=name, number=number, type=field_type, label=_F.LABEL_OPTIONAL, **extra)


def file_descriptor() -> descriptor_pb2.FileDescriptorProto:
    """bank.proto: scalar-only messages and one service."""
    f = descriptor_pb2.FileDescriptorProto(name="bank/bank.proto", package=PACKAGE, syntax="proto3")

    request = f.message_type.add(name="GetAccountRequest")
    _field(request, "account_id", 1, _F.TYPE_STRING)
    _field(request, "include_closed", 2, _F.TYPE_BOOL)

    account = f.message_type.add(name="Account")
    _field(account, "account_id", 1, _F.TYPE_STRING)
    _field(account, "owner", 2, _F.TYPE_STRING)
    _field(account, "balance_cents", 3, _F.TYPE_INT64)
    _field(account, "interest_rate", 4, _F.TYPE_DOUBLE)
    _field(account, "active", 5, _F.TYPE_BOOL)
    _field(account, "tag", 6, _F.TYPE_BYTES)

    service = f.service.add(name="AccountService")
    service.method.add(
        name="GetAccount", input_type=".bank.GetAccountRequest", output_type=".bank.Account"
    )
    service.method.add(
        name="TransferFunds", input_type=".bank.GetAccountRequest", output_type=".bank.Account"
    )
    service.method.add(
        name="GetAccountStream",
        input_type=".bank.GetAccountRequest",
        output_type=".bank.Account",
        server_streaming=True,
    )
    return f


def write_descriptor_set(path: Path) -> Path:
    descriptor_set = descriptor_pb2.FileDescriptorSet()
    descriptor_set.file.append(file_descriptor())
    path.write_bytes(descriptor_set.SerializeToString())
    return path


class AccountServer:
    """An in-process `grpc.server` on an ephemeral loopback port.

    `calls` counts backend invocations; set `fail_with` to a status code to
    make GetAccount abort with it (and `fail_details` as its details), or
    `malformed_response` to bytes the server sends instead of an Account.
    """

    def __init__(self) -> None:
        pool = descriptor_pool.DescriptorPool()
        pool.Add(file_descriptor())
        self._request_cls = message_factory.GetMessageClass(
            pool.FindMessageTypeByName("bank.GetAccountRequest")
        )
        self._account_cls = message_factory.GetMessageClass(
            pool.FindMessageTypeByName("bank.Account")
        )
        self.calls = 0
        self.last_request: Any = None
        self.fail_with: grpc.StatusCode | None = None
        self.fail_details = ""
        self.malformed_response: bytes | None = None
        self._lock = threading.Lock()
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        handler = grpc.method_handlers_generic_handler(
            SERVICE,
            {
                "GetAccount": grpc.unary_unary_rpc_method_handler(
                    self._get_account,
                    request_deserializer=self._request_cls.FromString,
                    response_serializer=self._serialize_account,
                )
            },
        )
        self._server.add_generic_rpc_handlers((handler,))
        self.port = self._server.add_insecure_port("127.0.0.1:0")
        self.target = f"127.0.0.1:{self.port}"

    def _serialize_account(self, account: Any) -> bytes:
        if self.malformed_response is not None:
            return self.malformed_response
        return account.SerializeToString()

    def _get_account(self, request: Any, context: grpc.ServicerContext) -> Any:
        with self._lock:
            self.calls += 1
            self.last_request = request
        if self.fail_with is not None:
            context.abort(self.fail_with, self.fail_details)
        return self._account_cls(
            account_id=request.account_id,
            owner="Ada",
            balance_cents=9007199254740993,  # past 2**53: survives only as a string
            interest_rate=0.25,
            active=not request.include_closed,
            tag=b"\x00\x01",
        )

    def __enter__(self) -> AccountServer:
        self._server.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.stop(grace=None).wait()
