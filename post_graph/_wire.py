"""Zero-I/O PostgreSQL v3 wire-byte observer for per-operation and per-connection metering.

Opt-in instrumentation over ``asyncpg`` transports and protocols. When disabled
(``on_wire_bytes=None`` and ``track_wire_bytes=False``), transports are never
wrapped and read/write paths incur zero overhead.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import time
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Optional, Tuple

logger = logging.getLogger("post_graph")

# Callbacks run inline on the event loop; warn if one blocks past 10 ms.
_SLOW_CALLBACK_WARN_SECS: float = 0.010

_WIRE_OP_OVERRIDE: ContextVar[Optional[str]] = ContextVar("_post_graph_wire_op", default=None)
_WIRE_REALM_OVERRIDE: ContextVar[Optional[str]] = ContextVar("_post_graph_wire_realm", default=None)


@contextmanager
def override_wire_context(
    *, op: Optional[str] = None, realm: Optional[str] = None
) -> Iterator[None]:
    """Task-local override so delegating methods emit their own op/realm without double-counting."""
    op_tok = _WIRE_OP_OVERRIDE.set(op) if op is not None else None
    realm_tok = _WIRE_REALM_OVERRIDE.set(realm) if realm is not None else None
    try:
        yield
    finally:
        if op_tok is not None:
            _WIRE_OP_OVERRIDE.reset(op_tok)
        if realm_tok is not None:
            _WIRE_REALM_OVERRIDE.reset(realm_tok)


@dataclass(frozen=True, slots=True)
class WireBytesEvent:
    """Exact PostgreSQL v3 socket bytes observed for a single database operation."""

    realm: Optional[str]
    op: str
    tx_bytes: int
    rx_bytes: int
    rows: int


WireBytesCallback = Callable[[WireBytesEvent], None]


class _WireCounter:
    __slots__ = ("tx_bytes", "rx_bytes")

    def __init__(self) -> None:
        self.tx_bytes: int = 0
        self.rx_bytes: int = 0


_WIRE_COUNTERS: "weakref.WeakKeyDictionary[Any, _WireCounter]" = weakref.WeakKeyDictionary()


class _CountingProtocolProxy(asyncio.Protocol):
    """Thin asyncio.Protocol proxy that counts exact inbound wire bytes."""

    __slots__ = ("_proto", "_counter")

    def __init__(self, proto: Any, counter: _WireCounter) -> None:
        self._proto = proto
        self._counter = counter

    def data_received(self, data: bytes) -> None:
        self._counter.rx_bytes += len(data)
        self._proto.data_received(data)

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self._proto.connection_made(transport)

    def connection_lost(self, exc: Optional[Exception]) -> None:
        self._proto.connection_lost(exc)

    def eof_received(self) -> Optional[bool]:
        return self._proto.eof_received()

    def pause_writing(self) -> None:
        self._proto.pause_writing()

    def resume_writing(self) -> None:
        self._proto.resume_writing()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._proto, name)


class _CountingBufferedProtocolProxy(asyncio.BufferedProtocol):
    """BufferedProtocol variant for transports using get_buffer / buffer_updated."""

    __slots__ = ("_proto", "_counter")

    def __init__(self, proto: Any, counter: _WireCounter) -> None:
        self._proto = proto
        self._counter = counter

    def get_buffer(self, sizehint: int) -> Any:
        return self._proto.get_buffer(sizehint)

    def buffer_updated(self, nbytes: int) -> None:
        self._counter.rx_bytes += nbytes
        self._proto.buffer_updated(nbytes)

    def data_received(self, data: bytes) -> None:
        self._counter.rx_bytes += len(data)
        self._proto.data_received(data)

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self._proto.connection_made(transport)

    def connection_lost(self, exc: Optional[Exception]) -> None:
        self._proto.connection_lost(exc)

    def eof_received(self) -> Optional[bool]:
        return self._proto.eof_received()

    def pause_writing(self) -> None:
        self._proto.pause_writing()

    def resume_writing(self) -> None:
        self._proto.resume_writing()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._proto, name)


def _unwrap_raw_connection(conn: Any) -> Any:
    """Resolve the underlying ``asyncpg.Connection`` from a proxy, pool proxy, or SQLAlchemy connection.

    Unwraps wrapper attributes (e.g. ``PoolConnectionProxy._con``) *before*
    checking ``_transport`` / ``_protocol``, because ``PoolConnectionProxy``
    delegates ``__getattr__`` to its inner connection and does not support
    weak references.
    """
    cur = conn
    for _ in range(8):
        if cur is None:
            return None
        nxt = None
        for attr in (
            "_con",
            "_conn",
            "driver_connection",
            "_dbapi_connection",
            "_proxied",
            "connection",
        ):
            try:
                candidate = getattr(cur, attr, None)
            except Exception:
                candidate = None
            if candidate is not None and candidate is not cur:
                nxt = candidate
                break
        if nxt is not None:
            cur = nxt
            continue
        if hasattr(cur, "_transport") and hasattr(cur, "_protocol"):
            return cur
        return None
    return cur if (cur is not None and hasattr(cur, "_transport") and hasattr(cur, "_protocol")) else None


def instrument_connection(conn: Any) -> Any:
    """Idempotently attach zero-I/O PGv3 wire-byte counters to an asyncpg connection.

    Safe to call on an ``asyncpg.Connection``, ``PoolConnectionProxy``,
    ``SQLAlchemy AsyncConnection``, or thin connection proxy. Returns ``conn``
    unchanged.
    """
    raw = _unwrap_raw_connection(conn)
    if raw is None:
        return conn
    if raw in _WIRE_COUNTERS:
        return conn

    transport = getattr(raw, "_transport", None)
    proto = getattr(raw, "_protocol", None)
    if transport is None or proto is None:
        return conn

    counter = _WireCounter()

    # Wrap outbound write / writelines on the asyncio transport.
    orig_write = getattr(transport, "write", None)
    orig_writelines = getattr(transport, "writelines", None)
    if callable(orig_write):
        def _counted_write(data: Any) -> None:
            counter.tx_bytes += len(data)
            orig_write(data)

        try:
            transport.write = _counted_write
        except (AttributeError, TypeError):
            logger.debug("Transport %s does not permit patching write()", type(transport).__name__)

    if callable(orig_writelines):
        def _counted_writelines(list_of_data: Iterable[Any]) -> None:
            chunks = list(list_of_data)
            for chunk in chunks:
                counter.tx_bytes += len(chunk)
            orig_writelines(chunks)

        try:
            transport.writelines = _counted_writelines
        except (AttributeError, TypeError):
            logger.debug(
                "Transport %s does not permit patching writelines()", type(transport).__name__
            )

    # Wrap inbound data_received (or buffer_updated) on the transport's protocol.
    set_protocol = getattr(transport, "set_protocol", None)
    if callable(set_protocol):
        proxy: Any = (
            _CountingBufferedProtocolProxy(proto, counter)
            if isinstance(proto, asyncio.BufferedProtocol)
            else _CountingProtocolProxy(proto, counter)
        )
        try:
            set_protocol(proxy)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not install protocol wire counter proxy: %s", exc)

    _WIRE_COUNTERS[raw] = counter
    return conn


def connection_wire_bytes(conn: Any) -> Tuple[int, int]:
    """Return monotonic ``(tx_bytes, rx_bytes)`` counters for an instrumented connection.

    Returns ``(0, 0)`` if the connection was not created or instrumented with
    wire-byte tracking enabled.
    """
    raw = _unwrap_raw_connection(conn)
    if raw is None:
        return (0, 0)
    counter = _WIRE_COUNTERS.get(raw)
    if counter is None:
        return (0, 0)
    return (counter.tx_bytes, counter.rx_bytes)


async def wire_bytes_connect(*args: Any, **kwargs: Any) -> Any:
    """``connect=`` factory for ``asyncpg.create_pool`` that enables wire-byte metering."""
    import asyncpg

    conn = await asyncpg.connect(*args, **kwargs)
    instrument_connection(conn)
    return conn


def row_count_of(result: Any) -> int:
    """Best-effort row count from a post-graph method return value."""
    if result is None or result is False:
        return 0
    if result is True:
        return 1
    if isinstance(result, int):
        return result if result > 0 else 0
    if isinstance(result, (list, tuple, set, dict)):
        return len(result)
    if isinstance(result, str):
        parts = result.rsplit(" ", 1)
        if parts and parts[-1].isdigit():
            return int(parts[-1])
        return 0
    return 1


def _is_async_callable(cb: Any) -> bool:
    fn = cb
    while isinstance(fn, functools.partial):
        fn = fn.func
    if inspect.iscoroutinefunction(fn):
        return True
    return inspect.iscoroutinefunction(type(fn).__call__)


def _callback_name(cb: Any) -> str:
    return getattr(cb, "__qualname__", None) or getattr(cb, "__name__", type(cb).__name__)


def validate_wire_bytes_callback(
    callback: Optional[WireBytesCallback],
    name: str = "on_wire_bytes",
) -> Optional[WireBytesCallback]:
    """Ensure *callback* is ``None`` or a synchronous, non-coroutine callable."""
    if callback is None:
        return None
    if not callable(callback):
        raise TypeError(
            f"{name} must be a synchronous callable or None, got {type(callback).__name__}"
        )
    if _is_async_callable(callback):
        raise TypeError(
            f"{name} must be a synchronous, non-blocking callable (not an async coroutine "
            f"function); accumulate in-memory (e.g. ContextVar or queue.put_nowait) and "
            f"flush asynchronously."
        )
    return callback


def emit_wire_bytes(
    callback: Optional[WireBytesCallback],
    *,
    realm: Optional[str],
    op: str,
    tx_bytes: int,
    rx_bytes: int,
    rows: int,
) -> None:
    """Invoke *callback* synchronously inside non-blocking and exception guards."""
    if callback is None:
        return
    eff_op = _WIRE_OP_OVERRIDE.get() or op
    eff_realm = _WIRE_REALM_OVERRIDE.get()
    if eff_realm is None:
        eff_realm = realm
    event = WireBytesEvent(
        realm=eff_realm,
        op=eff_op,
        tx_bytes=tx_bytes,
        rx_bytes=rx_bytes,
        rows=rows,
    )
    start = time.perf_counter()
    try:
        result = callback(event)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "on_wire_bytes callback raised for op=%s realm=%s (ignored): %s",
            eff_op,
            eff_realm,
            exc,
        )
        return
    elapsed = time.perf_counter() - start
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        logger.error(
            "on_wire_bytes callback %s returned an awaitable (%s) for op=%s; "
            "callbacks must be synchronous and non-blocking — event ignored.",
            _callback_name(callback),
            type(result).__name__,
            eff_op,
        )
        return
    if elapsed > _SLOW_CALLBACK_WARN_SECS:
        logger.warning(
            "on_wire_bytes callback %s blocked the event loop for %.2fms (>%.0fms threshold) "
            "on op=%s; callbacks must be non-blocking (accumulate in-memory or use "
            "queue.put_nowait).",
            _callback_name(callback),
            elapsed * 1000.0,
            _SLOW_CALLBACK_WARN_SECS * 1000.0,
            eff_op,
        )
