"""Local TCP JSON-lines control client for ``pvz-bridge`` (v1).

Implements the control protocol from ``docs/IPC_PROTOCOL.md``:

* ``ping``
* ``set_state`` (sustained virtual controller state with TTL)
* ``pulse`` (atomic short button pulse)
* ``sweep_stick`` (timed left-stick deflection)
* ``release_all``
* ``emergency_close_game``

The client opens its connection lazily, reconnects automatically for later
requests, and never replays a request whose bytes may already have reached the
bridge (all control commands may have side effects).
"""

from __future__ import annotations

import json
import numbers
import os
import select
import socket
import threading
from enum import Enum
from typing import Any, Iterable, Optional, Union

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 1718
ENV_HOST = "PVZ_BRIDGE_HOST"
ENV_PORT = "PVZ_BRIDGE_PORT"
DEFAULT_TIMEOUT = 3.0

_MAX_RESPONSE_LINE = 1 << 20  # 1 MiB safety cap


class TransportError(RuntimeError):
    """Base error for the TCP transport."""


class BridgeConnectionError(TransportError, ConnectionError):
    """The TCP connection failed, timed out, or closed unexpectedly."""


class BridgeProtocolError(TransportError):
    """The bridge sent a malformed or out-of-sequence response."""


class BridgeCommandError(TransportError):
    """The bridge answered ``ok: false`` for a command."""

    def __init__(self, message: str, response: Optional[dict[str, Any]] = None):
        super().__init__(message)
        self.response = response


class DualSenseButton(str, Enum):
    """DualSense button names accepted by the ``pvz-bridge`` JSON protocol."""

    CROSS = "cross"
    CIRCLE = "circle"
    SQUARE = "square"
    TRIANGLE = "triangle"
    DPAD_UP = "dpad_up"
    DPAD_DOWN = "dpad_down"
    DPAD_LEFT = "dpad_left"
    DPAD_RIGHT = "dpad_right"
    L1 = "l1"
    R1 = "r1"
    L3 = "l3"
    R3 = "r3"
    OPTIONS = "options"
    SHARE = "share"
    PS = "ps"
    TOUCHPAD = "touchpad"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


BUTTON_VALUES: frozenset[str] = frozenset(button.value for button in DualSenseButton)

ButtonLike = Union[DualSenseButton, str]


def normalize_buttons(buttons: Optional[Iterable[ButtonLike]]) -> list[str]:
    """Validate and normalize button names into protocol strings."""

    if buttons is None:
        return []
    if isinstance(buttons, (str, DualSenseButton)):
        buttons = [buttons]

    result: list[str] = []
    seen: set[str] = set()
    for button in buttons:
        if isinstance(button, DualSenseButton):
            value = button.value
        elif isinstance(button, str):
            value = button.strip()
            if value not in BUTTON_VALUES:
                lowered = value.lower()
                if lowered in BUTTON_VALUES:
                    value = lowered
                else:
                    raise ValueError(
                        f"unknown DualSense button {button!r}; "
                        f"valid buttons: {sorted(BUTTON_VALUES)}"
                    )
        else:
            raise ValueError(
                f"button must be a DualSenseButton or str, got {type(button).__name__}"
            )
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _check_int(name: str, value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    value = int(value)
    if value < minimum or value > maximum:
        raise ValueError(
            f"{name} must be in range [{minimum}, {maximum}], got {value}"
        )
    return value


class TcpClient:
    """JSON-lines client for the local ``pvz-bridge`` control socket.

    ``host``/``port`` default to ``$PVZ_BRIDGE_HOST`` / ``$PVZ_BRIDGE_PORT`` or
    ``127.0.0.1:1718``.  A connection is established lazily on the first
    command.  Each thread gets its own socket, so a watchdog thread can send
    ``emergency_close_game`` while another thread is blocked inside ``pulse``.
    """

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        timeout: Optional[float] = DEFAULT_TIMEOUT,
    ) -> None:
        self.host = host if host is not None else (os.environ.get(ENV_HOST) or DEFAULT_HOST)
        if port is None:
            env_port = os.environ.get(ENV_PORT)
            port = int(env_port) if env_port else DEFAULT_PORT
        self.port = int(port)
        self.timeout = DEFAULT_TIMEOUT if timeout is None else float(timeout)

        self._local = threading.local()
        self._sockets: set[socket.socket] = set()
        self._sockets_lock = threading.Lock()
        self._id_lock = threading.Lock()
        self._next_id = 1
        self._close_lock = threading.Lock()
        self._closed = False

    # ------------------------------------------------------------------ #
    # Connection management
    # ------------------------------------------------------------------ #
    def __enter__(self) -> "TcpClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def _allocate_id(self) -> int:
        with self._id_lock:
            request_id = self._next_id
            self._next_id += 1
            return request_id

    @staticmethod
    def _is_alive(sock: socket.socket) -> bool:
        """Check whether an idle socket is still usable without consuming data."""

        try:
            if sock.fileno() < 0:
                return False
            readable, _, _ = select.select([sock], [], [], 0)
            if not readable:
                return True
            # Readable on an idle request/response socket means either EOF
            # (peer closed) or unsolicited data.  EOF => stale connection.
            data = sock.recv(1, socket.MSG_PEEK)
            return data != b""
        except (BlockingIOError, InterruptedError):
            return True
        except (OSError, ValueError):
            return False

    def _drop_sock(self, sock: socket.socket) -> None:
        with self._sockets_lock:
            self._sockets.discard(sock)
        if getattr(self._local, "sock", None) is sock:
            self._local.sock = None
            self._local.buf = bytearray()
        try:
            sock.close()
        except OSError:
            pass

    def _connect(self) -> socket.socket:
        if self._closed:
            raise BridgeConnectionError("TcpClient is closed")
        try:
            sock = socket.create_connection(
                (self.host, self.port), timeout=self.timeout
            )
        except OSError as exc:
            raise BridgeConnectionError(
                f"failed to connect to pvz-bridge at {self.host}:{self.port}: {exc}"
            ) from exc

        if self._closed:
            try:
                sock.close()
            except OSError:
                pass
            raise BridgeConnectionError("TcpClient is closed")

        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        try:
            sock.settimeout(self.timeout)
        except OSError:
            pass

        self._local.sock = sock
        self._local.buf = bytearray()
        with self._sockets_lock:
            if self._closed:
                sock.close()
                raise BridgeConnectionError("TcpClient is closed")
            self._sockets.add(sock)
        return sock

    def _get_sock(self) -> socket.socket:
        if self._closed:
            raise BridgeConnectionError("TcpClient is closed")
        sock: Optional[socket.socket] = getattr(self._local, "sock", None)
        if sock is not None:
            if self._is_alive(sock):
                return sock
            self._drop_sock(sock)
        return self._connect()

    def _read_line(self, sock: socket.socket, cmd: str) -> bytes:
        buf: bytearray = getattr(self._local, "buf", None)
        if buf is None:
            buf = bytearray()
            self._local.buf = buf

        while True:
            newline = buf.find(b"\n")
            if newline >= 0:
                line = bytes(buf[:newline])
                del buf[: newline + 1]
                return line
            if len(buf) > _MAX_RESPONSE_LINE:
                raise BridgeProtocolError(
                    f"response line for {cmd!r} exceeds {_MAX_RESPONSE_LINE} bytes"
                )
            try:
                chunk = sock.recv(65536)
            except socket.timeout as exc:
                raise BridgeConnectionError(
                    f"timed out waiting for response to {cmd!r}"
                ) from exc
            except OSError as exc:
                raise BridgeConnectionError(
                    f"failed to read response to {cmd!r}: {exc}"
                ) from exc
            if not chunk:
                raise BridgeConnectionError(
                    f"bridge closed the connection before responding to {cmd!r}"
                )
            buf.extend(chunk)

    # ------------------------------------------------------------------ #
    # Request plumbing
    # ------------------------------------------------------------------ #
    def _request(
        self,
        cmd: str,
        fields: Optional[dict[str, Any]] = None,
        extra_timeout: float = 0.0,
        replay_safe: bool = False,
    ) -> dict[str, Any]:
        """Send one request and read one response.

        On any connection-level failure the socket is discarded and an error is
        raised.  A side-effect request is **never** replayed automatically; the
        next command call will reconnect automatically.

        ``replay_safe=True`` is used only for the read-only ``ping`` command:
        it may retry once on a fresh connection after a connection-level
        failure.  Side-effect commands always use the default ``False``.
        """

        attempts = 2 if replay_safe else 1
        for attempt in range(attempts):
            try:
                return self._request_once(cmd, fields, extra_timeout)
            except BridgeConnectionError:
                if attempt + 1 >= attempts:
                    raise
        raise AssertionError("unreachable")  # pragma: no cover

    def _request_once(
        self,
        cmd: str,
        fields: Optional[dict[str, Any]],
        extra_timeout: float,
    ) -> dict[str, Any]:
        sock = self._get_sock()
        request_id = self._allocate_id()
        payload: dict[str, Any] = {"id": request_id, "cmd": cmd}
        if fields:
            payload.update(fields)
        data = (
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"
        ).encode("utf-8")

        effective_timeout = max(0.001, self.timeout + max(0.0, extra_timeout))
        try:
            sock.settimeout(effective_timeout)
            sock.sendall(data)
            raw = self._read_line(sock, cmd)
        except BridgeProtocolError:
            self._drop_sock(sock)
            raise
        except BridgeConnectionError:
            self._drop_sock(sock)
            raise
        except OSError as exc:
            self._drop_sock(sock)
            raise BridgeConnectionError(
                f"failed to send {cmd!r} to pvz-bridge: {exc}"
            ) from exc
        finally:
            try:
                if sock.fileno() >= 0:
                    sock.settimeout(self.timeout)
            except OSError:
                pass

        try:
            response = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._drop_sock(sock)
            raise BridgeProtocolError(
                f"invalid JSON response to {cmd!r}: {raw[:200]!r}"
            ) from exc

        if not isinstance(response, dict):
            self._drop_sock(sock)
            raise BridgeProtocolError(
                f"response to {cmd!r} is not a JSON object: {response!r}"
            )
        if type(response.get("id")) is not int or response["id"] != request_id:
            self._drop_sock(sock)
            raise BridgeProtocolError(
                f"response id mismatch for {cmd!r}: sent {request_id}, "
                f"got {response['id']!r}"
            )
        if response.get("ok") is not True:
            error = response.get("error", f"bridge rejected {cmd!r}")
            raise BridgeCommandError(str(error), response=response)
        return response

    # ------------------------------------------------------------------ #
    # Protocol commands
    # ------------------------------------------------------------------ #
    def ping(self) -> dict[str, Any]:
        """Health check; returns the bridge's ping response."""

        return self._request("ping", replay_safe=True)

    def set_state(
        self,
        buttons: Iterable[ButtonLike] = (),
        left_x: int = 0,
        left_y: int = 0,
        right_x: int = 0,
        right_y: int = 0,
        l2: int = 0,
        r2: int = 0,
        ttl_ms: int = 500,
    ) -> dict[str, Any]:
        """Set the sustained virtual controller state with TTL auto-release."""

        fields = {
            "buttons": normalize_buttons(buttons),
            "left_x": _check_int("left_x", left_x, -32768, 32767),
            "left_y": _check_int("left_y", left_y, -32768, 32767),
            "right_x": _check_int("right_x", right_x, -32768, 32767),
            "right_y": _check_int("right_y", right_y, -32768, 32767),
            "l2": _check_int("l2", l2, 0, 255),
            "r2": _check_int("r2", r2, 0, 255),
            "ttl_ms": _check_int("ttl_ms", ttl_ms, 1, 5000),
        }
        return self._request("set_state", fields)

    def pulse(
        self,
        buttons: Iterable[ButtonLike],
        hold_ms: int = 35,
        after_ms: int = 45,
    ) -> dict[str, Any]:
        """Press ``buttons`` for ``hold_ms``, release, wait ``after_ms``."""

        normalized = normalize_buttons(buttons)
        if not normalized:
            raise ValueError("pulse requires buttons")
        hold = _check_int("hold_ms", hold_ms, 1, 5000)
        after = _check_int("after_ms", after_ms, 0, 5000)
        fields = {"buttons": normalized, "hold_ms": hold, "after_ms": after}
        extra_timeout = (hold + after) / 1000.0
        return self._request("pulse", fields, extra_timeout=extra_timeout)

    def sweep_stick(
        self,
        left_x: int,
        left_y: int,
        duration_ms: int = 120,
    ) -> dict[str, Any]:
        """Deflect the left stick for ``duration_ms`` then return it to center."""

        x = _check_int("left_x", left_x, -32768, 32767)
        y = _check_int("left_y", left_y, -32768, 32767)
        duration = _check_int("duration_ms", duration_ms, 1, 5000)
        fields = {"left_x": x, "left_y": y, "duration_ms": duration}
        return self._request(
            "sweep_stick", fields, extra_timeout=duration / 1000.0
        )

    def release_all(self) -> dict[str, Any]:
        """Immediately release all virtual buttons and center all axes."""

        return self._request("release_all")

    def emergency_close_game(self) -> dict[str, Any]:
        """Trigger the bridge's PS/Options close-game watchdog macro."""

        return self._request("emergency_close_game", extra_timeout=0.5)

    def close(self) -> None:
        """Close all sockets owned by this client (idempotent)."""

        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            with self._sockets_lock:
                sockets = list(self._sockets)
                self._sockets.clear()
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        self._local.sock = None
        self._local.buf = bytearray()


__all__ = [
    "BridgeCommandError",
    "BridgeConnectionError",
    "BridgeProtocolError",
    "BUTTON_VALUES",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_TIMEOUT",
    "DualSenseButton",
    "ENV_HOST",
    "ENV_PORT",
    "TcpClient",
    "TransportError",
    "normalize_buttons",
]
