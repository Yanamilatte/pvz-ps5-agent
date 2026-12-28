"""Transport layer for the ``pvz-bridge`` IPC protocol (v1)."""

from .mock_bridge import HistoryEntry, MockBridge
from .shm_reader import (
    DEFAULT_SHM_PATH,
    ENV_SHM_PATH,
    FLAG_PAUSED_OR_STALE,
    FLAG_STREAM_CONNECTED,
    Frame,
    ShmError,
    ShmFormatError,
    ShmReadError,
    ShmReader,
    default_shm_path,
)
from .tcp_client import (
    BUTTON_VALUES,
    BridgeCommandError,
    BridgeConnectionError,
    BridgeProtocolError,
    DualSenseButton,
    TcpClient,
    TransportError,
    normalize_buttons,
)

__all__ = [
    "BUTTON_VALUES",
    "BridgeCommandError",
    "BridgeConnectionError",
    "BridgeProtocolError",
    "DEFAULT_SHM_PATH",
    "DualSenseButton",
    "ENV_SHM_PATH",
    "FLAG_PAUSED_OR_STALE",
    "FLAG_STREAM_CONNECTED",
    "Frame",
    "HistoryEntry",
    "MockBridge",
    "ShmError",
    "ShmFormatError",
    "ShmReadError",
    "ShmReader",
    "TcpClient",
    "TransportError",
    "default_shm_path",
    "normalize_buttons",
]
