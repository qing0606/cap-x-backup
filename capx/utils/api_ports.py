"""Optional per-process port override for CaP-X local API services."""

from __future__ import annotations

import os


def api_port_offset() -> int:
    """Return the optional offset for SAM3, GraspNet, and PyRoki ports."""
    raw = os.getenv("CAPX_API_PORT_OFFSET", "0")
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            "CAPX_API_PORT_OFFSET must be an integer, "
            f"got {raw!r}"
        ) from exc


def api_service_port(default_port: int) -> int:
    """Return a valid loopback port after applying ``CAPX_API_PORT_OFFSET``."""
    port = int(default_port) + api_port_offset()
    if not 1 <= port <= 65535:
        raise ValueError(
            f"CAPX_API_PORT_OFFSET produces invalid port {port} "
            f"from default port {default_port}"
        )
    return port


def api_service_url(default_port: int) -> str:
    """Return the loopback URL for one shifted local API service."""
    return f"http://127.0.0.1:{api_service_port(default_port)}"
