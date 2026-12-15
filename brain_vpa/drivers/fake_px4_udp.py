# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The fake PX4 vehicle behind a UDP socket, for dry runs and integration tests.

It behaves like PX4 SITL's onboard MAVLink instance: it sends from its own port to the
companion's port (14540 in SITL). Without a fixed companion address it waits for the first
datagram and then answers its sender (the companion connects with ``udpout``). The vehicle
advances in real time on the server thread.
"""

from __future__ import annotations

import select
import socket
import threading
from collections.abc import Callable

from ..embodiments.px4.fake import FakePx4Vehicle

__all__ = ["FakePx4UdpServer"]


class FakePx4UdpServer:
    """Runs a :class:`FakePx4Vehicle` on a UDP socket.

    Args:
        vehicle: the fake vehicle; only the server thread calls it after :meth:`start`
            (its test hooks may still be set from another thread).
        companion: address the telemetry is sent to; ``None`` learns it from the most
            recent datagram received.
        clock_us: monotonic clock [us].
        bind: local address.
        step_period_us: physics and I/O period [us].
    """

    def __init__(
        self,
        vehicle: FakePx4Vehicle,
        companion: tuple[str, int] | None,
        clock_us: Callable[[], int],
        *,
        bind: tuple[str, int] = ("127.0.0.1", 0),
        step_period_us: int = 1_000,
    ) -> None:
        self.vehicle = vehicle
        self._companion = companion
        self._learn = companion is None
        self._clock = clock_us
        self._bind = bind
        self._timeout_s = step_period_us / 1e6
        self._socket: socket.socket | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="fake-px4", daemon=True)
        #: Fault injection: drop what the vehicle sends (downlink) or receives (uplink).
        self.drop_downlink = False
        self.drop_uplink = False
        self.errors: list[str] = []

    @property
    def local_address(self) -> tuple[str, int]:
        if self._socket is None:
            raise RuntimeError("the server has not been started")
        host, port = self._socket.getsockname()[:2]
        return str(host), int(port)

    def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(self._bind)
        sock.setblocking(False)
        self._socket = sock
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        if self._socket is not None:
            self._socket.close()

    def _run(self) -> None:
        sock = self._socket
        assert sock is not None
        vehicle = self.vehicle
        try:
            while not self._stop.is_set():
                readable, _, _ = select.select([sock], [], [], self._timeout_s)
                if readable:
                    while True:
                        try:
                            data, address = sock.recvfrom(65_535)
                        except (BlockingIOError, OSError):
                            break
                        if self.drop_uplink:
                            continue
                        if self._learn:
                            self._companion = (str(address[0]), int(address[1]))
                        vehicle.receive(data, self._clock())
                packets = vehicle.step(self._clock())
                companion = self._companion
                if self.drop_downlink or companion is None:
                    continue
                for packet in packets:
                    try:
                        sock.sendto(packet, companion)
                    except OSError as exc:
                        self.errors.append(f"send: {exc}")
        except Exception as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")
            self._stop.set()
