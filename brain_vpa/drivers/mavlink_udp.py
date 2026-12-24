# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""UDP driver of the PX4 link: one I/O thread, one non-blocking socket.

The thread waits in ``select`` for at most ``poll_period_us``, hands every datagram to
:meth:`Px4Link.receive`, then calls :meth:`Px4Link.poll` and sends what it returns. The
runtime's commands therefore reach PX4 at most one poll period after the reflex tick wrote
them, and the reflex tick itself only stores a reference in a mailbox.

Connection strings follow pymavlink and MAVSDK:

* ``udpin:HOST:PORT`` (or ``udp:``): bind ``HOST:PORT`` and reply to the address of the most
  recent datagram. PX4 SITL's onboard link sends to UDP 14540, so ``udpin:0.0.0.0:14540``.
* ``udpout:HOST:PORT``: send to ``HOST:PORT`` from an ephemeral port.
"""

from __future__ import annotations

import select
import socket
import threading
from collections.abc import Callable
from dataclasses import dataclass

from ..contracts.timing import DurationHistogram, HistogramSnapshot
from ..embodiments.px4.link import Px4Link

__all__ = ["MavlinkUdpDriver", "UdpEndpoint", "parse_connection"]

_MAX_DATAGRAM = 65_535
_MAX_BATCH = 64


@dataclass(frozen=True, slots=True)
class UdpEndpoint:
    mode: str  #: ``"udpin"`` or ``"udpout"``
    host: str
    port: int


def parse_connection(text: str) -> UdpEndpoint:
    """Parse ``udpin:HOST:PORT``, ``udp:HOST:PORT`` or ``udpout:HOST:PORT``."""
    scheme, _, rest = text.partition(":")
    host, _, port = rest.rpartition(":")
    mode = {"udp": "udpin", "udpin": "udpin", "udpout": "udpout"}.get(scheme)
    if mode is None or not host or not port.isdigit() or not 0 <= int(port) < 65_536:
        raise ValueError(f"expected udpin:HOST:PORT or udpout:HOST:PORT, got {text!r}")
    if mode == "udpout" and int(port) == 0:
        raise ValueError("udpout needs a destination port")
    return UdpEndpoint(mode, host, int(port))


class MavlinkUdpDriver:
    """Runs a :class:`Px4Link` on a UDP socket in its own thread.

    Args:
        link: the link; after :meth:`start` only the I/O thread calls it.
        connection: ``udpin:HOST:PORT`` or ``udpout:HOST:PORT``.
        clock_us: the stack's monotonic clock [us].
        poll_period_us: longest wait for a datagram before the link is polled [us].
        on_start: called by the I/O thread before its loop (Milestone 14, phase D: to place the
            thread on a CPU); an exception there ends the thread like a failed link.
    """

    def __init__(
        self,
        link: Px4Link,
        connection: str,
        clock_us: Callable[[], int],
        *,
        poll_period_us: int = 1_000,
        name: str = "px4-mavlink",
        on_start: Callable[[], None] | None = None,
    ) -> None:
        if poll_period_us <= 0:
            raise ValueError("poll_period_us must be positive")
        self._link = link
        self._endpoint = parse_connection(connection)
        self._clock = clock_us
        self._timeout_s = poll_period_us / 1e6
        self._on_start = on_start
        self._socket: socket.socket | None = None
        self._peer: tuple[str, int] | None = None
        if self._endpoint.mode == "udpout":
            self._peer = (self._endpoint.host, self._endpoint.port)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.datagrams_in = 0
        self.datagrams_out = 0
        self.datagrams_dropped = 0
        self.send_errors = 0
        # Bring-up test hook: datagrams received before this time are discarded [us]. One
        # writer (the operator's thread); the I/O thread reads it.
        self._drop_until_us = -1
        self.errors: list[str] = []
        #: Written by the I/O thread only: time between two wake-ups, and the work of one
        #: wake-up (receive, poll, send).
        self.loop_period = DurationHistogram("io.loop_period_us")
        self.work = DurationHistogram("io.work_us")

    @property
    def local_address(self) -> tuple[str, int]:
        if self._socket is None:
            raise RuntimeError("the driver has not been started")
        host, port = self._socket.getsockname()[:2]
        return str(host), int(port)

    @property
    def peer(self) -> tuple[str, int] | None:
        return self._peer

    def timing(self) -> dict[str, HistogramSnapshot]:
        """Snapshots of the I/O thread's histograms (any thread)."""
        return {h.name: h.snapshot() for h in (self.loop_period, self.work)}

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    def drop_received(self, until_us: int) -> None:
        """Discard every datagram received before ``until_us``: PX4's telemetry and answers
        stop reaching the link while it keeps sending (the telemetry-loss test)."""
        self._drop_until_us = int(until_us)

    def start(self) -> None:
        """Open the socket and start the I/O thread (once)."""
        if self._socket is not None:
            raise RuntimeError("the driver has already been started")
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            if self._endpoint.mode == "udpin":
                sock.bind((self._endpoint.host, self._endpoint.port))
            else:
                sock.bind(("0.0.0.0", 0))
            sock.setblocking(False)
        except OSError:
            sock.close()
            raise
        self._socket = sock
        self._link.release_writers()
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        """Stop the I/O thread and close the socket."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        if self._socket is not None:
            self._socket.close()

    def __enter__(self) -> MavlinkUdpDriver:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def _run(self) -> None:
        sock = self._socket
        assert sock is not None
        link, clock = self._link, self._clock
        last: int | None = None
        try:
            if self._on_start is not None:
                self._on_start()
            while not self._stop.is_set():
                readable, _, _ = select.select([sock], [], [], self._timeout_s)
                start = clock()
                if last is not None:
                    self.loop_period.record(start - last)
                last = start
                if readable:
                    for _ in range(_MAX_BATCH):
                        try:
                            data, address = sock.recvfrom(_MAX_DATAGRAM)
                        except BlockingIOError:
                            break
                        except OSError as exc:  # e.g. an ICMP error reported on the socket
                            self.errors.append(f"receive: {exc}")
                            break
                        self.datagrams_in += 1
                        if self._endpoint.mode == "udpin":
                            self._peer = (str(address[0]), int(address[1]))
                        now = clock()
                        if now < self._drop_until_us:
                            self.datagrams_dropped += 1
                            continue
                        link.receive(data, now)
                packets = link.poll(clock())
                peer = self._peer
                if peer is not None:  # udpin before the first datagram: nowhere to send yet
                    for packet in packets:
                        try:
                            sock.sendto(packet, peer)
                            self.datagrams_out += 1
                        except OSError:
                            self.send_errors += 1
                self.work.record(clock() - start)
        except Exception as exc:  # the link failed: record it; PX4's own failsafe takes over
            self.errors.append(f"{type(exc).__name__}: {exc}")
            self._stop.set()
