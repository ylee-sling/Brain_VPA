# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""I/O drivers: sockets and threads that feed sans-IO protocol code.

Nothing here runs on the reflex or fast path. A driver owns its own thread and talks to the
runtime only through the single-writer mailboxes of the protocol object it drives, so the
fast tiers never wait on a socket.
"""
