#!/usr/bin/env python3
# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Launch Brain-VPA against PX4 SITL, or against the built-in fake PX4 with ``--fake``.

Same as the ``brain-vpa-sitl`` console script; see ``docs/PX4_SITL.md``::

    python scripts/run_px4_sitl.py --fake --engage --tiny --duration 10
    python scripts/run_px4_sitl.py --engage --duration 30 --waypoints "4,0,1.5,0"
"""

from __future__ import annotations

import sys

from brain_vpa.app.run_px4_sitl import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
