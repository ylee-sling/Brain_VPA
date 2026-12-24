# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Brain-VPA: Gazebo worlds and camera frames (renderer 3, Milestone 14).

``textures`` and ``world`` generate a world from a scenario; ``camera`` turns Gazebo's RGB-D
frames into views and depth into world points; ``wire`` is the format between the camera
bridge process (``scripts/gz_bridge.py``) and the stack. ``wire`` imports the standard library
only, so that the bridge can load it under the Python of Gazebo's bindings.
"""
