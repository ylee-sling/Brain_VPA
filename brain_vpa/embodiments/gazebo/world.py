# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Gazebo worlds from scenarios (renderer 3, Milestone 14).

:func:`write_world` turns a :class:`GazeboScene` (a scenario's cylinders and start pose, and its
texture seed) into a directory that ``scripts/sitl_sim.sh`` starts::

    world.sdf      PX4's world file: physics, gravity, magnetic field, atmosphere, spherical
                   coordinates and the ground plane's collision stay PX4's (its grey visual goes),
                   systems come from PX4's server configuration as for its own worlds
    world.env      what sitl_sim.sh needs: the world's and the vehicle's names
    world.json     the scene, the camera, the topics and the files' digests
    models/
      brain_vpa_scenery/   the ground's look, the cylinders, the skyline, the sky overhead and
                           the sun (static); a mission swaps it while the vehicle stands on
                           PX4's ground plane
      brain_vpa_x500_base/ PX4's x500_base with the RGB-D sensor and the compass mounting yaw
      brain_vpa_x500/      PX4's x500 (motor plugins) on brain_vpa_x500_base
      brain_vpa_probe/     a static RGB-D camera that renders on request (oracle views)

``world.sdf`` names the models as ``model://`` resources, and the models name their own files
by relative paths, so a directory is a pure function of the scene and of PX4's files: the same
inputs give the same bytes in any process and in any place. sitl_sim.sh puts ``models/`` first
on Gazebo's resource path; the x500's meshes stay PX4's (``model://x500_base``).

**Everything that differs between worlds is in the scenery model** (Milestone 14, phase C), so
that a scenery swapped into a running simulator looks as the world does when started fresh:
Gazebo keeps a texture it has loaded under its file name and shows it again for another file of
that name (seen in phase C: a swapped world kept the first world's ground, cylinders and
skyline), so every texture carries the seed in its name; the sun is a light of the scenery
(PX4's sun, with the world's azimuth), and a disc of the zenith's colour closes the skyline ring
overhead, where the world's background colour would stay the first world's. The meshes are the
same for every world.

Frames are ENU (x east, y north, z up), as in the stack and in Gazebo. The vehicle starts with its
model origin on the ground at the scenario's start; PX4 binds to it by name
(``PX4_GZ_MODEL_NAME``) with the stock x500 airframe, so PX4 is not rebuilt.

**The RGB-D sensor** (D4) is fixed to ``base_link`` at its origin, the point whose position PX4
estimates, and looks along the body's x axis: a pinhole camera with ``hfov_rad`` across and
square pixels. Colour comes from a camera sensor (anti-aliased by Gazebo, 4 samples) and depth
from a depth-camera sensor (planar depth along the optical axis); both render at the same
simulation times. The near clip plane (0.4 m) hides the x500's own frame and propellers, all
within 0.373 m of ``base_link``. The probe camera has the same intrinsics and does not see the
vehicle (visibility mask).

**The compass** (Phase A): Gazebo's magnetometer simulates a declination of -2.5 degrees at PX4's
default coordinates, while PX4 corrects for +3.4 degrees from its own model, so PX4's heading is
off by a constant. Turning the magnetometer's mounting by ``magnetometer_yaw_rad`` about the
body's z axis cancels it; nothing else in the vehicle changes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..rendering import GAZEBO_RENDERER
from .textures import (
    GROUND_PERIOD_M,
    SKYLINE_HEIGHT_M,
    SKYLINE_RADIUS_M,
    SceneryTextures,
    encode_png,
    scenery_textures,
    to_uint8,
)

__all__ = [
    "MAGNETOMETER_YAW_RAD",
    "PROBE_MODEL",
    "SCENERY_MODEL",
    "TOPICS",
    "WORLD_FORMAT",
    "WORLD_NAME",
    "GazeboCamera",
    "GazeboScene",
    "WorldFiles",
    "ground_mesh",
    "patch_x500",
    "sky_mesh",
    "skyline_mesh",
    "texture_names",
    "write_world",
]

#: The world's name: PX4's default, so that PX4 and Phase A's tools find it unchanged.
WORLD_NAME = "default"
#: Names of the scenery and the probe camera in the world.
SCENERY_MODEL = "scenery"
PROBE_MODEL = "probe_camera"
#: Mounting yaw of the magnetometer about the body's z axis [rad]: cancels the difference between
#: Gazebo's simulated declination and PX4's at PX4's default coordinates (module docstring).
MAGNETOMETER_YAW_RAD = round(math.radians(5.9), 4)
#: Visibility bits: the x500's visuals carry VEHICLE_FLAGS; the probe camera sees SCENE_MASK only.
VEHICLE_FLAGS = 2
PROBE_MASK = 1
#: Emissive share of a lit texture's colour, and Gazebo's ambient light: a surface in shade keeps
#: about half its colour, as in renderer 2 (``0.55 + 0.45 * sunlit``).
FILL_LIGHT = 0.4
AMBIENT_LIGHT = 0.6
#: Elevation of the sun [rad]; its azimuth is the world's (renderer 2's sun).
SUN_ELEVATION_RAD = 0.9
#: Version of the world directory's layout (``world.json``'s ``format``): 2 since phase C (the
#: seed in every texture's name, the sun and the sky in the scenery).
WORLD_FORMAT = 2
#: Where the probe camera waits between requests (below the ground) [m].
PROBE_PARK = (0.0, 0.0, -20.0)
#: Gazebo topics of the cameras (Gazebo puts a leading slash in front).
TOPICS: Mapping[str, str] = {
    "rgb": "brain_vpa/camera/rgb/image",
    "depth": "brain_vpa/camera/depth/image",
    "probe_rgb": "brain_vpa/probe/rgb/image",
    "probe_depth": "brain_vpa/probe/depth/image",
    "probe_rgb_trigger": "brain_vpa/probe/rgb/trigger",
    "probe_depth_trigger": "brain_vpa/probe/depth/trigger",
}
_SKYLINE_SEGMENTS = 128
_GROUND_HALF_M = 64.0


def _num(value: float) -> str:
    """A number as SDF text: at most 6 decimals, no trailing zeros, no negative zero."""
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _vec(values: Iterable[float]) -> str:
    return " ".join(_num(v) for v in values)


@dataclass(frozen=True, slots=True, kw_only=True)
class GazeboCamera:
    """The vehicle's RGB-D sensor and the probe camera (D4).

    Attributes:
        width, height: image size [px] (the encoder's input).
        hfov_rad: horizontal field of view [rad]; pixels are square.
        rate_hz: frames per second of simulation time.
        near_m: near clip plane [m]; hides the vehicle's own parts.
        depth_far_m: depth range [m]; farther returns are ``+inf``.
        rgb_far_m: far clip plane of the colour image [m]; beyond the skyline ring.
    """

    width: int = 160
    height: int = 128
    hfov_rad: float = 1.5
    rate_hz: int = 50
    near_m: float = 0.4
    depth_far_m: float = 8.0
    rgb_far_m: float = 200.0

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0 or self.rate_hz <= 0:
            raise ValueError("camera width, height and rate must be positive")
        if not 0.0 < self.hfov_rad < math.pi:
            raise ValueError("hfov_rad must lie in (0, pi)")
        if not 0.0 < self.near_m < self.depth_far_m <= self.rgb_far_m:
            raise ValueError("need 0 < near_m < depth_far_m <= rgb_far_m")
        if self.rgb_far_m <= SKYLINE_RADIUS_M:
            raise ValueError("rgb_far_m must reach beyond the skyline ring")

    @property
    def focal_px(self) -> float:
        """Focal length in pixels, ``(width / 2) / tan(hfov / 2)`` (both axes)."""
        return (self.width / 2.0) / math.tan(self.hfov_rad / 2.0)

    def to_json(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "hfov_rad": self.hfov_rad,
            "rate_hz": self.rate_hz,
            "near_m": self.near_m,
            "depth_far_m": self.depth_far_m,
            "rgb_far_m": self.rgb_far_m,
            "focal_px": round(self.focal_px, 9),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class GazeboScene:
    """What a generated world contains.

    Attributes:
        seed: the scenario's seed, also its texture seed.
        obstacles_xy: cylinder centres in the world frame (ENU) [m].
        obstacle_radius_m, obstacle_height_m: cylinder size [m]; they stand on the ground.
        start_xy, start_yaw_rad: where the vehicle's model origin starts [m, rad].
        vehicle_name: the vehicle's model name, which PX4 binds to.
        camera: the RGB-D sensor.
        magnetometer_yaw_rad: the compass's mounting yaw (module docstring).
        shadows: the sun casts shadows.
    """

    seed: int
    obstacles_xy: tuple[tuple[float, float], ...]
    obstacle_radius_m: float = 0.3
    obstacle_height_m: float = 8.0
    start_xy: tuple[float, float] = (0.0, 0.0)
    start_yaw_rad: float = 0.0
    vehicle_name: str = "x500_0"
    camera: GazeboCamera = field(default_factory=GazeboCamera)
    magnetometer_yaw_rad: float = MAGNETOMETER_YAW_RAD
    shadows: bool = True

    def __post_init__(self) -> None:
        if self.obstacle_radius_m <= 0.0 or self.obstacle_height_m <= 0.0:
            raise ValueError("cylinders need a positive radius and height")
        reach = max((math.hypot(x, y) for x, y in self.obstacles_xy), default=0.0)
        if reach + self.obstacle_radius_m >= SKYLINE_RADIUS_M - 1.0:
            raise ValueError("cylinders must stand inside the skyline ring")
        if not self.vehicle_name or not self.vehicle_name.replace("_", "").isalnum():
            raise ValueError("vehicle_name must be letters, digits and underscores")

    def to_json(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "obstacles_xy": [[float(x), float(y)] for x, y in self.obstacles_xy],
            "obstacle_radius_m": self.obstacle_radius_m,
            "obstacle_height_m": self.obstacle_height_m,
            "start_xy": [float(v) for v in self.start_xy],
            "start_yaw_rad": float(self.start_yaw_rad),
            "vehicle_name": self.vehicle_name,
            "camera": self.camera.to_json(),
            "magnetometer_yaw_rad": self.magnetometer_yaw_rad,
            "shadows": self.shadows,
        }


@dataclass(frozen=True, slots=True)
class WorldFiles:
    """Paths of a written world."""

    directory: Path
    world: Path
    env: Path
    manifest: Path
    models: Path


# -- meshes ------------------------------------------------------------------------------------


def ground_mesh(half_m: float = _GROUND_HALF_M) -> str:
    """OBJ text of the ground: a square of side ``2 half_m`` at z = 0 whose texture coordinates
    repeat the ground texture every :data:`GROUND_PERIOD_M`, anchored at the origin."""
    corners = ((-half_m, -half_m), (half_m, -half_m), (half_m, half_m), (-half_m, half_m))
    lines = ["# Brain-VPA ground (Milestone 14)"]
    lines += [f"v {_num(x)} {_num(y)} 0" for x, y in corners]
    lines += [f"vt {_num(x / GROUND_PERIOD_M)} {_num(y / GROUND_PERIOD_M)}" for x, y in corners]
    lines += ["vn 0 0 1", "f 1/1/1 2/2/1 3/3/1", "f 1/1/1 3/3/1 4/4/1"]
    return "\n".join(lines) + "\n"


def skyline_mesh(
    radius_m: float = SKYLINE_RADIUS_M,
    height_m: float = SKYLINE_HEIGHT_M,
    segments: int = _SKYLINE_SEGMENTS,
) -> str:
    """OBJ text of the skyline ring: ``segments`` panels from z = 0 to ``height_m`` facing the
    centre; texture column ``s = azimuth / 2 pi`` (counter-clockwise from east), ``t = z /
    height_m``."""
    lines = ["# Brain-VPA skyline ring (Milestone 14)"]
    for k in range(segments + 1):
        angle = 2.0 * math.pi * k / segments
        x, y = radius_m * math.cos(angle), radius_m * math.sin(angle)
        lines += [f"v {_num(x)} {_num(y)} 0", f"v {_num(x)} {_num(y)} {_num(height_m)}"]
    for k in range(segments + 1):
        s = k / segments
        lines += [f"vt {_num(s)} 0", f"vt {_num(s)} 1"]
    for k in range(segments + 1):
        angle = 2.0 * math.pi * k / segments
        lines.append(f"vn {_num(-math.cos(angle))} {_num(-math.sin(angle))} 0")
    for k in range(segments):
        b0, t0, b1, t1 = 2 * k + 1, 2 * k + 2, 2 * k + 3, 2 * k + 4
        n0, n1 = k + 1, k + 2
        # Counter-clockwise seen from the centre.
        lines.append(f"f {b0}/{b0}/{n0} {t0}/{t0}/{n0} {t1}/{t1}/{n1}")
        lines.append(f"f {b0}/{b0}/{n0} {t1}/{t1}/{n1} {b1}/{b1}/{n1}")
    return "\n".join(lines) + "\n"


def sky_mesh(
    radius_m: float = SKYLINE_RADIUS_M,
    height_m: float = SKYLINE_HEIGHT_M,
    segments: int = _SKYLINE_SEGMENTS,
) -> str:
    """OBJ text of the sky overhead: a disc of ``radius_m`` at ``height_m`` facing down, which
    closes the skyline ring (one colour: every texture coordinate is the image's centre)."""
    lines = ["# Brain-VPA sky (Milestone 14)", f"v 0 0 {_num(height_m)}"]
    for k in range(segments):
        angle = 2.0 * math.pi * k / segments
        x, y = radius_m * math.cos(angle), radius_m * math.sin(angle)
        lines.append(f"v {_num(x)} {_num(y)} {_num(height_m)}")
    lines += ["vt 0.5 0.5", "vn 0 0 -1"]
    for k in range(segments):
        a, b = 2 + k, 2 + (k + 1) % segments
        lines.append(f"f 1/1/1 {b}/1/1 {a}/1/1")  # counter-clockwise seen from below
    return "\n".join(lines) + "\n"


def texture_names(seed: int, n_cylinders: int) -> dict[str, str]:
    """The scenery's texture files of world ``seed`` (relative to its model): the seed is in
    every name, since Gazebo reuses a loaded texture for any later file of the same name."""
    names = {
        "ground": f"textures/ground_{seed}.png",
        "skyline": f"textures/skyline_{seed}.png",
        "sky": f"textures/sky_{seed}.png",
    }
    for k in range(n_cylinders):
        names[f"cylinder_{k:02d}"] = f"textures/cylinder_{seed}_{k:02d}.png"
    return names


# -- SDF elements --------------------------------------------------------------------------------


def _el(parent: ET.Element, tag: str, text: str | None = None, **attrib: str) -> ET.Element:
    child = ET.SubElement(parent, tag, attrib)
    if text is not None:
        child.text = text
    return child


def _textured_material(parent: ET.Element, texture: str, *, lit: bool = True) -> None:
    """A texture lit by the sun with an emissive fill of :data:`FILL_LIGHT` (Gazebo's ambient
    light leaves surfaces in shade nearly black), or unlit (``lit=False``: the texture's colours
    as they are, seen from both sides)."""
    material = _el(parent, "material")
    if not lit:
        _el(material, "double_sided", "true")
    level = "1 1 1 1" if lit else "0 0 0 1"
    _el(material, "ambient", level)
    _el(material, "diffuse", level)
    _el(material, "specular", "0.05 0.05 0.05 1" if lit else "0 0 0 1")
    fill = _num(FILL_LIGHT if lit else 1.0)
    _el(material, "emissive", f"{fill} {fill} {fill} 1")
    metal = _el(_el(material, "pbr"), "metal")
    _el(metal, "albedo_map", texture)
    _el(metal, "emissive_map", texture)
    _el(metal, "roughness", "0.9")
    _el(metal, "metalness", "0")


def _camera_sensor(
    parent: ET.Element,
    name: str,
    kind: str,
    topic: str,
    camera: GazeboCamera,
    *,
    far_m: float,
    trigger: str | None = None,
    mask: int | None = None,
) -> None:
    sensor = _el(parent, "sensor", name=name, type=kind)
    _el(sensor, "pose", "0 0 0 0 0 0")
    _el(sensor, "always_on", "1")
    _el(sensor, "update_rate", str(camera.rate_hz))
    _el(sensor, "visualize", "false")
    _el(sensor, "topic", topic)
    cam = _el(sensor, "camera")
    if trigger is not None:
        _el(cam, "triggered", "true")
        _el(cam, "trigger_topic", trigger)
    if mask is not None:
        _el(cam, "visibility_mask", str(mask))
    _el(cam, "horizontal_fov", _num(camera.hfov_rad))
    image = _el(cam, "image")
    _el(image, "width", str(camera.width))
    _el(image, "height", str(camera.height))
    _el(image, "format", "R8G8B8" if kind == "camera" else "R_FLOAT32")
    clip = _el(cam, "clip")
    _el(clip, "near", _num(camera.near_m))
    _el(clip, "far", _num(far_m))


def _rgbd_sensors(
    link: ET.Element,
    camera: GazeboCamera,
    rgb_topic: str,
    depth_topic: str,
    *,
    triggers: tuple[str, str] | None = None,
    mask: int | None = None,
) -> None:
    _camera_sensor(
        link,
        "brain_vpa_rgb",
        "camera",
        rgb_topic,
        camera,
        far_m=camera.rgb_far_m,
        trigger=None if triggers is None else triggers[0],
        mask=mask,
    )
    _camera_sensor(
        link,
        "brain_vpa_depth",
        "depth_camera",
        depth_topic,
        camera,
        far_m=camera.depth_far_m,
        trigger=None if triggers is None else triggers[1],
        mask=mask,
    )


def _document(root: ET.Element) -> bytes:
    ET.indent(root, space="  ")
    text = ET.tostring(root, encoding="unicode")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n' + text + "\n").encode("utf-8")


def _model_config(name: str, description: str) -> bytes:
    root = ET.Element("model")
    _el(root, "name", name)
    _el(root, "version", "1.0")
    _el(root, "sdf", "model.sdf", version="1.9")
    author = _el(root, "author")
    _el(author, "name", "SLING AI Inc. (generated by Brain-VPA)")
    _el(root, "description", description)
    return _document(root)


def _scenery_sdf(
    scene: GazeboScene, n_cylinders: int, sun: ET.Element, sun_azimuth_rad: float
) -> bytes:
    names = texture_names(scene.seed, n_cylinders)
    sdf = ET.Element("sdf", version="1.9")
    model = _el(sdf, "model", name="brain_vpa_scenery")
    _el(model, "static", "true")
    ground = _el(model, "link", name="ground")
    visual = _el(ground, "visual", name="visual")
    _el(_el(_el(visual, "geometry"), "mesh"), "uri", "meshes/ground.obj")
    _textured_material(visual, names["ground"])
    _el(visual, "cast_shadows", "false")
    for k in range(n_cylinders):
        x, y = scene.obstacles_xy[k]
        link = _el(model, "link", name=f"cylinder_{k:02d}")
        _el(link, "pose", _vec((x, y, scene.obstacle_height_m / 2.0, 0.0, 0.0, 0.0)))
        for tag in ("collision", "visual"):
            element = _el(link, tag, name=tag)
            cylinder = _el(_el(element, "geometry"), "cylinder")
            _el(cylinder, "radius", _num(scene.obstacle_radius_m))
            _el(cylinder, "length", _num(scene.obstacle_height_m))
            if tag == "visual":
                _textured_material(element, names[f"cylinder_{k:02d}"])
    skyline = _el(model, "link", name="skyline")
    visual = _el(skyline, "visual", name="visual")
    _el(_el(_el(visual, "geometry"), "mesh"), "uri", "meshes/skyline.obj")
    _textured_material(visual, names["skyline"], lit=False)
    _el(visual, "cast_shadows", "false")
    sky = _el(model, "link", name="sky")
    visual = _el(sky, "visual", name="visual")
    _el(_el(_el(visual, "geometry"), "mesh"), "uri", "meshes/sky.obj")
    _textured_material(visual, names["sky"], lit=False)
    _el(visual, "cast_shadows", "false")
    # PX4's sun with the world's azimuth; a light of the scenery, so it is swapped with it.
    light = copy.deepcopy(sun)
    light.set("name", "sun")
    elevation = SUN_ELEVATION_RAD
    direction = (
        -math.cos(elevation) * math.cos(sun_azimuth_rad),
        -math.cos(elevation) * math.sin(sun_azimuth_rad),
        -math.sin(elevation),
    )
    for tag, text in (("direction", _vec(direction)), ("cast_shadows", str(scene.shadows).lower())):
        found = light.find(tag)
        setting = _el(light, tag) if found is None else found
        setting.text = text
    _el(model, "link", name="sun").append(light)
    return _document(sdf)


def _template_sun(template: bytes) -> ET.Element:
    """The first directional light of PX4's world file (its colours, intensity and range), or a
    plain white sun when there is none."""
    world = ET.fromstring(template).find("world")
    for light in [] if world is None else world.findall("light"):
        if light.get("type") == "directional":
            return copy.deepcopy(light)
    light = ET.Element("light", name="sun", type="directional")
    _el(light, "diffuse", "0.9 0.9 0.9 1")
    _el(light, "specular", "0.2 0.2 0.2 1")
    return light


def _probe_sdf(camera: GazeboCamera) -> bytes:
    sdf = ET.Element("sdf", version="1.9")
    model = _el(sdf, "model", name="brain_vpa_probe")
    _el(model, "static", "true")
    link = _el(model, "link", name="link")
    _rgbd_sensors(
        link,
        camera,
        TOPICS["probe_rgb"],
        TOPICS["probe_depth"],
        triggers=(TOPICS["probe_rgb_trigger"], TOPICS["probe_depth_trigger"]),
        mask=PROBE_MASK,
    )
    return _document(sdf)


def patch_x500(
    base_sdf: bytes, top_sdf: bytes, camera: GazeboCamera, magnetometer_yaw_rad: float
) -> tuple[bytes, bytes]:
    """PX4's ``x500_base`` and ``x500`` model files with Brain-VPA's changes: the RGB-D sensor
    on ``base_link``, the magnetometer's mounting yaw, the vehicle's visuals hidden from the
    probe camera, and ``x500`` built on the patched base. Anything else in PX4's files is kept
    as it is; a layout this patch does not know (no ``base_link``, no magnetometer, a mounting
    pose already set, no include of ``x500_base``) is refused."""
    base = ET.fromstring(base_sdf)
    model = base.find("model")
    if model is None:
        raise ValueError("x500_base: no <model>")
    link = model.find("link[@name='base_link']")
    if link is None:
        raise ValueError("x500_base: no base_link")
    magnetometer = link.find("sensor[@type='magnetometer']")
    if magnetometer is None:
        raise ValueError("x500_base: base_link has no magnetometer")
    if magnetometer.find("pose") is not None:
        raise ValueError("x500_base: the magnetometer already has a mounting pose")
    mount = ET.Element("pose")
    mount.text = _vec((0.0, 0.0, 0.0, 0.0, 0.0, magnetometer_yaw_rad))
    magnetometer.insert(0, mount)
    for visual in model.iter("visual"):
        if visual.find("visibility_flags") is None:
            flags = ET.Element("visibility_flags")
            flags.text = str(VEHICLE_FLAGS)
            visual.append(flags)
    _rgbd_sensors(link, camera, TOPICS["rgb"], TOPICS["depth"])
    top = ET.fromstring(top_sdf)
    uris = [u for u in top.iter("uri") if (u.text or "").strip() == "model://x500_base"]
    if len(uris) != 1:
        raise ValueError("x500: expected one include of model://x500_base")
    uris[0].text = "model://brain_vpa_x500_base"
    return _document(base), _document(top)


def _world_sdf(template: bytes, scene: GazeboScene, textures: SceneryTextures) -> bytes:
    root = ET.fromstring(template)
    world = root.find("world")
    if world is None:
        raise ValueError("the template has no <world>")
    world.set("name", WORLD_NAME)
    ground = world.find("model[@name='ground_plane']")
    if ground is None or ground.find("link/collision") is None:
        raise ValueError("the template has no ground_plane with a collision")
    for model in list(world.findall("model")):
        if model is not ground:
            world.remove(model)
    for link in ground.findall("link"):  # PX4's ground keeps its collision; the scenery draws it
        for visual in list(link.findall("visual")):
            link.remove(visual)
    for include in list(world.findall("include")):
        world.remove(include)
    scene_el = world.find("scene")
    if scene_el is None:
        scene_el = _el(world, "scene")
    for child in list(scene_el):
        scene_el.remove(child)
    _el(scene_el, "ambient", _vec((AMBIENT_LIGHT, AMBIENT_LIGHT, AMBIENT_LIGHT, 1.0)))
    _el(scene_el, "background", _vec((*textures.zenith, 1.0)))  # behind the sky disc
    _el(scene_el, "shadows", "true" if scene.shadows else "false")
    _el(scene_el, "grid", "false")
    for light in list(world.findall("light")):  # the sun is the scenery's
        if light.get("type") == "directional":
            world.remove(light)
    for uri, name, pose in (
        ("model://brain_vpa_scenery", SCENERY_MODEL, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        (
            "model://brain_vpa_x500",
            scene.vehicle_name,
            (*scene.start_xy, 0.0, 0.0, 0.0, scene.start_yaw_rad),
        ),
        ("model://brain_vpa_probe", PROBE_MODEL, (*PROBE_PARK, 0.0, 0.0, 0.0)),
    ):
        include = _el(world, "include")
        _el(include, "uri", uri)
        _el(include, "name", name)
        _el(include, "pose", _vec(pose))
    return _document(root)


def _files(
    scene: GazeboScene,
    template: bytes,
    x500_base: bytes,
    x500: bytes,
    mission: Mapping[str, Any] | None = None,
) -> dict[str, bytes]:
    """Relative path to content of every file of the world directory."""
    textures = scenery_textures(scene.seed, len(scene.obstacles_xy))
    names = texture_names(scene.seed, len(scene.obstacles_xy))
    base_sdf, top_sdf = patch_x500(x500_base, x500, scene.camera, scene.magnetometer_yaw_rad)
    zenith = to_uint8(np.broadcast_to(np.asarray(textures.zenith), (4, 4, 3)))
    scenery = "models/brain_vpa_scenery"
    files: dict[str, bytes] = {
        "world.sdf": _world_sdf(template, scene, textures),
        f"{scenery}/model.config": _model_config(
            "brain_vpa_scenery", f"Brain-VPA scenery of world {scene.seed}"
        ),
        f"{scenery}/model.sdf": _scenery_sdf(
            scene, len(scene.obstacles_xy), _template_sun(template), textures.sun_azimuth_rad
        ),
        f"{scenery}/meshes/ground.obj": ground_mesh().encode(),
        f"{scenery}/meshes/skyline.obj": skyline_mesh().encode(),
        f"{scenery}/meshes/sky.obj": sky_mesh().encode(),
        f"{scenery}/{names['ground']}": encode_png(textures.ground),
        f"{scenery}/{names['skyline']}": encode_png(textures.panorama),
        f"{scenery}/{names['sky']}": encode_png(zenith),
        "models/brain_vpa_x500_base/model.config": _model_config(
            "brain_vpa_x500_base", "PX4's x500_base with Brain-VPA's RGB-D sensor and compass mount"
        ),
        "models/brain_vpa_x500_base/model.sdf": base_sdf,
        "models/brain_vpa_x500/model.config": _model_config(
            "brain_vpa_x500", "PX4's x500 on brain_vpa_x500_base"
        ),
        "models/brain_vpa_x500/model.sdf": top_sdf,
        "models/brain_vpa_probe/model.config": _model_config(
            "brain_vpa_probe", "Brain-VPA probe camera (oracle views)"
        ),
        "models/brain_vpa_probe/model.sdf": _probe_sdf(scene.camera),
    }
    for k, image in enumerate(textures.cylinders):
        files[f"{scenery}/{names[f'cylinder_{k:02d}']}"] = encode_png(image)
    files["world.env"] = (
        "# Generated by Brain-VPA (Milestone 14); read by scripts/sitl_sim.sh.\n"
        f"BVGZ_WORLD={WORLD_NAME}\n"
        f"BVGZ_MODEL={scene.vehicle_name}\n"
        "BVGZ_RESOURCES=models\n"
        "BVGZ_CAMERA=1\n"
    ).encode()
    digests = {path: hashlib.sha256(content).hexdigest() for path, content in sorted(files.items())}
    manifest = {
        "format": WORLD_FORMAT,
        "renderer": GAZEBO_RENDERER,
        "world": WORLD_NAME,
        "scenery_model": SCENERY_MODEL,
        "probe_model": PROBE_MODEL,
        "probe_park": list(PROBE_PARK),
        "scene": scene.to_json(),
        "mission": None if mission is None else dict(mission),
        "topics": dict(TOPICS),
        "px4_sources": {
            "default.sdf": hashlib.sha256(template).hexdigest(),
            "x500_base/model.sdf": hashlib.sha256(x500_base).hexdigest(),
            "x500/model.sdf": hashlib.sha256(x500).hexdigest(),
        },
        "files": digests,
    }
    files["world.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    return files


def write_world(
    scene: GazeboScene,
    out_dir: str | Path,
    *,
    px4_models: str | Path,
    template: str | Path,
    mission: Mapping[str, Any] | None = None,
) -> WorldFiles:
    """Write the world of ``scene`` into ``out_dir`` (created; files of an earlier world there
    are replaced, other files are left alone).

    Args:
        scene: what the world contains.
        out_dir: the world's directory.
        px4_models: PX4's Gazebo models (``Tools/simulation/gz/models``), for the x500.
        template: PX4's world file to start from (``Tools/simulation/gz/worlds/default.sdf``).
        mission: the scenario flown in it (waypoints, instruction), kept in ``world.json``.
    """
    models = Path(px4_models)
    files = _files(
        scene,
        Path(template).read_bytes(),
        (models / "x500_base" / "model.sdf").read_bytes(),
        (models / "x500" / "model.sdf").read_bytes(),
        mission,
    )
    root = Path(out_dir)
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return WorldFiles(
        directory=root,
        world=root / "world.sdf",
        env=root / "world.env",
        manifest=root / "world.json",
        models=root / "models",
    )
