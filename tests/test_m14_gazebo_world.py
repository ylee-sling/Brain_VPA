# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 14, phase B: the Gazebo world generator, the bridge's wire format, renderer 3.

PX4's model and world files are replaced by small fixtures with the same layout, so that CI
needs no PX4 checkout; one test patches PX4's real x500 when a checkout is found.
"""

from __future__ import annotations

import ast
import json
import math
import os
import random
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from brain_vpa.app.calibration import calibration_renderer
from brain_vpa.app.gz_world import scene_of
from brain_vpa.embodiments.gazebo import wire
from brain_vpa.embodiments.gazebo.textures import (
    GROUND_PERIOD_M,
    PANORAMA_SHAPE,
    decode_png,
    encode_png,
    scenery_textures,
    to_uint8,
)
from brain_vpa.embodiments.gazebo.world import (
    MAGNETOMETER_YAW_RAD,
    SUN_ELEVATION_RAD,
    TOPICS,
    WORLD_FORMAT,
    GazeboCamera,
    GazeboScene,
    ground_mesh,
    patch_x500,
    sky_mesh,
    texture_names,
    write_world,
)
from brain_vpa.embodiments.px4.config import PerceptionConfig
from brain_vpa.embodiments.quadrotor import MockQuadConfig
from brain_vpa.embodiments.rendering import (
    GAZEBO_RENDERER,
    GROUND_TILE,
    RECORDED_RENDERERS,
    RENDERER_VERSION,
    SceneRenderer,
    require_renderer,
    world_look,
)
from brain_vpa.eval.scenarios import ScenarioConfig, make_scenario
from brain_vpa.models import checkpoint_renderer
from brain_vpa.training.data import shard_renderer

REPO = Path(__file__).resolve().parents[1]

X500_BASE = b"""\xef\xbb\xbf<?xml version="1.0" encoding="UTF-8"?>
<sdf version='1.9'>
  <model name='x500_base'>
    <pose>0 0 .24 0 0 0</pose>
    <link name="base_link">
      <visual name="base_link_visual">
        <geometry><mesh><uri>model://x500_base/meshes/frame.dae</uri></mesh></geometry>
      </visual>
      <sensor name="magnetometer_sensor" type="magnetometer">
        <always_on>1</always_on>
        <update_rate>100</update_rate>
      </sensor>
      <sensor name="imu_sensor" type="imu"><always_on>1</always_on></sensor>
    </link>
    <link name="rotor_0">
      <pose>0.174 -0.174 0.06 0 0 0</pose>
      <visual name="rotor_0_visual"><geometry><box><size>0.2 0.02 0.01</size></box></geometry></visual>
    </link>
  </model>
</sdf>
"""
X500 = b"""<?xml version="1.0" encoding="UTF-8"?>
<sdf version='1.9'>
  <model name='x500'>
    <include merge='true'>
      <uri>model://x500_base</uri>
    </include>
    <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">
      <jointName>rotor_0_joint</jointName>
    </plugin>
  </model>
</sdf>
"""
DEFAULT_WORLD = b"""\xef\xbb\xbf<?xml version="1.0" encoding="UTF-8"?>
<sdf version="1.9">
  <world name="default">
    <physics type="ode"><max_step_size>0.004</max_step_size></physics>
    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <scene><ambient>0.4 0.4 0.4 1</ambient><shadows>true</shadows></scene>
    <model name="ground_plane"><static>true</static><link name="link">
      <collision name="collision"><geometry><plane><normal>0 0 1</normal></plane></geometry></collision>
      <visual name="visual"><geometry><plane><normal>0 0 1</normal></plane></geometry></visual>
    </link></model>
    <light name="sunUTC" type="directional"><direction>0.001 0.625 -0.78</direction></light>
    <spherical_coordinates><latitude_deg>47.397971057728974</latitude_deg></spherical_coordinates>
  </world>
</sdf>
"""


@pytest.fixture
def px4_files(tmp_path: Path) -> tuple[Path, Path]:
    models = tmp_path / "px4" / "models"
    for name, content in (("x500_base", X500_BASE), ("x500", X500)):
        (models / name).mkdir(parents=True)
        (models / name / "model.sdf").write_bytes(content)
    template = tmp_path / "px4" / "default.sdf"
    template.write_bytes(DEFAULT_WORLD)
    return models, template


def _scene(seed: int = 7) -> GazeboScene:
    scene, _ = scene_of(seed)
    return scene


def _tree(directory: Path) -> dict[str, bytes]:
    return {
        p.relative_to(directory).as_posix(): p.read_bytes()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


# -- textures --------------------------------------------------------------------------------


def test_png_round_trip_and_refusals() -> None:
    rng = np.random.default_rng(1)
    for channels in (3, 4):
        image = rng.integers(0, 256, size=(5, 7, channels), dtype=np.uint8)
        assert np.array_equal(decode_png(encode_png(image)), image)
    data = bytearray(encode_png(np.zeros((2, 2, 3), dtype=np.uint8)))
    data[40] ^= 0xFF  # inside IDAT: its checksum fails
    with pytest.raises(ValueError, match="corrupt"):
        decode_png(bytes(data))
    with pytest.raises(ValueError):
        encode_png(np.zeros((2, 2), dtype=np.uint8))


def test_textures_follow_the_seed_and_renderer_2() -> None:
    a, b = scenery_textures(3, 2), scenery_textures(3, 2)
    assert all(np.array_equal(x, y) for x, y in zip(a.cylinders, b.cylinders, strict=True))
    assert np.array_equal(a.ground, b.ground) and np.array_equal(a.panorama, b.panorama)
    c = scenery_textures(4, 2)  # control: another seed, another look
    assert not np.array_equal(a.ground, c.ground) and not np.array_equal(a.panorama, c.panorama)
    # Ground: column c is x, row r is y = 511 - r (renderer 2's tile, transposed and flipped).
    tile = np.asarray(world_look(3).ground[0], dtype=np.float64).reshape(
        3, GROUND_TILE, GROUND_TILE
    )
    for i, j in ((0, 0), (17, 300), (511, 5)):
        assert np.array_equal(a.ground[GROUND_TILE - 1 - j, i], to_uint8(tile[:, i, j]))
    assert a.panorama.shape == (*PANORAMA_SHAPE, 3) and a.cylinders[0].shape == (128, 64, 3)
    assert GROUND_PERIOD_M == 32.0


def test_the_sky_closes_the_skyline_ring_overhead() -> None:
    lines = sky_mesh(60.0, 60.0, 8).splitlines()
    vertices = [tuple(map(float, line.split()[1:])) for line in lines if line.startswith("v ")]
    assert vertices[0] == (0.0, 0.0, 60.0) and len(vertices) == 9
    assert all(z == 60.0 and math.hypot(x, y) == pytest.approx(60.0) for x, y, z in vertices[1:])
    faces = [line for line in lines if line.startswith("f ")]
    assert len(faces) == 8 and "vn 0 0 -1" in lines  # facing down, towards the vehicle
    names = texture_names(12, 2)  # control: another seed, other names
    assert names["ground"] == "textures/ground_12.png" and names != texture_names(7, 2)


def test_ground_mesh_repeats_the_texture_every_period() -> None:
    lines = ground_mesh(64.0).splitlines()
    uv = [tuple(map(float, line.split()[1:])) for line in lines if line.startswith("vt ")]
    xy = [tuple(map(float, line.split()[1:3])) for line in lines if line.startswith("v ")]
    assert [(x / GROUND_PERIOD_M, y / GROUND_PERIOD_M) for x, y in xy] == uv
    assert max(u for u, _ in uv) == 2.0


# -- the world ---------------------------------------------------------------------------------


def test_world_files_and_cylinders_at_the_scenario(
    px4_files: tuple[Path, Path], tmp_path: Path
) -> None:
    models, template = px4_files
    scenario = make_scenario(7)
    scene, mission = scene_of(7)
    files = write_world(
        scene, tmp_path / "w", px4_models=models, template=template, mission=mission
    )
    world = ET.parse(files.world).getroot().find("world")
    assert world is not None and world.get("name") == "default"
    ground = world.find("model[@name='ground_plane']")  # PX4's collision stays, its look goes
    assert ground is not None and ground.find("link/collision") is not None
    assert ground.find("link/visual") is None
    assert world.findtext("magnetic_field") == "6e-06 2.3e-05 -4.2e-05"  # PX4's, kept
    includes = {i.findtext("name"): i for i in world.findall("include")}
    assert set(includes) == {"scenery", "x500_0", "probe_camera"}
    assert includes["x500_0"].findtext("uri") == "model://brain_vpa_x500"
    assert includes["x500_0"].findtext("pose") == "0 0 0 0 0 0"  # the scenario's start
    sdf = ET.parse(files.models / "brain_vpa_scenery" / "model.sdf").getroot()
    links = {link.get("name"): link for link in sdf.iter("link")}
    for k, (x, y) in enumerate(scenario.obstacles_xy):
        pose = [float(v) for v in links[f"cylinder_{k:02d}"].findtext("pose", "").split()]
        assert pose[:2] == pytest.approx([x, y], abs=1e-6) and pose[2] == pytest.approx(4.0)
        geometry = links[f"cylinder_{k:02d}"].find("collision/geometry/cylinder")
        assert geometry is not None and float(geometry.findtext("radius", "")) == 0.3
    assert len([n for n in links if n and n.startswith("cylinder_")]) == len(scenario.obstacles_xy)
    # Everything that differs between worlds is in the scenery (phase C: a swapped scenery must
    # look as a fresh world does): the seed in every texture's name, the sun, the sky overhead.
    names = texture_names(7, len(scenario.obstacles_xy))
    used = {e.text for e in sdf.iter("albedo_map")}
    assert used == set(names.values()) and all("_7" in n for n in used)
    for relative in names.values():
        assert (files.models / "brain_vpa_scenery" / relative).is_file(), relative
    assert world.find("light[@type='directional']") is None  # the world's sun is gone
    sun = links["sun"].find("light")
    assert sun is not None and sun.get("type") == "directional" and sun.get("name") == "sun"
    assert sun.findtext("cast_shadows") == "true"
    textures = scenery_textures(7, len(scenario.obstacles_xy))
    direction = [float(v) for v in sun.findtext("direction", "").split()]
    elevation = SUN_ELEVATION_RAD
    expected = [
        -math.cos(elevation) * math.cos(textures.sun_azimuth_rad),
        -math.cos(elevation) * math.sin(textures.sun_azimuth_rad),
        -math.sin(elevation),
    ]
    assert direction == pytest.approx(expected, abs=1e-6)
    assert links["sky"].findtext("visual/geometry/mesh/uri") == "meshes/sky.obj"
    assert links["sky"].findtext("visual/cast_shadows") == "false"
    env = files.env.read_text().splitlines()
    assert "BVGZ_MODEL=x500_0" in env and "BVGZ_RESOURCES=models" in env and "BVGZ_CAMERA=1" in env
    manifest = json.loads(files.manifest.read_text())
    assert manifest["renderer"] == GAZEBO_RENDERER and manifest["topics"] == dict(TOPICS)
    assert manifest["format"] == WORLD_FORMAT == 2
    assert manifest["mission"]["waypoints"] == [list(w) for w in scenario.waypoints]
    for relative in manifest["files"]:
        assert (files.directory / relative).is_file(), relative
    assert not any(
        b"/tmp" in c or str(tmp_path).encode() in c for c in _tree(files.directory).values()
    )


def test_generated_worlds_are_bitwise_equal_across_processes(
    px4_files: tuple[Path, Path], tmp_path: Path
) -> None:
    models, template = px4_files
    code = (
        "import sys\n"
        "from brain_vpa.app.gz_world import scene_of\n"
        "from brain_vpa.embodiments.gazebo.world import write_world\n"
        "scene, mission = scene_of(int(sys.argv[1]))\n"
        "write_world(scene, sys.argv[2], px4_models=sys.argv[3], template=sys.argv[4], mission=mission)\n"
    )
    trees = []
    for name, seed in (("a", 11), ("b", 11), ("c", 12)):
        out = tmp_path / name
        subprocess.run(
            [sys.executable, "-c", code, str(seed), str(out), str(models), str(template)],
            check=True,
            cwd=REPO,
            env={**os.environ, "PYTHONHASHSEED": str(seed + len(name))},
        )
        trees.append(_tree(out))
    assert trees[0] == trees[1]  # two processes, two places: the same bytes
    differ = {k for k in trees[0] if trees[0][k] != trees[2].get(k)}
    assert "models/brain_vpa_scenery/textures/ground_11.png" in differ  # control: another seed


def test_x500_patch_mounts_the_camera_and_the_compass(px4_files: tuple[Path, Path]) -> None:
    camera = GazeboCamera()
    base, top = patch_x500(X500_BASE, X500, camera, MAGNETOMETER_YAW_RAD)
    model = ET.fromstring(base).find("model")
    assert model is not None
    mag = model.find("link[@name='base_link']/sensor[@type='magnetometer']")
    assert mag is not None and mag.findtext("pose") == "0 0 0 0 0 0.103"
    assert pytest.approx(math.radians(5.9), abs=1e-4) == MAGNETOMETER_YAW_RAD
    rgb = model.find("link[@name='base_link']/sensor[@name='brain_vpa_rgb']")
    depth = model.find("link[@name='base_link']/sensor[@name='brain_vpa_depth']")
    assert rgb is not None and depth is not None
    assert rgb.get("type") == "camera" and depth.get("type") == "depth_camera"
    assert rgb.findtext("topic") == TOPICS["rgb"] and depth.findtext("topic") == TOPICS["depth"]
    for sensor, far in ((rgb, "200"), (depth, "8")):
        assert sensor.findtext("update_rate") == "50"
        assert sensor.findtext("camera/horizontal_fov") == "1.5"
        assert sensor.findtext("camera/image/width") == "160"
        assert sensor.findtext("camera/image/height") == "128"
        assert sensor.findtext("camera/clip/near") == "0.4"
        assert sensor.findtext("camera/clip/far") == far
    assert all(v.findtext("visibility_flags") == "2" for v in model.iter("visual"))
    uri = ET.fromstring(top).find("model/include/uri")
    assert uri is not None and uri.text == "model://brain_vpa_x500_base"
    # Controls: layouts the patch does not know are refused.
    with pytest.raises(ValueError, match="magnetometer"):
        patch_x500(X500_BASE.replace(b'type="magnetometer"', b'type="imu"'), X500, camera, 0.1)
    with pytest.raises(ValueError, match="mounting pose"):
        patch_x500(base, X500, camera, 0.1)
    with pytest.raises(ValueError, match="x500_base"):
        patch_x500(X500_BASE, X500.replace(b"x500_base", b"other"), camera, 0.1)


def test_the_patch_fits_px4s_own_x500_when_a_checkout_is_found() -> None:
    root = Path(os.environ.get("PX4", str(Path.home() / "PX4-Autopilot")))
    for candidate in (root, Path("/home/claude/px4/PX4-Autopilot")):
        models = candidate / "Tools" / "simulation" / "gz" / "models"
        if (models / "x500_base" / "model.sdf").is_file():
            break
    else:
        pytest.skip("no PX4 checkout here")
    base, top = patch_x500(
        (models / "x500_base" / "model.sdf").read_bytes(),
        (models / "x500" / "model.sdf").read_bytes(),
        GazeboCamera(),
        MAGNETOMETER_YAW_RAD,
    )
    sensors = {s.get("name") for s in ET.fromstring(base).iter("sensor")}
    assert {"imu_sensor", "magnetometer_sensor", "brain_vpa_rgb", "brain_vpa_depth"} <= sensors
    assert b"model://brain_vpa_x500_base" in top


def test_scenes_check_their_contents() -> None:
    with pytest.raises(ValueError, match="skyline"):
        GazeboScene(seed=1, obstacles_xy=((70.0, 0.0),))
    with pytest.raises(ValueError, match="vehicle_name"):
        GazeboScene(seed=1, obstacles_xy=(), vehicle_name="x500;rm")
    with pytest.raises(ValueError):
        GazeboCamera(near_m=9.0)
    camera = GazeboCamera()
    assert camera.focal_px == pytest.approx(80.0 / math.tan(0.75))


# -- wire format -------------------------------------------------------------------------------


def _frame_packet(seq: int, sim_us: int) -> bytes:
    rng = np.random.default_rng(seq)
    rgb = rng.integers(0, 256, size=(4, 5, 3), dtype=np.uint8).tobytes()
    depth = rng.uniform(0.5, 8.0, size=(4, 5)).astype("<f4").tobytes()
    return wire.encode_frame(
        rgb,
        depth,
        width=5,
        height=4,
        hfov_rad=1.5,
        near_m=0.4,
        far_m=8.0,
        seq=seq,
        sim_us=sim_us,
        mono_ns=sim_us * 1000 + 7,
    )


def test_wire_round_trip_in_pieces_of_any_size() -> None:
    packets = [
        wire.encode_json(wire.Kind.HELLO, {"world": "default", "model": "x500_0"}, seq=1),
        _frame_packet(1, 20_000),
        wire.encode(wire.Kind.CLOCK, b"", seq=1, sim_us=24_000, mono_ns=5),
        wire.encode_pose((1.0, 2.0, 0.24), (1.0, 0.0, 0.0, 0.0), seq=1, sim_us=24_000, mono_ns=6),
        _frame_packet(2, 40_000),
    ]
    stream = b"".join(packets)
    rng = random.Random(3)
    decoder = wire.StreamDecoder()
    out: list[wire.Packet] = []
    offset = 0
    while offset < len(stream):
        size = rng.randint(1, 97)
        out += decoder.feed(stream[offset : offset + size])
        offset += size
    assert (
        [p.kind for p in out] == [1, 2, 3, 4, 2] and decoder.pending == 0 and decoder.corrupt == 0
    )
    assert wire.decode_json(out[0].payload)["model"] == "x500_0"
    frame = wire.decode_frame(out[1].payload)
    assert (frame.width, frame.height, out[1].sim_us, out[1].mono_ns) == (5, 4, 20_000, 20_000_007)
    assert np.frombuffer(frame.depth, "<f4").shape == (20,)
    assert wire.decode_pose(out[3].payload) == ((1.0, 2.0, 0.24), (1.0, 0.0, 0.0, 0.0))


def test_wire_refuses_corrupt_and_unframed_streams() -> None:
    good, bad = _frame_packet(1, 20_000), bytearray(_frame_packet(2, 40_000))
    bad[60] ^= 0x01  # one bit in the colour image
    decoder = wire.StreamDecoder()
    out = decoder.feed(bytes(bad) + good)
    assert decoder.corrupt == 1 and [p.seq for p in out] == [1]  # dropped, counted, framing kept
    assert wire.StreamDecoder().feed(good[:-1]) == []  # truncated: nothing yet
    with pytest.raises(wire.ProtocolError, match="magic"):
        wire.StreamDecoder().feed(b"XXXX" + good[4:])
    huge = bytearray(good)
    huge[28:32] = (wire.MAX_PAYLOAD + 1).to_bytes(4, "little")
    with pytest.raises(wire.ProtocolError, match="length"):
        wire.StreamDecoder().feed(bytes(huge))
    with pytest.raises(ValueError):
        wire.decode_frame(good[wire.HEADER.size : -4])  # a frame of the wrong size


def test_the_bridge_and_its_wire_format_run_on_older_pythons_without_numpy() -> None:
    for path in (REPO / "scripts" / "gz_bridge.py", REPO / "brain_vpa/embodiments/gazebo/wire.py"):
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 8))
    code = (
        "import sys; sys.modules['numpy'] = None\n"
        "sys.path.insert(0, 'scripts')\n"
        "import gz_bridge\n"
        "wire = gz_bridge.load_wire()\n"
        "assert wire.decode_json(wire.StreamDecoder().feed(wire.encode_json(5, {'op': 'ping'}, seq=1))[0].payload) == {'op': 'ping'}\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0 and result.stdout.strip() == "ok", result.stderr
    # Control: the package's own camera module does need NumPy.
    blocked = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['numpy'] = None\nimport brain_vpa.embodiments.gazebo.camera",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert blocked.returncode != 0


# -- renderer 3 --------------------------------------------------------------------------------


def test_renderer_3_is_recorded_and_refused_where_renderer_2_is_expected(tmp_path: Path) -> None:
    assert GAZEBO_RENDERER == 3 and RECORDED_RENDERERS == (1, 2, 3)
    require_renderer(3, 3, source="a checkpoint")
    with pytest.raises(ValueError, match="renderer 3"):
        require_renderer(3, RENDERER_VERSION, source="a checkpoint")
    with pytest.raises(ValueError, match="renderer 2"):
        require_renderer(RENDERER_VERSION, 3, source="a checkpoint")
    assert checkpoint_renderer({"renderer": 3}) == 3
    with pytest.raises(ValueError):
        checkpoint_renderer({"renderer": 4})
    shard = tmp_path / "s.npz"
    shard.write_bytes(b"")
    shard.with_suffix(".json").write_text(json.dumps({"scenario": {"renderer": 3}}))
    assert shard_renderer(shard) == 3
    (tmp_path / "cal").mkdir()
    (tmp_path / "cal" / "summary.json").write_text(json.dumps({"renderer": 3}))
    assert calibration_renderer(tmp_path / "cal") == 3
    (tmp_path / "cal" / "summary.json").write_text(json.dumps({"renderer": 9}))
    with pytest.raises(ValueError):
        calibration_renderer(tmp_path / "cal")
    # The procedural renderer, the mock plant and the known map do not draw it.
    with pytest.raises(ValueError, match="Gazebo"):
        SceneRenderer(
            _spec(), np.zeros((0, 2)), radius_m=0.3, fov_rad=1.5, depth_range_m=8.0, renderer=3
        )
    with pytest.raises(ValueError):
        MockQuadConfig(renderer=3)
    with pytest.raises(ValueError, match="known-map"):
        PerceptionConfig(source="known_map", renderer=3)
    with pytest.raises(ValueError, match="renderer 3"):
        PerceptionConfig(source="gazebo", renderer=RENDERER_VERSION)
    assert PerceptionConfig(source="gazebo", renderer=3).renderer == 3
    assert make_scenario(5, ScenarioConfig(renderer=3)).renderer == 3


def _spec():  # type: ignore[no-untyped-def]
    from brain_vpa.contracts.packets import quadrotor_px4_sitl_spec

    return quadrotor_px4_sitl_spec()
