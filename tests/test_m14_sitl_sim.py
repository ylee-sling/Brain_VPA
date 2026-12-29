# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 14: ``scripts/sitl_sim.sh`` against stand-ins for tmux, Gazebo and PX4.

The stand-ins record what reaches PX4's environment, so the tests check the script's own logic:
PX4's GPS delay is off under Gazebo unless asked for, SIH keeps its airframe's, each instance has
its own tmux server and partition, and PX4 starts from the airframe's parameters every time.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sitl_sim.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

_TMUX = r"""#!/usr/bin/env bash
# tmux stand-in: -L SERVER {new-session|new-window} ... CMD runs CMD in the background.
server=""
[ "$1" = -L ] && { server=$2; shift 2; }
echo "$server $1" >> "$STUB_STATE/tmux.log"
case "$1" in
  new-session|new-window)
    cmd="${!#}"
    bash -c "$cmd" < /dev/null > /dev/null 2>&1 &  # detached, as tmux's server is
    echo $! >> "$STUB_STATE/tmux-$server.pids" ;;
  kill-server)
    [ -f "$STUB_STATE/tmux-$server.pids" ] || exit 1
    while read -r p; do kill -TERM "$p" 2> /dev/null; done < "$STUB_STATE/tmux-$server.pids"
    rm -f "$STUB_STATE/tmux-$server.pids" ;;
esac
"""
_GZ = r"""#!/usr/bin/env bash
# gz stand-in: lists the world's clock topic; "gz sim" runs until it is stopped.
case "$1" in
  topic) echo /clock; echo /world/default/clock ;;
  sim) trap 'exit 0' TERM; while :; do sleep 0.1; done ;;
esac
"""
_PX4 = r"""#!/usr/bin/env bash
# PX4 stand-in: records its environment and CPU set, and reports as PX4 v1.17 does.
env | sort > "$STUB_STATE/px4.env"
sed -n 's/^Cpus_allowed_list:[[:space:]]*//p' /proc/self/status > "$STUB_STATE/px4.cpus" 2> /dev/null
trap 'exit 0' TERM
if [ "$PX4_SYS_AUTOSTART" = 4001 ]; then
  echo "WARN  [health_and_arming_checks] Preflight Fail: No connection to the GCS"
else
  echo "INFO  [commander] Ready for takeoff!"
fi
while :; do sleep 0.1; done
"""


def _executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def layout(tmp_path: Path) -> Iterator[dict[str, str]]:
    """A PX4 checkout with a Gazebo build, stand-ins on PATH, and the environment to run in."""
    px4 = tmp_path / "PX4-Autopilot"
    build = px4 / "build" / "px4_sitl_default"
    worlds = px4 / "Tools" / "simulation" / "gz" / "worlds"
    _executable(build / "bin" / "px4", _PX4)
    worlds.mkdir(parents=True)
    (worlds / "default.sdf").write_text('<sdf><world name="default"></world></sdf>\n')
    (build / "rootfs").mkdir(parents=True)
    (build / "rootfs" / "gz_env.sh").write_text(
        f"export PX4_GZ_WORLDS={worlds}\nexport GZ_SIM_RESOURCE_PATH=$GZ_SIM_RESOURCE_PATH:x\n"
    )
    stubs, state = tmp_path / "stubs", tmp_path / "state"
    state.mkdir()
    _executable(stubs / "tmux", _TMUX)
    _executable(stubs / "gz", _GZ)
    env = {
        "PATH": f"{stubs}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(tmp_path),
        "PX4": str(px4),
        "SIM_DIR": str(tmp_path / "sim"),
        "STUB_STATE": str(state),
        "READY_TIMEOUT": "20",
    }
    yield env
    # Whatever a failed test left running: the script's own PID files, then the stand-ins'.
    pids = [p for f in (tmp_path / "sim").glob("*/*.pid") for p in f.read_text().split()]
    pids += [p for f in state.glob("tmux-*.pids") for p in f.read_text().split()]
    for pid in pids:
        with contextlib.suppress(ProcessLookupError, ValueError):
            os.kill(int(pid), signal.SIGKILL)


def _run(env: dict[str, str], *args: str, **extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        env={**env, **extra},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )


def _px4_env(env: dict[str, str]) -> dict[str, str]:
    text = (Path(env["STUB_STATE"]) / "px4.env").read_text()
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_gazebo_starts_px4_without_its_gps_delay(layout: dict[str, str]) -> None:
    params = Path(layout["PX4"]) / "build/px4_sitl_default/rootfs/3/parameters.bson"
    params.parent.mkdir(parents=True)
    params.write_bytes(b"EKF2_GPS_DELAY 110, left by an earlier run")
    started = _run(layout, "start", "-i", "3")
    assert started.returncode == 0, started.stdout + started.stderr
    env = _px4_env(layout)
    assert env["PX4_PARAM_EKF2_GPS_DELAY"] == "0"
    assert env["GZ_PARTITION"] == "brainvpa_3" and env["PX4_GZ_STANDALONE"] == "1"
    assert env["PX4_SYS_AUTOSTART"] == "4001" and env["PX4_GZ_WORLD"] == "default"
    assert not params.exists()  # the airframe's parameters, not the earlier run's
    sim = Path(layout["SIM_DIR"]) / "3"
    assert "ekf2_gps_delay_ms=0" in (sim / "instance.txt").read_text()
    assert "waiting for a ground station's heartbeat" in started.stdout
    servers = {line.split()[0] for line in (Path(layout["STUB_STATE"]) / "tmux.log").open()}
    assert servers == {"brainvpa-sim-3"}  # this instance's own tmux server, never the default
    pids = [int((sim / f"{p}.pid").read_text()) for p in ("gz", "px4")]
    assert all(_alive(pid) for pid in pids)
    stopped = _run(layout, "stop", "-i", "3")
    assert stopped.returncode == 0 and "instance 3 stopped" in stopped.stdout
    assert not any(_alive(pid) for pid in pids)


def test_the_gps_delay_can_be_set_and_sih_keeps_its_airframes(layout: dict[str, str]) -> None:
    started = _run(layout, "start", "-i", "1", PX4_PARAM_EKF2_GPS_DELAY="110")
    assert started.returncode == 0, started.stdout + started.stderr
    assert _px4_env(layout)["PX4_PARAM_EKF2_GPS_DELAY"] == "110"  # PX4's own value, on request
    assert _run(layout, "stop", "-i", "1").returncode == 0
    # Negative control: SIH sets the parameter in its airframe, so the script leaves it alone.
    started = _run(layout, "start", "-i", "1", "-s", "sih")
    assert started.returncode == 0, started.stdout + started.stderr
    env = _px4_env(layout)
    assert "PX4_PARAM_EKF2_GPS_DELAY" not in env and env["PX4_SIMULATOR"] == "sihsim"
    assert "ready for takeoff" in started.stdout
    assert _run(layout, "stop", "-i", "1").returncode == 0
    refused = _run(layout, "start", "-i", "1", PX4_PARAM_EKF2_GPS_DELAY="soon")
    assert refused.returncode != 0 and "must be a number of ms" in refused.stderr


_GZ_RECORDING = r"""#!/usr/bin/env bash
# gz stand-in that records the server's resource path.
case "$1" in
  topic) echo /clock; echo /world/default/clock ;;
  sim) echo "$GZ_SIM_RESOURCE_PATH" > "$STUB_STATE/gz.resource_path"
       trap 'exit 0' TERM; while :; do sleep 0.1; done ;;
esac
"""
_BRIDGE_PYTHON = r"""#!/usr/bin/env bash
# GZ_PYTHON stand-in, as the L4's /usr/bin/python3: a newer protobuf in the user's site-packages
# breaks Gazebo's bindings unless the user site is off. It answers the import check and, as the
# bridge, records its arguments and serves its socket.
if [ -z "${PYTHONNOUSERSITE:-}" ]; then
  echo "TypeError: Descriptors cannot be created directly." >&2
  exit 1
fi
if [ "$1" = -c ]; then
  echo "$2" >> "$STUB_STATE/import.checks"
  exit 0
fi
echo "$@" > "$STUB_STATE/bridge.args"
echo "$GZ_PARTITION" > "$STUB_STATE/bridge.partition"
sock=""
while [ $# -gt 0 ]; do [ "$1" = --socket ] && sock=$2; shift; done
exec python3 -c 'import signal, socket, sys, time
s = socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(1)
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
while True: time.sleep(0.1)' "$sock"
"""


def _generated_world(root: Path, env_text: str) -> Path:
    world = root / "worlds" / "7"
    (world / "models").mkdir(parents=True)
    (world / "world.sdf").write_text('<sdf><world name="default"></world></sdf>\n')
    (world / "world.env").write_text(env_text)
    return world


def test_a_generated_world_binds_px4_by_name_and_serves_the_camera(
    layout: dict[str, str], tmp_path: Path
) -> None:
    stubs = Path(layout["PATH"].split(":")[0])
    _executable(stubs / "gz", _GZ_RECORDING)
    _executable(tmp_path / "gzpython", _BRIDGE_PYTHON)
    world = _generated_world(
        tmp_path,
        "# generated\nBVGZ_WORLD=default\nBVGZ_MODEL=x500_0\nBVGZ_RESOURCES=models\nBVGZ_CAMERA=1\n",
    )
    started = _run(
        layout,
        "start",
        "-i",
        "2",
        "-w",
        str(world / "world.sdf"),
        GZ_PYTHON=str(tmp_path / "gzpython"),
    )
    assert started.returncode == 0, started.stdout + started.stderr
    state = Path(layout["STUB_STATE"])
    env = _px4_env(layout)
    assert env["PX4_GZ_MODEL_NAME"] == "x500_0" and "PX4_SIM_MODEL" not in env
    assert "PX4_GZ_MODEL_POSE" not in env and env["PX4_GZ_WORLD"] == "default"
    resource_path = (state / "gz.resource_path").read_text().strip()
    assert resource_path.startswith(f"{world}/models:")  # the world's models come first
    sim = Path(layout["SIM_DIR"]) / "2"
    args = (state / "bridge.args").read_text().split()
    assert args[0].endswith("scripts/gz_bridge.py")
    assert args[1:] == ["--world", "default", "--model", "x500_0", "--socket", f"{sim}/camera.sock"]
    assert (state / "bridge.partition").read_text().strip() == "brainvpa_2"
    # The bridge ran with the user site off, and its imports were checked once that way first.
    assert (state / "import.checks").read_text().splitlines() == [
        "import gz.transport13, gz.msgs10"
    ]
    assert f"camera_socket={sim}/camera.sock" in (sim / "instance.txt").read_text()
    assert "bridge: serving" in started.stdout
    printed = _run(layout, "env", "-i", "2").stdout
    assert f"export BVGZ_SOCKET={sim}/camera.sock" in printed
    pids = {p: int((sim / f"{p}.pid").read_text()) for p in ("gz", "bridge", "px4")}
    stopped = _run(layout, "stop", "-i", "2")
    assert stopped.returncode == 0 and not any(_alive(pid) for pid in pids.values())


_NO_BINDINGS_PYTHON = r"""#!/usr/bin/env bash
# GZ_PYTHON stand-in without Gazebo's bindings, user site or not.
echo "$@" >> "$STUB_STATE/nobindings.calls"
echo "ModuleNotFoundError: No module named 'gz'" >&2
exit 1
"""


def test_a_camera_world_is_refused_before_gazebo_when_the_bindings_do_not_import(
    layout: dict[str, str], tmp_path: Path
) -> None:
    """Negative control: a GZ_PYTHON that cannot import the bindings without the user's
    site-packages, as the bridge runs, is refused before Gazebo or PX4 start, with the
    interpreter's own error. A world without a camera has no bridge and no check."""
    stubs = Path(layout["PATH"].split(":")[0])
    _executable(stubs / "gz", _GZ_RECORDING)
    _executable(tmp_path / "nobindings", _NO_BINDINGS_PYTHON)
    camera = _generated_world(
        tmp_path,
        "# generated\nBVGZ_WORLD=default\nBVGZ_MODEL=x500_0\nBVGZ_RESOURCES=models\nBVGZ_CAMERA=1\n",
    )
    refused = _run(
        layout,
        "start",
        "-i",
        "3",
        "-w",
        str(camera / "world.sdf"),
        GZ_PYTHON=str(tmp_path / "nobindings"),
    )
    assert refused.returncode != 0
    assert "without the user's site-packages (PYTHONNOUSERSITE=1)" in refused.stderr
    assert "No module named 'gz'" in refused.stderr  # the interpreter's own error is shown
    state, sim = Path(layout["STUB_STATE"]), Path(layout["SIM_DIR"]) / "3"
    assert not (state / "gz.resource_path").exists() and not (state / "px4.env").exists()
    assert not any(sim.glob("*.pid")) and not (state / "bridge.args").exists()
    assert (state / "nobindings.calls").read_text().splitlines() == [
        "-c import gz.transport13, gz.msgs10"
    ]
    # Without a camera, the same interpreter is never asked: the world starts.
    plain = tmp_path / "plain"
    (plain / "models").mkdir(parents=True)
    (plain / "world.sdf").write_text('<sdf><world name="default"></world></sdf>\n')
    (plain / "world.env").write_text(
        "# generated\nBVGZ_WORLD=default\nBVGZ_MODEL=x500_0\nBVGZ_RESOURCES=models\nBVGZ_CAMERA=0\n"
    )
    started = _run(
        layout,
        "start",
        "-i",
        "3",
        "-w",
        str(plain / "world.sdf"),
        GZ_PYTHON=str(tmp_path / "nobindings"),
    )
    assert started.returncode == 0, started.stdout + started.stderr
    assert len((state / "nobindings.calls").read_text().splitlines()) == 1
    assert _run(layout, "stop", "-i", "3").returncode == 0


@pytest.mark.parametrize(
    "line",
    ["BVGZ_MODEL=x500;touch /tmp/x", "BVGZ_RESOURCES=../elsewhere", "BVGZ_CAMERA=yes"],
)
def test_a_world_env_that_is_not_a_generated_worlds_is_refused(
    layout: dict[str, str], tmp_path: Path, line: str
) -> None:
    good = {"BVGZ_MODEL": "x500_0", "BVGZ_RESOURCES": "models", "BVGZ_CAMERA": "0"}
    key = line.split("=", 1)[0]
    text = "".join(f"{k}={v}\n" for k, v in good.items() if k != key) + line + "\n"
    world = _generated_world(tmp_path, text)
    started = _run(layout, "start", "-i", "4", "-w", str(world / "world.sdf"))
    assert started.returncode != 0 and key in started.stderr
    assert not (Path(layout["STUB_STATE"]) / "px4.env").exists()  # nothing was started


@pytest.mark.skipif(
    shutil.which("taskset") is None or not Path("/proc/self/status").exists(),
    reason="needs taskset and /proc",
)
def test_sim_cpus_puts_the_simulator_on_those_cpus(layout: dict[str, str]) -> None:
    cpus = sorted(os.sched_getaffinity(0))
    first = str(cpus[0])
    started = _run(layout, "start", "-i", "2", SIM_CPUS=first)
    assert started.returncode == 0, started.stdout + started.stderr
    state, sim = Path(layout["STUB_STATE"]), Path(layout["SIM_DIR"]) / "2"
    assert (state / "px4.cpus").read_text().strip() == first
    assert f"cpus={first}" in (sim / "instance.txt").read_text()
    assert _run(layout, "stop", "-i", "2").returncode == 0
    # Control: without SIM_CPUS PX4 keeps this shell's CPUs.
    started = _run(layout, "start", "-i", "2")
    assert started.returncode == 0, started.stdout + started.stderr
    everything = (state / "px4.cpus").read_text().strip()
    assert "cpus=all" in (sim / "instance.txt").read_text()
    assert everything == first if len(cpus) == 1 else everything != first
    assert _run(layout, "stop", "-i", "2").returncode == 0
    refused = _run(layout, "start", "-i", "2", SIM_CPUS="0;rm")
    assert refused.returncode != 0 and "SIM_CPUS must be a CPU list" in refused.stderr
