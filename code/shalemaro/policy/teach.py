"""Teach a joint pose: print the arm's current joints as TOML.

It only READS the joints and sends no motion command. Teleoperate the arm
to the pose in Studio (leader arm), close that Studio page (the follower
holds with torque on), stop the HMI, then run on the station::

    scripts/teach.sh --name inspect

(``python -m shalemaro.policy.teach`` with Studio's Python) and paste the
output into ``station.toml`` in place of the placeholder table. It opens
its own Studio session (``policy.studio_arm.make_commander``).
``--commander`` names another function that returns an ``ArmCommander``;
``--fake`` uses a ``FakeArm`` to try the tool without a robot.
"""

import argparse
import importlib
import sys
from collections.abc import Mapping

from shalemaro.policy.arm import ArmCommander
from shalemaro.policy.fake_arm import FakeArm

SUFFIX = ".pos"
DECIMALS = 2
DEFAULT_COMMANDER = "shalemaro.policy.studio_arm:make_commander"


def pose_toml(name: str, joints: Mapping[str, float]) -> str:
    """The ``[poses.<name>]`` table for these joints."""
    lines = [f"[poses.{name}]"]
    for joint, value in joints.items():
        lines.append(f"{joint.removesuffix(SUFFIX)} = {value:.{DECIMALS}f}")
    return "\n".join(lines) + "\n"


def teach(arm: ArmCommander, name: str) -> str:
    joints = arm.read_joints()
    if joints is None:
        raise RuntimeError("no joint reading from the arm yet")
    ordered = {j: joints[j] for j in arm.joint_names if j in joints}
    return pose_toml(name, ordered)


def _load(spec: str) -> ArmCommander:
    module, _, attr = spec.partition(":")
    factory = getattr(importlib.import_module(module), attr)
    return factory()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="home, inspect, ...")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--commander", default=DEFAULT_COMMANDER, help="module:function"
    )
    source.add_argument("--fake", action="store_true")
    args = parser.parse_args(argv)
    arm = FakeArm() if args.fake else _load(args.commander)
    try:
        sys.stdout.write(teach(arm, args.name))
    finally:
        close = getattr(arm, "close", None)
        if close is not None:
            close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
