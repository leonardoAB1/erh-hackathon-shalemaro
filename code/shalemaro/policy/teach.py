"""Teach a joint pose: print the arm's current joints as TOML.

It only READS the joints. Move the arm by hand (torque off) or with the
leader, then run::

    python -m shalemaro.policy.teach --name inspect \\
        --commander shalemaro.policy.studio:make_commander

and paste the output into ``station.toml``. ``--commander`` names a
function that returns an ``ArmCommander``; ``--fake`` uses a ``FakeArm``
to try the tool without a robot.
"""

import argparse
import importlib
import sys
from collections.abc import Mapping

from shalemaro.policy.arm import ArmCommander
from shalemaro.policy.fake_arm import FakeArm

SUFFIX = ".pos"
DECIMALS = 2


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
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--commander", help="module:function")
    source.add_argument("--fake", action="store_true")
    args = parser.parse_args(argv)
    arm = FakeArm() if args.fake else _load(args.commander)
    sys.stdout.write(teach(arm, args.name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
