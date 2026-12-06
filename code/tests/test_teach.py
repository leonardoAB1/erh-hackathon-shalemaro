import pytest

from shalemaro.policy import teach as teach_module
from shalemaro.policy.fake_arm import FakeArm
from shalemaro.policy.studio_arm import StudioArm, wait_for_joints

JOINTS = {"shoulder_pan.pos": 1.0, "gripper.pos": 2.0}


class LateSession:
    """Streams joints only after ``late`` reads; counts closes."""

    def __init__(self, late: int) -> None:
        self.late = late
        self.closed = 0

    def joints(self) -> dict[str, float] | None:
        if self.late > 0:
            self.late -= 1
            return None
        return dict(JOINTS)

    def close(self) -> None:
        self.closed += 1


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_wait_for_joints_returns_the_first_reading() -> None:
    clock = Clock()
    arm = StudioArm(LateSession(late=3))
    assert wait_for_joints(arm, 1.0, clock, clock.sleep) == JOINTS


def test_wait_for_joints_times_out() -> None:
    clock = Clock()
    arm = StudioArm(LateSession(late=10_000))
    with pytest.raises(TimeoutError):
        wait_for_joints(arm, 1.0, clock, clock.sleep)


def test_teach_closes_the_commander(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    session = LateSession(late=0)
    monkeypatch.setattr(teach_module, "_load", lambda _spec: StudioArm(session))
    assert teach_module.main(["--name", "home"]) == 0
    assert session.closed == 1
    out = capsys.readouterr().out
    assert out.startswith("[poses.home]")
    assert "shoulder_pan = 1.00" in out


def test_default_commander_exists() -> None:
    module, _, attr = teach_module.DEFAULT_COMMANDER.partition(":")
    imported = __import__(module, fromlist=[attr])
    assert callable(getattr(imported, attr))


def test_teach_fake_needs_no_commander(capsys: pytest.CaptureFixture) -> None:
    assert teach_module.main(["--name", "inspect", "--fake"]) == 0
    assert capsys.readouterr().out.startswith("[poses.inspect]")
    assert FakeArm().read_joints() is not None
