from shalemaro.config import load
from shalemaro.perception.cameras import (
    GRIPPER,
    INSPECT,
    OVERHEAD,
    OVERHEAD_SERIAL,
    STUDIO_SERVICES,
    camera_serial,
    studio_services,
)

OTHER_SERIAL = "111122223333"
UVC_OVERRIDE = "physicalai/camera/UVCCamera/4/frame"


def test_station_toml_gives_string_services_only() -> None:
    services = studio_services(load().raw.get("cameras"))
    assert set(services) == set(STUDIO_SERVICES)
    assert all(isinstance(v, str) for v in services.values())
    assert OVERHEAD_SERIAL in services[OVERHEAD]


def test_string_value_overrides_a_service() -> None:
    services = studio_services({GRIPPER: UVC_OVERRIDE})
    assert services[GRIPPER] == UVC_OVERRIDE
    assert services[INSPECT] == STUDIO_SERVICES[INSPECT]


def test_serial_table_names_the_realsense_service() -> None:
    section = {OVERHEAD: {"serial": OTHER_SERIAL, "intrinsics": {"fx": 1}}}
    services = studio_services(section)
    assert OTHER_SERIAL in services[OVERHEAD]
    assert camera_serial(section, OVERHEAD, OVERHEAD_SERIAL) == OTHER_SERIAL


def test_serial_table_leaves_a_usb_camera_alone() -> None:
    services = studio_services({GRIPPER: {"serial": OTHER_SERIAL}})
    assert services[GRIPPER] == STUDIO_SERVICES[GRIPPER]


def test_serial_defaults_without_a_table() -> None:
    assert camera_serial(None, OVERHEAD, OVERHEAD_SERIAL) == OVERHEAD_SERIAL
    assert camera_serial({}, OVERHEAD, OVERHEAD_SERIAL) == OVERHEAD_SERIAL
