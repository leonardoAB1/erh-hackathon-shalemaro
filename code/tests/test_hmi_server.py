from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from shalemaro.config import load  # noqa: E402
from shalemaro.hmi.fake import build_fake  # noqa: E402
from shalemaro.hmi.server import create_app  # noqa: E402
from shalemaro.perception.cameras import fake_cameras  # noqa: E402

MAX_MESSAGES = 50
JPEG_START = b"\xff\xd8"


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    orchestrator, _cell, metrics = build_fake(load(), tmp_path, seed=1)
    app = create_app(
        orchestrator, fake_cameras(), metrics, static_dir=tmp_path / "none"
    )
    with TestClient(app) as test_client:
        yield test_client


def receive_until(socket, kind: str) -> dict:  # noqa: ANN001
    for _ in range(MAX_MESSAGES):
        msg = socket.receive_json()
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"no {kind} message")


def test_snapshot_message(client: TestClient) -> None:
    with client.websocket_connect("/ws") as socket:
        msg = receive_until(socket, "snapshot")
    data = msg["data"]
    assert data["run_state"] == "idle"
    assert {s["id"] for s in data["stations"]} >= {"pick_area", "good", "bad"}
    assert data["version"] == 1


def test_metrics_message(client: TestClient) -> None:
    with client.websocket_connect("/ws") as socket:
        msg = receive_until(socket, "metrics")
    assert "power_w" in msg["data"]


def test_command_round_trip(client: TestClient) -> None:
    with client.websocket_connect("/ws") as socket:
        socket.send_json(
            {"type": "command", "id": 7, "name": "step", "args": {}}
        )
        ack = receive_until(socket, "ack")
        assert ack == {"type": "ack", "id": 7, "ok": True, "why": ""}
        assert receive_until(socket, "snapshot")["data"]["mode"] == "step"
        socket.send_json({"type": "command", "id": 8, "name": "resume"})
        ack = receive_until(socket, "ack")
        assert ack["id"] == 8
        assert not ack["ok"]
        assert ack["why"]
        socket.send_json(
            {"type": "command", "id": 9, "name": "ack", "args": {"x": 1}}
        )
        assert not receive_until(socket, "ack")["ok"]


def test_api_json(client: TestClient) -> None:
    assert client.get("/api/snapshot").json()["run_state"] == "idle"
    assert "models" in client.get("/api/metrics").json()
    names = {c["name"] for c in client.get("/api/cameras").json()}
    assert names == {"overhead", "inspect", "gripper"}


def test_placeholder_page(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "/stream/overhead" in page.text


def test_mjpeg_first_chunk(client: TestClient) -> None:
    pytest.importorskip("cv2")
    response = client.get("/stream/inspect?frames=1")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "multipart/x-mixed-replace"
    )
    body = response.content
    assert body.startswith(b"--frame\r\nContent-Type: image/jpeg")
    assert JPEG_START in body


def test_unknown_camera(client: TestClient) -> None:
    assert client.get("/stream/nope?frames=1").status_code == 404


def test_page_is_revalidated(tmp_path: Path) -> None:
    static = tmp_path / "dist"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<!doctype html>", newline="\n")
    (static / "assets" / "app-1.js").write_text("", newline="\n")
    orchestrator, _cell, metrics = build_fake(load(), tmp_path, seed=1)
    app = create_app(orchestrator, fake_cameras(), metrics, static_dir=static)
    with TestClient(app) as test_client:
        page = test_client.get("/")
        asset = test_client.get("/assets/app-1.js")
    assert page.status_code == 200
    assert page.headers["cache-control"] == "no-cache"
    assert "cache-control" not in asset.headers


def test_set_truth_round_trip(tmp_path: Path) -> None:
    orchestrator, _cell, metrics = build_fake(load(), tmp_path, seed=3)
    app = create_app(
        orchestrator, fake_cameras(), metrics, static_dir=tmp_path / "none"
    )
    with TestClient(app) as test_client:
        with test_client.websocket_connect("/ws") as socket:
            socket.send_json(
                {
                    "type": "command",
                    "id": 1,
                    "name": "set_truth",
                    "args": {"truth": "good"},
                }
            )
            assert receive_until(socket, "ack")["ok"]
            snapshot = receive_until(socket, "snapshot")["data"]
            assert snapshot["truth"] == "good"
            card = receive_until(socket, "metrics")["data"]["scorecard"]
            assert card["of"] > 0
    assert (tmp_path / "truth.txt").read_text() == "good\n"


def test_weekend_api(tmp_path: Path) -> None:
    from shalemaro.bench.weekend import WeekendCache
    from shalemaro.hmi.fake_weekend import write_fake_weekend

    orchestrator, _cell, metrics = build_fake(load(), tmp_path, seed=1)
    write_fake_weekend(tmp_path / "weekend", seed=1)
    app = create_app(
        orchestrator,
        fake_cameras(),
        metrics,
        static_dir=tmp_path / "none",
        weekend=WeekendCache(tmp_path / "weekend"),
    )
    with TestClient(app) as test_client:
        data = test_client.get("/api/weekend").json()
    assert data["windows"][0]["key"] == "weekend"
    assert data["series"]["t"]


def test_weekend_api_without_logs(client: TestClient) -> None:
    data = client.get("/api/weekend").json()
    assert data["phases"] == []
