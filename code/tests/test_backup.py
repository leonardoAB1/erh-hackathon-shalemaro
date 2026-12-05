from pathlib import Path

import pytest

from shalemaro.backup import (
    IGNORE_PATTERNS,
    REPO_ENV,
    REPO_TYPE,
    back_up_once,
    repo_id,
)


class FakeApi:
    def __init__(self) -> None:
        self.created: list[tuple[str, dict]] = []
        self.uploaded: list[dict] = []

    def whoami(self) -> dict:
        return {"name": "someone"}

    def create_repo(self, repo_id: str, **kwargs: object) -> None:
        self.created.append((repo_id, kwargs))

    def upload_folder(self, **kwargs: object) -> None:
        self.uploaded.append(kwargs)


def test_repo_defaults_to_user_and_can_be_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(REPO_ENV, raising=False)
    assert repo_id(FakeApi()) == "someone/shalemaro-data"
    monkeypatch.setenv(REPO_ENV, "team/data")
    assert repo_id(FakeApi()) == "team/data"


def test_backup_creates_private_dataset_and_uploads(tmp_path: Path) -> None:
    api = FakeApi()

    back_up_once(api, "team/data", tmp_path)

    assert api.created == [
        (
            "team/data",
            {"repo_type": REPO_TYPE, "private": True, "exist_ok": True},
        )
    ]
    (upload,) = api.uploaded
    assert upload["folder_path"] == tmp_path
    assert upload["repo_type"] == REPO_TYPE
    assert upload["ignore_patterns"] == IGNORE_PATTERNS
