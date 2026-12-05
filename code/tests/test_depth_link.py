import json
from pathlib import Path

from shalemaro.perception.depth_link import is_same_episode, saved_episodes
from shalemaro.perception.depth_recorder import RecordingState

NS = 1_000_000_000


def event(t: int, recording: bool, saved: int) -> dict:
    return {
        "monotonic_ns": t * NS,
        "is_recording": recording,
        "episodes_recorded": saved,
        "dataset_id": "d1",
        "dataset": "pick-demos",
        "fps": 30,
    }


def test_only_saved_episodes_count() -> None:
    events = [
        event(0, True, 0),
        event(10, False, 1),  # saved
        event(20, True, 1),
        event(25, False, 1),  # discarded
        event(30, True, 1),
        event(42, False, 2),  # saved
    ]

    saved = saved_episodes(events)

    assert [(e.start_ns // NS, e.end_ns // NS) for e in saved] == [
        (0, 10),
        (30, 42),
    ]
    assert saved[1].seconds == 12


def test_recording_state_follows_last_event(tmp_path: Path) -> None:
    path = tmp_path / "recording_events.jsonl"
    state = RecordingState(path)
    assert state.is_recording()  # no events file: record whenever open

    path.write_text(json.dumps(event(0, True, 0)) + "\n")
    assert state.is_recording()

    with path.open("a") as handle:
        handle.write(json.dumps(event(9, False, 1)) + "\n")
    state._mtime_ns = -1
    assert not state.is_recording()


def test_linked_file_must_belong_to_the_same_recording(tmp_path: Path) -> None:
    import numpy as np

    from shalemaro.perception.depth_link import SavedEpisode, is_linked

    episode = SavedEpisode("d1", "pick-demos", 5 * NS, 9 * NS, 30)
    path = tmp_path / "episode_028_1.npz"
    assert not is_linked(path, episode)

    np.savez(path, depth=np.zeros(1), episode_start_ns=np.int64(1 * NS))
    assert not is_linked(path, episode)  # an older recording, re-link

    np.savez(path, depth=np.zeros(1), episode_start_ns=np.int64(5 * NS))
    assert is_linked(path, episode)


def test_recording_may_run_on_until_the_save_event() -> None:
    assert is_same_episode(40.9, 43.7)  # saved 2.8 s after the last frame
    assert is_same_episode(30.0, 29.8)
    assert not is_same_episode(42.5, 5.8)  # depth recorder missed it
    assert not is_same_episode(30.0, 36.0)
