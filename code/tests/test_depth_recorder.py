from pathlib import Path

import numpy as np

from shalemaro.perception.depth_recorder import ChunkWriter

NS = 1_000_000_000


def test_chunk_writer_writes_one_file_per_chunk(tmp_path: Path) -> None:
    writer = ChunkWriter(tmp_path, chunk_seconds=1.0)
    frame = np.full((4, 6), 500, dtype=np.uint16)

    assert writer.add(frame, 10, 0, 1) is None
    written = writer.add(frame + 1, 20, 1 * NS, 2)

    assert written is not None
    data = np.load(written)
    assert data["depth"].shape == (2, 4, 6)
    assert data["depth"].dtype == np.uint16
    assert data["monotonic_ns"].tolist() == [10, 20]
    assert data["sequence"].tolist() == [1, 2]
    assert writer.flush() is None
