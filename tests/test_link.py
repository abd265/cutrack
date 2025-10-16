import pytest

cp = pytest.importorskip("cupy")
cudf = pytest.importorskip("cudf")

import cutrack.link as link_mod


class _DummyNN:
    """Simple stand-in for cuML's NearestNeighbors returning CuPy arrays."""

    def __init__(self, *args, **kwargs):
        self.fitted_ = None

    def fit(self, features):
        self.fitted_ = features
        return self

    def kneighbors(self, query):
        assert self.fitted_ is not None

        distances = cp.asarray([[0.25], [0.75]], dtype=cp.float32)
        indices = cp.asarray([[0], [-1]], dtype=cp.int64)
        return distances, indices


def test_find_candidate_links_handles_cupy_outputs(monkeypatch):
    monkeypatch.setattr(link_mod, "NearestNeighbors", lambda *a, **k: _DummyNN())

    frame1 = cudf.DataFrame(
        {"y": [0.0, 1.0], "x": [0.0, 1.0]}, index=cudf.Index([5, 9], dtype="int64")
    )
    frame2 = cudf.DataFrame(
        {"y": [0.1, 0.9], "x": [0.1, 0.9]}, index=cudf.Index([3, 7], dtype="int64")
    )

    candidates = link_mod._find_candidate_links(frame1, frame2, search_range=1.0)

    assert len(candidates) == 1
    row = candidates.iloc[0]
    assert int(row["index_frame1"]) == 5
    assert int(row["index_frame2"]) == 3
    assert pytest.approx(float(row["distance"])) == 0.25


def test_find_candidate_links_respects_search_range(monkeypatch):
    monkeypatch.setattr(link_mod, "NearestNeighbors", lambda *a, **k: _DummyNN())

    frame1 = cudf.DataFrame(
        {"y": [0.0, 1.0], "x": [0.0, 1.0]}, index=cudf.Index([5, 9], dtype="int64")
    )
    frame2 = cudf.DataFrame(
        {"y": [0.1, 0.9], "x": [0.1, 0.9]}, index=cudf.Index([3, 7], dtype="int64")
    )

    candidates = link_mod._find_candidate_links(frame1, frame2, search_range=0.2)

    assert len(candidates) == 0
