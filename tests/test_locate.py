import numpy as np
import cupy as cp

from cutrack.locate import locate


def _generate_gaussian_video(num_frames: int, shape: tuple[int, int], spots: list[tuple[float, float]], sigma: float = 1.5) -> cp.ndarray:
    height, width = shape
    y_grid, x_grid = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    video = []

    for _ in range(num_frames):
        frame = np.zeros((height, width), dtype=np.float32)
        for y0, x0 in spots:
            dy = y_grid - y0
            dx = x_grid - x0
            frame += np.exp(-(dy ** 2 + dx ** 2) / (2.0 * sigma ** 2)) * 100.0
        video.append(frame)

    stacked = np.stack(video, axis=0)
    return cp.asarray(stacked)


def test_locate_gaussian_spots():
    num_frames = 10
    shape = (256, 256)
    spots = [
        (64.3, 64.8),
        (128.5, 32.2),
        (180.1, 200.4),
        (40.7, 180.6),
        (220.9, 120.1),
    ]

    video = _generate_gaussian_video(num_frames, shape, spots)
    features = locate(video, diameter=9, min_mass=10.0)

    assert len(features) == num_frames * len(spots)

    for frame in range(num_frames):
        frame_features = features[features["frame"] == frame]
        assert len(frame_features) == len(spots)
        coords = frame_features[["y", "x"]].to_pandas().to_numpy()
        for expected in spots:
            expected_vec = np.array(expected, dtype=np.float32)
            distances = np.linalg.norm(coords - expected_vec, axis=1)
            assert distances.min() < 0.1
