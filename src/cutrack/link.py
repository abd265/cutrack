"""GPU-assisted particle linking utilities."""

from __future__ import annotations

from typing import Dict, List

import cupy as cp
import cudf
from cuml.neighbors import NearestNeighbors


def _empty_links() -> cudf.DataFrame:
    return cudf.DataFrame({
        "index_frame1": cudf.Series([], dtype="int64"),
        "index_frame2": cudf.Series([], dtype="int64"),
        "distance": cudf.Series([], dtype="float32"),
    })


def _find_candidate_links(
    frame1_features: cudf.DataFrame,
    frame2_features: cudf.DataFrame,
    search_range: float,
) -> cudf.DataFrame:
    """Use cuML to find nearest neighbours between two frames."""

    if len(frame1_features) == 0 or len(frame2_features) == 0:
        return _empty_links()

    frame1 = frame1_features.reset_index().rename(columns={"index": "index_frame1"})
    frame2 = frame2_features.reset_index().rename(columns={"index": "index_frame2"})

    nn = NearestNeighbors(n_neighbors=1, algorithm="brute")
    nn.fit(frame2[["y", "x"]])
    distances, indices = nn.kneighbors(frame1[["y", "x"]])

    def _to_cupy(array) -> cp.ndarray:
        """Convert cuML outputs to CuPy regardless of their container type."""

        if hasattr(array, "to_output"):
            return array.to_output("cupy")
        if hasattr(array, "to_cupy"):
            return array.to_cupy()
        return cp.asarray(array)

    distances_arr = _to_cupy(distances).reshape(-1)
    indices_arr = _to_cupy(indices).astype(cp.int64, copy=False).reshape(-1)

    frame1_indices = frame1["index_frame1"].to_cupy().astype(cp.int64, copy=False)
    frame2_indices = frame2["index_frame2"].to_cupy().astype(cp.int64, copy=False)

    # cuML uses ``-1`` to signal that no neighbour was found within the
    # configured radius. Filter those entries out before gathering indices.
    valid_mask = indices_arr >= 0
    if not cp.all(valid_mask).item():
        distances_arr = distances_arr[valid_mask]
        indices_arr = indices_arr[valid_mask]
        frame1_indices = frame1_indices[valid_mask]

    if distances_arr.size == 0:
        return _empty_links()

    index_frame2 = frame2_indices[indices_arr]

    candidates = cudf.DataFrame({
        "index_frame1": cudf.Series(frame1_indices, dtype="int64"),
        "index_frame2": cudf.Series(index_frame2, dtype="int64"),
        "distance": cudf.Series(distances_arr, dtype="float32"),
    })

    if search_range is not None:
        candidates = candidates[candidates["distance"] <= float(search_range)]

    if len(candidates) == 0:
        return _empty_links()

    return candidates


def _resolve_collisions(candidates: cudf.DataFrame) -> cudf.DataFrame:
    """Resolve multiple matches to the same target by keeping the closest."""

    if len(candidates) == 0:
        return candidates

    sorted_candidates = candidates.sort_values("distance")
    return sorted_candidates.drop_duplicates(subset="index_frame2", keep="first")


def link(
    features: cudf.DataFrame,
    search_range: float,
    memory: int = 0,
) -> cudf.DataFrame:
    """Link detected features into particle trajectories.

    Parameters
    ----------
    features:
        Output dataframe from :func:`cutrack.locate` containing at least ``y``,
        ``x``, and ``frame`` columns.
    search_range:
        Maximum displacement between subsequent frames that is considered for
        linking, measured in pixels.
    memory:
        Number of consecutive frames that a particle is allowed to vanish while
        still being eligible for linking. A value of zero disables the memory
        mechanism.

    Returns
    -------
    cudf.DataFrame
        The same dataframe as ``features`` with an additional ``particle`` column
        containing integer identifiers for each trajectory.
    """

    if "frame" not in features.columns or "y" not in features.columns or "x" not in features.columns:
        raise ValueError("features must contain 'frame', 'y', and 'x' columns")

    search_range = float(search_range)
    memory = int(memory)

    result = features.sort_values("frame").reset_index(drop=True)
    result["particle"] = -1

    frames = result["frame"].unique().to_pandas().tolist()
    frames.sort()

    next_particle_id = 0
    active_particles: Dict[int, int] = {}
    memory_tracks: Dict[int, Dict[str, float]] = {}

    for i, frame in enumerate(frames):
        frame_df = result[result["frame"] == frame]
        current_indices = frame_df.index.to_pandas().tolist()
        matched_current = set()
        new_active: Dict[int, int] = {}

        if i == 0:
            for idx in current_indices:
                result.loc[idx, "particle"] = next_particle_id
                new_active[next_particle_id] = idx
                next_particle_id += 1
            active_particles = new_active
            continue

        # Increment memory age and drop expired tracks
        if memory > 0:
            expired: List[int] = []
            for particle_id, info in memory_tracks.items():
                info["age"] += 1
                if info["age"] > memory:
                    expired.append(particle_id)
            for particle_id in expired:
                del memory_tracks[particle_id]

        # 1. Attempt to link active particles from the previous frame
        prev_indices = list(active_particles.values())
        if prev_indices:
            prev_df = result.loc[prev_indices, ["y", "x"]]
            candidates = _find_candidate_links(prev_df, frame_df, search_range)
            candidates = _resolve_collisions(candidates)

            matched_prev = set()
            for row in candidates.to_pandas().itertuples(index=False):
                src_idx = int(row.index_frame1)
                dst_idx = int(row.index_frame2)
                particle_id = int(result.loc[src_idx, "particle"])
                if dst_idx in matched_current:
                    continue
                result.loc[dst_idx, "particle"] = particle_id
                matched_current.add(dst_idx)
                matched_prev.add(src_idx)
                new_active[particle_id] = dst_idx

            if memory > 0:
                for particle_id, src_idx in active_particles.items():
                    if src_idx not in matched_prev:
                        info = {
                            "y": float(result.loc[src_idx, "y"]),
                            "x": float(result.loc[src_idx, "x"]),
                            "age": 0,
                        }
                        memory_tracks[particle_id] = info

        # 2. Try to resurrect tracks from memory
        if memory > 0 and memory_tracks:
            remaining_indices = [idx for idx in current_indices if idx not in matched_current]
            if remaining_indices:
                memory_df = cudf.DataFrame({
                    "particle_id": cudf.Series(list(memory_tracks.keys()), dtype="int64"),
                    "y": cudf.Series([info["y"] for info in memory_tracks.values()]),
                    "x": cudf.Series([info["x"] for info in memory_tracks.values()]),
                }).set_index("particle_id")
                target_df = frame_df.loc[remaining_indices, ["y", "x"]]
                candidates = _find_candidate_links(memory_df, target_df, search_range)
                candidates = _resolve_collisions(candidates)

                resurrected: List[int] = []
                for row in candidates.to_pandas().itertuples(index=False):
                    particle_id = int(row.index_frame1)
                    dst_idx = int(row.index_frame2)
                    if dst_idx in matched_current:
                        continue
                    result.loc[dst_idx, "particle"] = particle_id
                    matched_current.add(dst_idx)
                    new_active[particle_id] = dst_idx
                    resurrected.append(particle_id)

                for particle_id in resurrected:
                    if particle_id in memory_tracks:
                        del memory_tracks[particle_id]

        # 3. Assign new particle IDs to remaining features
        for idx in current_indices:
            if idx in matched_current:
                continue
            result.loc[idx, "particle"] = next_particle_id
            new_active[next_particle_id] = idx
            next_particle_id += 1

        active_particles = new_active

    return result


__all__ = ["link", "_find_candidate_links"]
