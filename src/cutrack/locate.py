"""GPU-accelerated feature finding utilities.

This module implements a `locate` routine similar to the one provided by
`trackpy`, but tailored for CuPy and RAPIDS data structures. The pipeline
performs a bandpass filter on each frame, finds local maxima on the GPU, and
refines the detected peaks to subpixel accuracy.
"""

from __future__ import annotations

from typing import List, Optional

import cupy as cp
import cudf
from cupy.scipy import ndimage
from numba import cuda


def _diameter_to_sigma(value: float) -> float:
    """Convert a diameter-like value into a Gaussian sigma.

    The heuristic matches the relationship used in TrackPy, where sigma is
    approximately the diameter divided by :math:`2\sqrt{2}`. For very small
    diameters the sigma is clamped to a reasonable minimum to avoid numerical
    issues.
    """

    sigma = float(value) / (2.0 * 2.0 ** 0.5)
    return max(sigma, 0.5)


def _gpu_bandpass(frame: cp.ndarray, lshort: float, llong: float) -> cp.ndarray:
    """Apply a bandpass filter to a 2-D CuPy array.

    Parameters
    ----------
    frame:
        A two-dimensional CuPy array representing the image to filter.
    lshort:
        The characteristic length scale of noise that should be suppressed.
    llong:
        The characteristic length scale of features that should be preserved.

    Returns
    -------
    cp.ndarray
        The filtered frame.
    """

    if frame.ndim != 2:
        raise ValueError("_gpu_bandpass expects a 2-D frame")

    short_sigma = _diameter_to_sigma(lshort)
    long_sigma = _diameter_to_sigma(llong)

    # A classical band-pass filter subtracts the low-pass image (long sigma)
    # from the high-pass image (short sigma).
    blurred_long = ndimage.gaussian_filter(frame, sigma=long_sigma)
    blurred_short = ndimage.gaussian_filter(frame, sigma=short_sigma)
    filtered = blurred_short - blurred_long
    return filtered


@cuda.jit
def _find_local_maxima_kernel(image: cp.ndarray, min_mass: float, mask: cp.ndarray) -> None:
    """Mark local maxima that are above ``min_mass`` in ``mask``.

    Each thread inspects one pixel and determines whether the pixel is strictly
    greater than its eight neighbours. Border pixels are ignored because the
    neighbourhood is incomplete.
    """

    y, x = cuda.grid(2)
    height = image.shape[0]
    width = image.shape[1]

    if y <= 0 or x <= 0 or y >= height - 1 or x >= width - 1:
        return

    center = image[y, x]
    if center < min_mass:
        return

    is_peak = True
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if dy == 0 and dx == 0:
                continue
            neighbour = image[y + dy, x + dx]
            if center <= neighbour:
                is_peak = False
                break
        if not is_peak:
            break

    if is_peak:
        mask[y, x] = True


def find_peaks_gpu(filtered_frame: cp.ndarray, min_mass: float) -> cp.ndarray:
    """Find local maxima in ``filtered_frame`` using a CUDA kernel."""

    if filtered_frame.ndim != 2:
        raise ValueError("find_peaks_gpu expects a 2-D frame")

    height, width = filtered_frame.shape
    mask = cp.zeros((height, width), dtype=cp.bool_)
    threadsperblock = (16, 16)
    blockspergrid_y = (height + threadsperblock[0] - 1) // threadsperblock[0]
    blockspergrid_x = (width + threadsperblock[1] - 1) // threadsperblock[1]
    blockspergrid = (blockspergrid_y, blockspergrid_x)

    _find_local_maxima_kernel[blockspergrid, threadsperblock](filtered_frame, min_mass, mask)
    cuda.synchronize()

    coords = cp.argwhere(mask)
    return coords.astype(cp.int32, copy=False)


@cuda.jit
def _refine_subpixel_kernel(
    frame: cp.ndarray,
    peaks: cp.ndarray,
    radius: int,
    extra: int,
    results: cp.ndarray,
) -> None:
    """CUDA kernel that computes centroid, mass, size, and eccentricity."""

    idx = cuda.grid(1)
    if idx >= peaks.shape[0]:
        return

    height = frame.shape[0]
    width = frame.shape[1]

    y0 = int(peaks[idx, 0])
    x0 = int(peaks[idx, 1])

    y_start = y0 - radius
    y_end = y0 + radius + extra
    x_start = x0 - radius
    x_end = x0 + radius + extra

    if y_start < 0:
        y_start = 0
    if x_start < 0:
        x_start = 0
    if y_end > height:
        y_end = height
    if x_end > width:
        x_end = width

    mass = 0.0
    y_sum = 0.0
    x_sum = 0.0

    for y in range(y_start, y_end):
        for x in range(x_start, x_end):
            value = float(frame[y, x])
            mass += value
            y_sum += value * float(y)
            x_sum += value * float(x)

    if mass <= 0.0:
        results[idx, 0] = float(y0)
        results[idx, 1] = float(x0)
        results[idx, 2] = 0.0
        results[idx, 3] = 0.0
        results[idx, 4] = 0.0
        return

    yc = y_sum / mass
    xc = x_sum / mass

    mu20 = 0.0
    mu02 = 0.0
    mu11 = 0.0

    for y in range(y_start, y_end):
        for x in range(x_start, x_end):
            value = float(frame[y, x])
            dy = float(y) - yc
            dx = float(x) - xc
            mu20 += value * dy * dy
            mu02 += value * dx * dx
            mu11 += value * dy * dx

    size = 0.0
    ecc = 0.0

    cov_yy = mu20 / mass
    cov_xx = mu02 / mass
    cov_xy = mu11 / mass

    moment_sum = cov_yy + cov_xx
    if moment_sum > 0.0:
        size = moment_sum ** 0.5

        diff = cov_yy - cov_xx
        root = (diff * diff + 4.0 * cov_xy * cov_xy) ** 0.5
        lambda1 = 0.5 * (moment_sum + root)
        lambda2 = 0.5 * (moment_sum - root)
        if lambda1 > 0.0 and lambda2 >= 0.0 and lambda2 <= lambda1:
            ratio = lambda2 / lambda1
            if ratio < 1.0:
                ecc = (1.0 - ratio) ** 0.5

    results[idx, 0] = yc
    results[idx, 1] = xc
    results[idx, 2] = mass
    results[idx, 3] = size
    results[idx, 4] = ecc


def _refine_subpixel_gpu(frame: cp.ndarray, peaks: cp.ndarray, diameter: int) -> cudf.DataFrame:
    """Refine integer peak coordinates to subpixel precision.

    Parameters
    ----------
    frame:
        Raw 2-D CuPy frame.
    peaks:
        CuPy array of integer coordinates returned by :func:`find_peaks_gpu`.
    diameter:
        The edge length of the window used for centroiding.

    Returns
    -------
    cudf.DataFrame
        A dataframe with columns ``y``, ``x``, ``mass``, ``size``, and ``ecc``.
    """

    if peaks.size == 0:
        return cudf.DataFrame({col: [] for col in ["y", "x", "mass", "size", "ecc"]})

    diameter = int(diameter)
    radius = diameter // 2
    extra = 1 if diameter % 2 else 0

    results = cp.zeros((peaks.shape[0], 5), dtype=cp.float32)

    threadsperblock = 128
    blockspergrid = (peaks.shape[0] + threadsperblock - 1) // threadsperblock
    _refine_subpixel_kernel[blockspergrid, threadsperblock](frame, peaks, radius, extra, results)
    cuda.synchronize()

    columns = {
        "y": cudf.Series(results[:, 0]),
        "x": cudf.Series(results[:, 1]),
        "mass": cudf.Series(results[:, 2]),
        "size": cudf.Series(results[:, 3]),
        "ecc": cudf.Series(results[:, 4]),
    }
    return cudf.DataFrame(columns)


def locate(
    raw_frames: cp.ndarray,
    diameter: int,
    min_mass: Optional[float] = None,
) -> cudf.DataFrame:
    """Locate bright features in a stack of GPU-resident frames.

    Parameters
    ----------
    raw_frames:
        A three-dimensional CuPy array with dimensions ``(frame, y, x)``.
    diameter:
        The size of the square window used for centroiding and peak refinement.
    min_mass:
        Optional lower bound on the filtered intensity required for a pixel to
        be considered a valid peak. Defaults to zero if not provided.

    Returns
    -------
    cudf.DataFrame
        A dataframe containing columns ``y``, ``x``, ``mass``, ``size``, ``ecc``,
        and ``frame`` summarising the located features.
    """

    if raw_frames.ndim != 3:
        raise ValueError("raw_frames must have shape (n_frames, height, width)")

    min_mass = 0.0 if min_mass is None else float(min_mass)

    all_features: List[cudf.DataFrame] = []

    for frame_index in range(raw_frames.shape[0]):
        frame = raw_frames[frame_index]
        filtered = _gpu_bandpass(frame, lshort=float(diameter) / 2.0, llong=float(diameter))
        peaks = find_peaks_gpu(filtered, min_mass)

        if peaks.size == 0:
            continue

        refined = _refine_subpixel_gpu(frame, peaks, diameter)
        if len(refined) == 0:
            continue

        refined = refined.assign(frame=frame_index)
        all_features.append(refined)

    if not all_features:
        return cudf.DataFrame(columns=["y", "x", "mass", "size", "ecc", "frame"])

    features = cudf.concat(all_features, ignore_index=True)
    return features[["y", "x", "mass", "size", "ecc", "frame"]]


__all__ = ["locate"]
