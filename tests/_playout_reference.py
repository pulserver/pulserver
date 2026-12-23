"""Reference trajectory from the gradients and RF centres of a played IR cache."""

from pathlib import Path

import numpy as np

from pulserver import ir

_EXCITATION = 1
_REFOCUSING = 2


def trajectory(seq_path, cache_ext=".pseg", *, rotation=None):
    """Integrate executed gradient waveforms along physical axes, including NOROT."""
    played = ir.playout(Path(seq_path), waveforms=True, cache_ext=cache_ext)["blocks"]
    turn = np.eye(3) if rotation is None else np.asarray(rotation, float)
    span = played["gradient_span"]
    corners = played["gradient_time_us"].astype(float)
    values = played["gradient_waveform_hz_per_m"].astype(float)
    subsequence = -1
    readouts = []
    for block in range(played["duration_us"].size):
        if played["subsequence"][block] != subsequence:
            subsequence = played["subsequence"][block]
            unbroken = np.zeros(3)
            origin = None
        rotation = turn if played["rotate"][block] else np.eye(3)
        waves = [
            (corners[slice(*span[block, axis])], values[slice(*span[block, axis])])
            for axis in range(3)
        ]
        use = played["rf_use"][block]
        if played["rf_amp_hz"][block] != 0.0 and use in (_EXCITATION, _REFOCUSING):
            centre = float(played["rf_center_us"][block])
            at_centre = _k(unbroken, rotation, waves, np.array([centre]))[:, 0]
            if use == _EXCITATION:
                origin = at_centre
            elif origin is not None:
                origin = 2.0 * at_centre - origin
        if played["adc"][block]:
            opened = 1e-3 * float(played["adc_dwell_ns"][block])
            since = opened * (np.arange(played["adc_samples"][block]) + 0.5)
            sampled_us = float(played["adc_delay_us"][block]) + since
            k = _k(unbroken, rotation, waves, sampled_us)
            readouts.append(k - (origin[:, None] if origin is not None else 0.0))
        unbroken = _k(
            unbroken, rotation, waves, np.array([float(played["duration_us"][block])])
        )[:, 0]
    return readouts


def _k(
    start: np.ndarray,
    rotation: np.ndarray,
    waves: list[tuple[np.ndarray, np.ndarray]],
    times_us: np.ndarray,
) -> np.ndarray:
    """Return k at times from a block's start: ``start`` plus the rotated gradient areas."""
    areas = np.stack([_area(t, g, times_us) for t, g in waves])
    return start[:, None] + 1e-6 * (rotation @ areas)


def _area(times: np.ndarray, values: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Return the integral of the piecewise-linear waveform through ``(times, values)`` up to each of ``at``.

    Zero before the first corner and constant after the last. ``values`` may
    hold several waveforms through the same times, ``(..., corners)``; the
    result is then ``(..., at)``.
    """
    at = np.asarray(at, dtype=float)
    if times.size == 0:
        return np.zeros((*values.shape[:-1], *at.shape))
    steps = np.diff(times)
    cumulative = np.cumsum(0.5 * (values[..., 1:] + values[..., :-1]) * steps, axis=-1)
    cumulative = np.concatenate(
        [np.zeros((*values.shape[:-1], 1)), cumulative], axis=-1
    )
    inside = (at > times[0]) & (at < times[-1])
    area = np.where(at >= times[-1], cumulative[..., -1:], 0.0)
    j = np.searchsorted(times, at[inside], side="right") - 1
    elapsed = at[inside] - times[j]
    width = np.where(steps[j] > 0.0, steps[j], 1.0)
    slope = (values[..., j + 1] - values[..., j]) / width
    area[..., inside] = (
        cumulative[..., j] + values[..., j] * elapsed + 0.5 * slope * elapsed**2
    )
    return area
