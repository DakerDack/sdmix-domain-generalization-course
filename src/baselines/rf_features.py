"""Fixed per-window features for the Stage A traditional source baseline."""

import numpy as np

TIME_NAMES = ('mean', 'std', 'rms', 'min', 'max', 'iqr', 'mean_abs_step')


def feature_names(edges):
    spectral = ('peak_hz', 'spectral_entropy') + tuple(f'power_fraction_{a:g}_{b:g}hz' for a, b in zip(edges, edges[1:]))
    return [f'{axis}_{name}' for axis in 'xyz' for name in (*TIME_NAMES, *spectral)]


def extract_features(x, *, hz, edges):
    """Use each already standardized window independently, with no fitted feature state."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (3, 64) or not np.isfinite(x).all():
        raise ValueError('RF requires finite [N,3,64] standardized windows')
    if edges[0] != 0 or edges[-1] != hz / 2 or np.any(np.diff(edges) <= 0):
        raise ValueError('Spectral bands must partition the positive frequencies through Nyquist')
    mean = x.mean(axis=-1)
    quartiles = np.quantile(x, (0.25, 0.75), axis=-1)
    values = [mean, x.std(axis=-1), np.sqrt((x * x).mean(axis=-1)), x.min(axis=-1), x.max(axis=-1),
              quartiles[1] - quartiles[0], np.abs(np.diff(x, axis=-1)).mean(axis=-1)]

    centered = x - mean[..., None]
    freq = np.fft.rfftfreq(x.shape[-1], d=1 / hz)[1:]
    power = np.abs(np.fft.rfft(centered * np.hanning(x.shape[-1]), axis=-1)[..., 1:]) ** 2
    power[..., :-1] *= 2  # one-sided spectrum, excluding DC and accounting for the single Nyquist bin
    total = power.sum(axis=-1, keepdims=True)
    fractions = np.divide(power, total, out=np.zeros_like(power), where=total > 0)
    dominant = np.where(total[..., 0] > 0, freq[power.argmax(axis=-1)], 0)
    log_fraction = np.log(fractions, out=np.zeros_like(fractions), where=fractions > 0)
    entropy = -(fractions * log_fraction).sum(axis=-1) / np.log(len(freq))
    values.extend([dominant, entropy])
    for i, (left, right) in enumerate(zip(edges, edges[1:])):
        mask = (freq >= left) & ((freq <= right) if i == len(edges) - 2 else (freq < right))
        values.append(fractions[..., mask].sum(axis=-1))
    features = np.stack(values, axis=-1).reshape(len(x), len(feature_names(edges))).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError('Non-finite RF features')
    return features
