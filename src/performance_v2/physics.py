"""Fixed single-window physical operators; no labels or population adaptation."""

import numpy as np
import torch


def representation(x, kind):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != 3 or x.shape[2] < 1 or not np.isfinite(x).all():
        raise ValueError('Expected finite physical acceleration [N,3,T]')
    if kind == 'raw':
        return x.copy()
    gravity = np.broadcast_to(x.mean(2, keepdims=True), x.shape)
    motion = x - gravity
    if kind == 'gravity_motion':
        return np.concatenate((gravity, motion), axis=1)
    if kind != 'invariant':
        raise ValueError('Unknown physical representation')
    # Window mean is a proxy, not a calibrated measurement of gravity.
    unit = gravity / np.maximum(np.linalg.norm(gravity, axis=1, keepdims=True), 1e-6)
    parallel = (motion * unit).sum(1, keepdims=True)
    perpendicular = np.linalg.norm(motion - parallel * unit, axis=1, keepdims=True)
    return np.concatenate((np.linalg.norm(x, axis=1, keepdims=True), parallel, perpendicular), 1)


def rotations(count, generator):
    """Haar SO(3) via Gaussian QR, correcting QR signs and determinant."""
    q, r = torch.linalg.qr(torch.randn(count, 3, 3, generator=generator))
    signs = torch.diagonal(r, dim1=1, dim2=2).sign()
    q = q * signs[:, None, :]
    q[:, :, -1] *= torch.linalg.det(q)[:, None]
    return q


def stress_matrices():
    return {name: np.asarray(values, dtype=np.float32) for name, values in {
        'identity': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        'z90': [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        'x90': [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        'cycle_xyz': [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
        'flip_xy': [[-1, 0, 0], [0, -1, 0], [0, 0, 1]]}.items()}
