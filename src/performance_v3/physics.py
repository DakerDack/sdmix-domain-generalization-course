"""Fixed single-window motion/posture views and one local-gravity-axis augmentation."""
import numpy as np
import torch

from src.performance_v2.physics import representation


def physical_view(x, kind, cfg):
    raw = representation(x, 'raw')  # shared finite/shape validation
    if kind in ('raw', 'invariant'):
        return representation(raw, kind)
    if kind not in ('hybrid', 'invariant_aux'):
        raise ValueError('Unknown preregistered physical view')
    p = cfg['model']
    gravity = raw.mean(2, keepdims=True)
    norm = np.linalg.norm(gravity, axis=1, keepdims=True)
    reliable = norm >= p['gravity_reliability_threshold_m_s2']
    divisor = np.maximum(norm, p['gravity_epsilon_m_s2'])
    motion = raw - gravity
    invariant = representation(raw, 'invariant')
    rms = np.sqrt(np.mean(np.sum(motion**2, axis=1, keepdims=True), axis=2, keepdims=True))
    gate = reliable / (1 + (rms / (p['static_gate_motion_ratio'] * divisor))**2)
    if kind == 'hybrid':
        pose = np.concatenate((gravity / divisor,
                               np.clip(motion.std(2, keepdims=True) / divisor, 0, p['posture_std_ratio_clip'])), 1)
    else:
        a, parallel, perpendicular = np.split(invariant, 3, axis=1)
        pose = np.concatenate((a.mean(2, keepdims=True), a.std(2, keepdims=True),
                               np.sqrt((parallel**2).mean(2, keepdims=True)), parallel.mean(2, keepdims=True),
                               perpendicular.mean(2, keepdims=True), perpendicular.std(2, keepdims=True)), 1)
        pose = np.clip(pose / 9.80665, -2, 2)
    pose = np.where(reliable, pose, 0)
    static = np.broadcast_to(np.concatenate((pose, gate), 1), (len(raw), 7, raw.shape[2]))
    return np.concatenate((invariant, static), 1).astype(np.float32)


def limited_rotation(x, generator, cfg):
    raw = representation(x, 'raw')
    p = cfg['model']
    t = torch.from_numpy(raw)
    g = t.mean(2)
    norm = g.norm(dim=1, keepdim=True)
    u = g / norm.clamp_min(p['gravity_epsilon_m_s2'])
    angle = (torch.rand(len(t), generator=generator) * 2 - 1) * (p['local_gravity_yaw_max_degrees'] * np.pi / 180)
    angle = torch.where(norm[:, 0] >= p['gravity_reliability_threshold_m_s2'], angle, 0.)
    skew = torch.zeros(len(t), 3, 3)
    skew[:, 0, 1], skew[:, 0, 2] = -u[:, 2], u[:, 1]
    skew[:, 1, 0], skew[:, 1, 2] = u[:, 2], -u[:, 0]
    skew[:, 2, 0], skew[:, 2, 1] = -u[:, 1], u[:, 0]
    cosine, sine = angle.cos()[:, None, None], angle.sin()[:, None, None]
    q = cosine * torch.eye(3)[None] + (1-cosine) * u[:, :, None] * u[:, None, :] + sine * skew
    return (q @ t).numpy(), q.numpy()
