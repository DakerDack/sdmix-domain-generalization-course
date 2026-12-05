"""Source-training-domain covariance alignment, adapted from Deep CORAL Eq. 1.

Sun & Saenko, 2016, https://arxiv.org/abs/1607.01719 .
This course DG variant never aligns to target or source-validation features.
"""

from itertools import combinations
import math

import torch
from torch.nn import functional as F


def coral_penalty(features, domains):
    """Mean ||C_i-C_j||_F^2/(4*d^2), with unbiased per-domain covariance.

    Domains with fewer than two batch samples contribute no covariance. Fewer
    than two valid domains (including an empty batch) gives differentiable zero.
    Singular covariances need no inverse and remain valid.
    """
    if (features.ndim != 2 or features.shape[1] == 0 or not features.is_floating_point() or
            domains.shape != (len(features),) or domains.dtype != torch.long or
            features.device != domains.device or not torch.isfinite(features).all()):
        raise ValueError('CORAL requires finite [N,D] floating features and aligned int64 source domain IDs')
    covariances = []
    for domain in torch.unique(domains):
        group = features[domains == domain]
        if len(group) < 2:
            continue
        centered = group - group.mean(0)
        covariances.append(centered.T @ centered / (len(group) - 1))
    if len(covariances) < 2:
        return features.sum() * 0
    pairs = [(a - b).square().sum() / (4 * features.shape[1] ** 2)
             for a, b in combinations(covariances, 2)]
    return torch.stack(pairs).mean()


def coral_loss(model, x, labels, domains, weight):
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('CORAL alignment weight must be finite and nonnegative')
    features = model.features(x)
    classification = F.cross_entropy(model.classifier(features), labels)
    penalty = coral_penalty(features, domains)
    valid = int((torch.unique(domains, return_counts=True)[1] >= 2).sum())
    return classification + weight * penalty, {
        'classification_loss': float(classification.detach()), 'coral_penalty': float(penalty.detach()),
        'valid_source_domains': valid, 'valid_source_pairs': valid * (valid - 1) // 2}
