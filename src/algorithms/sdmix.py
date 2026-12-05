"""Paper Eq. 4/5 and official clipped softmax-margin loss; source-only extensions.

Reference: microsoft/robustlearn a9a986f1720569015cff7a48d7f59fe22675e142.
The official loss is MIT licensed (Microsoft Corporation); its numerical rule is
reimplemented here with explicit device, missing-class and finite-value handling.
"""

import torch
from torch.nn import functional as F

METHODS = ('erm', 'mixup', 'semantic_mixup', 'margin_mixup', 'sdmix', 'sdmix_a', 'sdmix_b', 'sdmix_ab')
SEMANTIC = ('semantic_mixup', 'sdmix', 'sdmix_a', 'sdmix_b', 'sdmix_ab')
MARGIN = ('margin_mixup', 'sdmix', 'sdmix_a', 'sdmix_b', 'sdmix_ab')


def semantic_weights(lam, first, second):
    lam = torch.as_tensor(lam, dtype=first.dtype, device=first.device)
    if (not torch.isfinite(first).all() or not torch.isfinite(second).all() or
            not torch.isfinite(lam).all() or (first < 0).any() or (second < 0).any() or
            (lam < 0).any() or (lam > 1).any()):
        raise ValueError('Semantic radii must be finite/nonnegative; lambda must be in [0,1]')
    scale = torch.maximum(first, second).clamp_min(torch.finfo(first.dtype).tiny)
    a, b = lam * (first / scale), (1 - lam) * (second / scale)
    denominator = a + b
    weight = torch.where(denominator > 0, a / denominator.clamp_min(torch.finfo(first.dtype).tiny), lam)
    return weight.detach()


@torch.no_grad()
def class_radii(features, labels, domain, *, domains, classes, robust=False,
                quantile=.9, shrink=10., previous=None, momentum=.8):
    """Full source-training centroid distances, never per-batch maxima of means."""
    if (len(features) == 0 or not torch.isfinite(features).all() or
            not 0 < quantile <= 1 or shrink < 0 or not 0 <= momentum < 1):
        raise ValueError('Invalid radius inputs or smoothing parameters')
    pooled = []
    global_radius = (features - features.mean(0)).norm(dim=1).max()
    for c in range(classes):
        z = features[labels == c]
        distances = (z - z.mean(0)).norm(dim=1) if len(z) else None
        pooled.append((torch.quantile(distances, quantile) if robust else distances.max())
                      if len(z) else global_radius)
    result = features.new_empty(domains, classes)
    for d in range(domains):
        for c in range(classes):
            z = features[(domain == d) & (labels == c)]
            if len(z):
                distances = (z - z.mean(0)).norm(dim=1)
                radius = torch.quantile(distances, quantile) if robust else distances.max()
                if robust:
                    weight = len(z) / (len(z) + shrink)
                    radius = weight * radius + (1 - weight) * pooled[c]
            else:
                radius = pooled[c]
            result[d, c] = radius
    if robust and previous is not None:
        result = momentum * previous + (1 - momentum) * result
    return result.detach()


def pair_indices(labels, domains, anchors, *, balanced=False,
                 same_class_probability=.5, generator=None):
    """Baseline: empirical cross-domain pool. B: uniform domain then class."""
    device = anchors.device
    y, d, anchors = labels.cpu(), domains.cpu(), anchors.cpu()
    unique = torch.unique(d)
    if len(unique) < 2 or not 0 <= same_class_probability <= 1:
        raise ValueError('Pairing requires >=2 source domains and a valid class probability')
    result = torch.empty_like(anchors)
    pools = {int(domain): torch.where(d != domain)[0] for domain in unique}
    domain_pools = {int(domain): torch.where(d == domain)[0] for domain in unique}
    for k, i in enumerate(anchors.tolist()):
        pool = pools[int(d[i])]
        if balanced:
            choices = unique[unique != d[i]]
            chosen = choices[torch.randint(len(choices), (), generator=generator)]
            pool = domain_pools[int(chosen)]
            same = bool(torch.rand((), generator=generator) < same_class_probability)
            classes = torch.unique(y[pool])
            possible = classes[classes == y[i]] if same else classes[classes != y[i]]
            if len(possible) == 0:
                possible = classes
            chosen_class = possible[torch.randint(len(possible), (), generator=generator)]
            pool = pool[y[pool] == chosen_class]
        result[k] = pool[torch.randint(len(pool), (), generator=generator)]
    return result.to(device)


def large_margin_loss(logits, labels, features, *, gamma=1., top_k=2, epsilon=1e-8):
    """Official avg_top_k, L2 dual norm and detached denominator (not CE+hinge).

    The clipped loss may be negative, as in the author implementation.
    """
    if gamma <= 0 or not 1 <= top_k < logits.shape[1]:
        raise ValueError('Positive margin and 1 <= top_k < number of classes required')
    prob = logits.softmax(1)
    correct = prob.gather(1, labels[:, None])
    other = prob.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), -torch.inf)
    gap = correct - other.topk(top_k, dim=1).values
    norms = []
    for k in range(top_k):
        gradient, = torch.autograd.grad(gap[:, k].sum(), features, retain_graph=True)
        norms.append(gradient.flatten(1).norm(p=2, dim=1))
    norm = torch.stack(norms, 1).detach()
    distance = (gap / (norm + epsilon)).mean(1)
    return (gamma - distance.clamp_min(-3 * gamma)).relu() - gamma


def mixed_loss(model, x, y, domain, partner, *, lam, radii, method,
               anchors=None, gamma=1., top_k=2):
    if method not in METHODS:
        raise ValueError(f'Unknown method: {method}')
    anchors = torch.arange(len(x), device=x.device) if anchors is None else anchors
    first, second = y[anchors], y[partner]
    if method == 'erm':
        return F.cross_entropy(model(x[anchors]), first), {'mixed': False}
    mixed = lam * x[anchors] + (1 - lam) * x[partner]
    features = model.features(mixed)
    logits = model.classifier(features)
    weight = (semantic_weights(lam, radii[domain[anchors], first], radii[domain[partner], second])
              if method in SEMANTIC else torch.full_like(first, lam, dtype=x.dtype))
    if method in MARGIN:
        a = large_margin_loss(logits, first, features, gamma=gamma, top_k=top_k)
        b = large_margin_loss(logits, second, features, gamma=gamma, top_k=top_k)
    else:
        a, b = F.cross_entropy(logits, first, reduction='none'), F.cross_entropy(logits, second, reduction='none')
    return (weight * a + (1 - weight) * b).mean(), {'mixed': True, 'mean_semantic_weight': float(weight.mean())}
