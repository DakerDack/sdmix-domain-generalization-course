"""One post-delivery source validation experiment. No cross-dataset prediction."""
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from src.course_sprint.run import (PUBLIC, ROOT, PLAN_SHA, load, plan, sha,
                                   source_object, write)
from src.data.preprocess import TRAIN, VALID
from src.models.cnn import ActivityCNN
from src.training.run import predict, provenance

CONFIG = Path('configs/course_sprint/mount_probe_v1.json')
HASH = 'aa3c217a1293bf15f2fd03f7267fd2d59d676f48fd45c2eaf417f98d887d957f'


def rotations():
    group = [np.eye(3)]
    for order in permutations(range(3)):
        for signs in product([-1, 1], repeat=3):
            r = np.eye(3)[list(order)] * np.array(signs)[:, None]
            if np.linalg.det(r) > 0 and not np.array_equal(r, group[0]):
                group.append(r)
    return np.array(group)


def descriptor(x):
    x = x.astype(np.float64)
    mean = x.mean(axis=2)
    centered = x - mean[:, :, None]
    values, vectors = np.linalg.eigh(centered @ centered.transpose(0, 2, 1) / x.shape[2])
    root = (vectors * np.sqrt(values.clip(min=0))[:, None, :]) @ vectors.transpose(0, 2, 1)
    return np.column_stack([mean, root.reshape(len(x), 9)])


def reference(x, users, quantile):
    z = descriptor(x)
    distances = np.empty(len(z))
    for user in np.unique(users):
        mask = users == user
        distances[mask] = cKDTree(z[~mask]).query(z[mask])[0]
    return cKDTree(z), float(np.quantile(distances, quantile))


def correct(x, tree, threshold, group):
    z = descriptor(x)
    ids = np.zeros(len(x), dtype=int)
    outside = tree.query(z)[0] > threshold
    if outside.any():
        z = z[outside]
        mean = z[:, :3]
        root = z[:, 3:].reshape(-1, 3, 3)
        distances = []
        for r in group:
            rotated = np.column_stack([mean @ r.T, (r @ root @ r.T).reshape(len(z), 9)])
            distances.append(tree.query(rotated)[0])
        ids[outside] = np.argmin(distances, axis=0)
    return group[ids] @ x, ids


def restore(source, method, seed, norm, contract):
    direction, = [d for d in contract['directions'] if d.split('_to_')[0] == source]
    path = Path(direction) / method / str(seed)
    archive = json.loads((PUBLIC/'fits'/path/'result.json').read_text(encoding='utf8'))
    weights = ROOT/'fits'/path/'best.pt'
    if sha(weights) != archive['checkpoint_sha256']:
        raise ValueError(f'Weight mismatch: {path}')
    ck = torch.load(weights, weights_only=True, map_location='cpu')
    if (ck['direction'], ck['method'], ck['seed'], ck['best_epoch']) != (
            contract['engine_aliases'][direction], method, seed, archive['best']['epoch']):
        raise ValueError(f'Wrong source or checkpoint: {path}')
    saved = ck['normalization']
    if (saved != archive['normalization'] or saved['fit_subjects'] != list(norm.fit_subjects)
            or saved['train_windows'] != norm.n_windows
            or not np.array_equal(norm.mean, saved['mean'])
            or not np.array_equal(norm.scale, saved['scale'])):
        raise ValueError(f'Normalizer mismatch: {path}')
    model = ActivityCNN()
    model.load_state_dict(ck['model'])
    return model.eval(), archive


def infer(model, raw, norm, cfg, valid, users):
    x = ((raw - norm.mean[None, :, None]) / norm.scale[None, :, None]).astype(np.float32)
    preds = predict(model, torch.from_numpy(np.ascontiguousarray(x)), cfg['batch_size'])
    cm = {}
    for u in users:
        mask = valid.metadata.subject_id.to_numpy() == u
        cm[u] = np.bincount(valid.y[mask]*6 + preds[mask], minlength=36).reshape(6, 6).tolist()
    return cm


def metrics(cms):
    c = np.asarray(cms, float)
    tp = c.diagonal(axis1=-2, axis2=-1)
    support = c.sum(-1)
    if np.any(support == 0):
        raise ValueError('All validation subjects must cover six classes')
    f1 = (2*tp/(support+c.sum(-2))).mean(-1)
    # seed x rotation x user, never pool windows across people
    per_seed = f1.mean(axis=(1, 2))
    return dict(mean=float(per_seed.mean()), sd=float(per_seed.std(ddof=1)),
                seeds=per_seed.tolist(), recall=(tp/support).mean(axis=(0, 1, 2)).tolist())


def summarize(rows, cfg):
    summary = {}
    for method in cfg['methods']:
        table = {}
        for condition in ['clean', 'discrete', 'continuous']:
            subset = [row for row in rows if row['condition'] == condition]
            item = {}
            for arm in ['raw', 'corrected']:
                item[arm] = metrics([[list(row[arm][f'{method}_{s}'].values()) for row in subset]
                                     for s in cfg['seeds']])
            diff = np.subtract(item['corrected']['seeds'], item['raw']['seeds'])
            item['gain'] = float(diff.mean())
            item['positive_seeds'] = int((diff > 0).sum())
            if condition == 'clean':
                item['pass'] = item['gain'] >= -cfg['max_clean_loss']
            else:
                item['pass'] = (item['gain'] >= cfg['min_gain']
                                and item['positive_seeds'] >= cfg['min_positive_seeds']
                                and min(item['corrected']['recall']) >= cfg['min_recall'])
            table[condition] = item
        summary[method] = table
    return summary


def main():
    if sha(CONFIG) != HASH:
        raise ValueError('Changed probe plan')
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    contract = plan()
    info = provenance()
    if cfg['plan_sha256'] != PLAN_SHA or info['working_tree_dirty']:
        raise ValueError('Check original plan and commit before execution')
    out = ROOT/'mount_probe_v1'
    out.mkdir(exist_ok=False)
    torch.set_num_threads(contract['training']['threads'])
    torch.use_deterministic_algorithms(True)
    group = rotations()
    continuous = Rotation.random(cfg['continuous_count'],
                                 random_state=np.random.default_rng(cfg['rotation_seed'])).as_matrix()
    states = {}
    for name in cfg['sources']:
        source = source_object(name, load(name))
        valid = source.partition(VALID)
        users = source.split.validation
        norm = source.fit_normalizer()
        models, receipts = {}, {}
        for method, seed in product(cfg['methods'], cfg['seeds']):
            key = f'{method}_{seed}'
            model, archive = restore(name, method, seed, norm, contract)
            cm = infer(model, valid.X, norm, contract['training'], valid, users)
            if cm != {k: v['confusion'] for k, v in archive['by_source_subject'].items()}:
                raise ValueError(f'Source replay failed: {name}/{key}')
            models[key] = model
            receipts[key] = archive['checkpoint_sha256']
        states[name] = (source.partition(TRAIN), valid, norm, users, models, receipts)
        print(name, 'clean replay OK', len(models), flush=True)

    result = dict(config_sha256=HASH, provenance=info, code_sha256=sha(__file__),
                  classes=contract['labels'], sources={}, gate=True)
    for name, (train, valid, norm, users, models, receipts) in states.items():
        start = perf_counter()
        tree, threshold = reference(train.X, train.metadata.subject_id.to_numpy(), cfg['quantile'])
        prep = perf_counter()-start
        rows = []
        for condition, matrices in [('clean', group[:1]), ('discrete', group[1:]), ('continuous', continuous)]:
            for rotation in matrices:
                x = rotation @ valid.X.astype(float)
                start = perf_counter()
                corrected, ids = correct(x, tree, threshold, group)
                row = dict(condition=condition, rotation=rotation.tolist(),
                           changed=float(np.mean(ids != 0)), correction_seconds=perf_counter()-start)
                for arm, raw in [('raw', x), ('corrected', corrected)]:
                    start = perf_counter()
                    row[arm] = {k: infer(m, raw, norm, contract['training'], valid, users)
                                for k, m in models.items()}
                    row[arm+'_seconds'] = perf_counter()-start
                rows.append(row)
            print(name, condition, len(matrices), flush=True)
        summary = summarize(rows, cfg)
        passed = all(v['pass'] for v in summary['sdmix'].values())
        result['gate'] &= passed
        result['sources'][name] = dict(validation=list(users), train=list(norm.fit_subjects),
                                       reference_seconds=prep, threshold=threshold,
                                       checkpoints=receipts, summary=summary, gate=passed)
        write(out/(name+'.json'), rows)
        print(name, summary['sdmix'], flush=True)
    write(out/'summary.json', result)
    print('source gate', result['gate'])


if __name__ == '__main__':
    main()
