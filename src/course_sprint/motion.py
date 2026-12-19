"""Frozen source-only extension with a paired, real-position development check."""
import json
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
import torch

from src.course_sprint.mount_probe import descriptor, reference, restore
from src.course_sprint.run import PLAN_SHA, ROOT, load, plan, sha, source_object, write
from src.data.preprocess import TRAIN, VALID
from src.performance_recovery.data import arrays_sha
from src.performance_recovery.diagnostic_v1 import data as paired
from src.training.run import provenance

CONFIG = Path('configs/course_sprint/motion_v1.json')
HASH = '24c07a1ba1c9eed3948448f78af0a81fad0508d8ac25b483188cb5ddc23b381e'
OUT = ROOT/'motion_v1'


def features(x, bands):
    """Single-window statistics, including local axes and vertical/transverse dynamics."""
    if x.shape[1:] != (3, 64) or not np.isfinite(x).all():
        raise ValueError('Expected finite three-axis windows')
    x = x.astype(float)
    dc = x.mean(-1)
    norm = np.linalg.norm(dc, axis=1)
    unit = dc / np.maximum(norm[:, None], 1e-12)
    z = x - dc[:, :, None]
    vertical = (z * unit[:, :, None]).sum(1)
    magnitude = np.linalg.norm(z, axis=1)
    transverse = np.sqrt((magnitude**2 - vertical**2).clip(min=0))
    signals = np.concatenate([z, np.stack([vertical, transverse, magnitude], axis=1)], axis=1)
    iqr = np.diff(np.percentile(signals, [25, 75], axis=-1), axis=0)[0]
    stats = [signals.std(-1), iqr]
    for lag in [1, 4, 16]:
        stats.append(np.abs(signals[:, :, lag:] - signals[:, :, :-lag]).mean(-1))
    signals -= signals.mean(-1, keepdims=True)
    frequencies = np.fft.rfftfreq(64, 1/25)[1:]
    power = np.abs(np.fft.rfft(signals * np.hanning(64))[:, :, 1:])**2
    power[:, :, :-1] *= 2
    energy = power.sum(-1)
    for i, (lo, hi) in enumerate(zip(bands, bands[1:])):
        mask = (frequencies >= lo) & ((frequencies <= hi) if i == len(bands)-2 else (frequencies < hi))
        stats.append(power[:, :, mask].sum(-1) / np.maximum(energy, 1e-20))
    stats.append(np.where(energy > 1e-20, frequencies[power.argmax(-1)], 0))
    for lag in range(4, 33, 4):
        num = (signals[:, :, lag:] * signals[:, :, :-lag]).sum(-1)
        stats.append(num / np.maximum((signals**2).sum(-1), 1e-20))
    principal = np.sqrt(np.linalg.eigvalsh(z @ z.transpose(0, 2, 1) / 64).clip(min=0))
    return np.column_stack([dc, norm, principal, *stats]).astype(np.float32)


def fit(name, cfg, contract):
    source = source_object(name, load(name))
    train = source.partition(TRAIN)
    users = train.metadata.subject_id.to_numpy()
    if set(users) != set(source.split.train) or set(users) & set(source.split.validation):
        raise ValueError('Invalid training users')
    norm = source.fit_normalizer()
    start = perf_counter()
    tree, q = reference(train.X, users, cfg['quantile'])
    feat = features(train.X, cfg['bands_hz'])
    record = dict(train=list(source.split.train), train_rows=len(feat), features=feat.shape[1],
                  prep_seconds=perf_counter()-start, q=q, seeds={})
    states = {}
    for seed in cfg['seeds']:
        models, weights = {}, {}
        for m in cfg['backbones']:
            model, archive = restore(name, m, seed, norm, contract)
            models[m] = (model, archive)
            weights[m] = archive['checkpoint_sha256']
        start = perf_counter()
        forest = ExtraTreesClassifier(**cfg['forest'], random_state=seed).fit(feat, train.y)
        seconds = perf_counter()-start
        path = OUT/f'{name}-{seed}.pkl'
        with path.open('xb') as f:
            pickle.dump(forest, f, protocol=5)
        record['seeds'][str(seed)] = dict(cnn=weights, forest_sha256=sha(path),
                                        bytes=path.stat().st_size, fit_seconds=seconds)
        states[seed] = forest, models
        print('frozen', name, seed, sha(path), flush=True)
    return (source, norm, tree, q, states), record


def views(name, source, cfg, contract):
    valid = source.partition(VALID)
    yield 'native', valid.X, valid.y, valid.metadata.subject_id.to_numpy()
    if name != 'pamap2':
        return
    if sha(paired.ROOT/'paired.npz') != cfg['paired_sha256']:
        raise ValueError('Matched source cache changed')
    data = paired.load()
    ids = paired.select(data, contract[name]['validation'], len(data['y']))
    people = np.array([f'pamap2:{u}' for u in data['subject'][ids]])
    if set(people) != set(source.split.validation):
        raise ValueError('Paired validation users differ')
    for user in source.split.validation:
        rows = ids[people == user]
        rows = rows[np.argsort(data['start'][rows])]
        if np.any(data['stop'][rows[:-1]] > data['start'][rows[1:]]):
            raise ValueError('Overlapping validation supports')
    for position in cfg['paired_views']:
        yield position, data[position][ids], data['y'][ids], people


def confusion(y, predictions, people):
    result = {}
    for user in sorted(set(people)):
        mask = people == user
        cm = np.bincount(6*y[mask]+predictions[mask], minlength=36).reshape(6, 6)
        if cm.sum(1).min() == 0:
            raise ValueError('Incomplete validation support')
        result[str(user)] = cm.tolist()
    return result


def cnn_weight(d, q):
    return 1 / (2 + (d/q)**2)


@torch.inference_mode()
def evaluate(state, view, cfg, batch_size):
    source, norm, tree, q, states = state
    key, x, y, people = view
    if set(people) != set(source.split.validation) or set(people) & set(norm.fit_subjects):
        raise ValueError('Validation must exclude all training users')
    start = perf_counter()
    w = cnn_weight(tree.query(descriptor(x))[0], q)[:, None]
    feat = features(x, cfg['bands_hz'])
    result = dict(windows=len(x), x_sha256=arrays_sha(x), y_sha256=arrays_sha(y),
                  mean_cnn_weight=float(w.mean()), feature_seconds=perf_counter()-start, seeds={})
    inputs = torch.from_numpy(np.ascontiguousarray(
        (x-norm.mean[None, :, None])/norm.scale[None, :, None], dtype=np.float32))
    for seed, (forest, models) in states.items():
        start = perf_counter()
        p = forest.predict_proba(feat)
        times = {'forest': perf_counter()-start}
        scores = {'forest': confusion(y, p.argmax(1), people)}
        for m, (model, archive) in models.items():
            start = perf_counter()
            logits = torch.cat([model(part) for part in inputs.split(batch_size)])
            probs = logits.softmax(1).numpy()
            times[m] = perf_counter()-start
            scores[m] = confusion(y, logits.argmax(1).numpy(), people)
            if key == 'native' and scores[m] != {u: v['confusion'] for u, v in archive['by_source_subject'].items()}:
                raise ValueError('Archived native confusion mismatch')
            scores[m+'_fixed'] = confusion(y, (p+probs).argmax(1), people)
            scores[m+'_adaptive'] = confusion(y, (w*probs+(1-w)*p).argmax(1), people)
        result['seeds'][str(seed)] = dict(confusions=scores, inference_seconds=times)
    return result


def summarize(results, cfg):
    report = {}
    for key, view in results.items():
        rows = [view['seeds'][str(s)]['confusions'] for s in cfg['seeds']]
        table = {}
        users = sorted(rows[0]['forest'])
        for m in rows[0]:
            cm = np.array([[row[m][u] for u in users] for row in rows])
            tp = cm.diagonal(axis1=2, axis2=3)
            recall = tp / cm.sum(-1)
            f1 = (2*tp/(cm.sum(-1)+cm.sum(-2))).mean(-1)
            seeds = f1.mean(1)
            table[m] = dict(mean=float(seeds.mean()), sd=float(seeds.std(ddof=1)),
                            seeds=seeds.tolist(), people=dict(zip(users, f1.mean(0).tolist())),
                            recall=recall.mean((0, 1)).tolist(), ba=float(recall.mean()),
                            accuracy=float((tp.sum(-1)/cm.sum((2, 3))).mean()))
        raw, new = table['sdmix'], table['sdmix_adaptive']
        delta = new['mean']-raw['mean']
        positive = int((np.subtract(new['seeds'], raw['seeds']) > 0).sum())
        both = all(new['people'][u] > raw['people'][u] for u in users)
        gain_ok = (delta >= -cfg['min_gain'] if key == 'pamap2_chest' else
                   delta >= cfg['min_gain'] and positive >= cfg['min_positive_seeds'] and both)
        report[key] = dict(scores=table, delta=delta, positive_seeds=positive, both_users_positive=both,
                           gate=gain_ok and min(new['recall']) >= cfg['min_recall'],
                           beats_controls=new['mean'] > max(table[m]['mean'] for m in ['forest', 'sdmix_fixed']))
    return report


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    info = provenance()
    if sha(CONFIG) != HASH or cfg['plan_sha256'] != PLAN_SHA or info['working_tree_dirty']:
        raise ValueError('Frozen plans and clean committed tree required')
    contract = plan()
    torch.set_num_threads(contract['training']['threads'])
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=False)
    states, records, results = {}, {}, {}
    for name in cfg['sources']:
        states[name], records[name] = fit(name, cfg, contract)
    write(OUT/'models.json', dict(config_sha256=HASH, code_sha256=sha(__file__), provenance=info, models=records))
    for name, state in states.items():
        for view in views(name, state[0], cfg, contract):
            key = name+'_'+view[0]
            results[key] = evaluate(state, view, cfg, contract['training']['batch_size'])
            write(OUT/(key+'.json'), results[key])
            print('evaluated', key, len(view[1]), flush=True)
    report = summarize(results, cfg)
    write(OUT/'summary.json', report)
    for key, value in report.items():
        print(key, 'gain pp', value['delta']*100, 'gate', value['gate'],
              'beats controls', value['beats_controls'], flush=True)
    print('overall gate', all(v['gate'] for v in report.values()))


if __name__ == '__main__':
    main()
