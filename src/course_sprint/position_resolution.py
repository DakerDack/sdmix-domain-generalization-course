"""Frozen PAMAP2 transfer, external limb proxies and separate site-coverage control."""
import json
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
import torch

from src.course_sprint import motion
from src.course_sprint.mount_probe import descriptor, reference
from src.course_sprint.run import PLAN_SHA, ROOT, plan, sha, write
from src.models.cnn import ActivityCNN
from src.performance_recovery import data as recovery
from src.performance_recovery.diagnostic_v1 import data as paired
from src.training.run import provenance

SPEC = Path('configs/course_sprint/position_resolution.json')
HASH = '3aa78306392e927ad863bf1004f8f98600661d2944421b73167a355070b92aa1'
OUT = ROOT/'position_resolution'
PUBLIC = Path('artifacts/course_sprint/position_resolution')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def contracts():
    p = read(SPEC)
    if (sha(SPEC) != HASH or sha(motion.CONFIG) != p['motion_sha256']
            or PLAN_SHA != p['sprint_sha256']):
        raise ValueError('Frozen contract changed')
    return p, read(motion.CONFIG)


def training_ids(data, fold, positions):
    train, valid, outer = (set(fold[k]) for k in ('train', 'validation', 'outer'))
    if train & valid or train & outer or valid & outer:
        raise ValueError('Person leakage')
    ids = np.flatnonzero(np.isin(data['subject'], fold['train']) & np.isin(data['position'], positions))
    for pos in positions:
        if set(data['subject'][ids][data['position'][ids] == pos]) != train:
            raise ValueError('Training support mismatch')
    return ids


def proxy_data(sites):
    cfg = plan()
    x, y = [ROOT/'dsads'/f'dsads_{k}.npy' for k in ('x', 'y')]
    if sha(x) != cfg['dsads']['x_sha256'] or sha(y) != cfg['dsads']['y_sha256']:
        raise ValueError('DSADS audit mismatch')
    meta = np.load(y, allow_pickle=False)
    mapping = {a-1: c for c, a in enumerate(cfg['dsads_activity_ids'])}
    ids = np.flatnonzero(np.isin(meta[:, 2], sites) & np.isin(meta[:, 0], list(mapping)))
    labels = np.array([mapping[a] for a in meta[ids, 0]])
    if not np.all(np.bincount(labels, minlength=6) == 8*60*len(sites)):
        raise ValueError('Missing limb proxy class')
    return np.load(x, mmap_mode='r', allow_pickle=False)[ids, :3, :64], labels


def checkpoint(fold, method, seed, train):
    rel = Path('B_formal_v1/pamap2')/str(fold['fold'])/method/str(seed)
    path = Path('.tools/recovery')/rel/'best.pt'
    record = read(Path('artifacts/performance_recovery')/rel/'evaluation.json')
    if (record['fold'] != fold or record['method'] != method or record['seed'] != seed
            or sha(path) != record['checkpoint_sha256'] or record['smoke']):
        raise ValueError(f'Invalid checkpoint {rel}')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    norm = ck['normalization']
    if (norm != record['normalization'] or ck['direction'] != 'pamap2_to_uci_har'
            or ck['method'] != method or ck['seed'] != seed or ck['best_epoch'] != record['best_epoch']
            or norm['fit_subjects'] != [f'pamap2:{u}' for u in fold['train']]
            or norm['train_windows'] != len(train)):
        raise ValueError('CNN roles mismatch')
    for k, fn in [('mean', np.mean), ('scale', np.std)]:
        np.testing.assert_allclose(norm[k], fn(train, axis=(0, 2), dtype=float), rtol=1e-12, atol=1e-12)
    model = ActivityCNN()
    model.load_state_dict(ck['model'])
    return model.eval(), norm, record['checkpoint_sha256']


def fit_group(name, x, y, cfg, params, out):
    start = perf_counter()
    features = motion.features(x, params['bands_hz'])
    entry = dict(samples=len(y), features_sha256=recovery.arrays_sha(features),
                 labels_sha256=recovery.arrays_sha(y), feature_seconds=perf_counter()-start, models={})
    for seed in cfg['seeds']:
        start = perf_counter()
        forest = ExtraTreesClassifier(**params['forest'], random_state=seed).fit(features, y)
        elapsed = perf_counter()-start
        path = out/f'{name}-{seed}.pkl'
        with path.open('xb') as f:
            pickle.dump(forest, f, protocol=5)
        entry['models'][str(seed)] = dict(sha256=sha(path), seconds=elapsed, bytes=path.stat().st_size)
        print(name, seed, len(y), round(elapsed, 2), 's', flush=True)
    write(out/(name+'.json'), entry)
    return entry


def forest_for(name, seed, manifest):
    path = OUT/f'{name}-{seed}.pkl'
    if sha(path) != manifest['trees'][name]['models'][str(seed)]['sha256']:
        raise ValueError('Forest fingerprint mismatch')
    with path.open('rb') as f:
        return pickle.load(f)


def fit_all(data, cfg, params, info):
    records = dict(provenance=info, config=HASH, code=sha(__file__), motion=sha(motion.__file__),
                   folds=recovery.folds('pamap2'), cnn={}, trees={})
    for fold in records['folds']:
        k = fold['fold']
        chest = training_ids(data, fold, ['chest'])
        for m in cfg['cnns']:
            for seed in cfg['seeds']:
                records['cnn'][f'{k}-{m}-{seed}'] = checkpoint(fold, m, seed, data['X'][chest])[2]
    for fold in records['folds']:
        for mode, positions in [('strict', ['chest']), ('covered', cfg['positions'])]:
            ids = training_ids(data, fold, positions)
            key = f"{mode}-{fold['fold']}"
            records['trees'][key] = fit_group(key, data['X'][ids], data['y'][ids], cfg, params, OUT)
    for site, sites in cfg['sites'].items():
        records['trees'][site] = fit_group(site, *proxy_data(sites), cfg, params, OUT)
    if len(records['cnn']) != 48 or sum(len(v['models']) for v in records['trees'].values()) != 30:
        raise ValueError('Incomplete model matrix')
    for key, entry in records['trees'].items():
        for seed, model in entry['models'].items():
            if sha(OUT/f'{key}-{seed}.pkl') != model['sha256']:
                raise ValueError('Unverified fit')
    write(OUT/'models.json', records)
    return records

def paired_rows(data, users):
    ids = paired.select(data, users, len(data['y']))
    if set(data['subject'][ids]) != set(users):
        raise ValueError('Outer cohort mismatch')
    for u in users:
        r = ids[data['subject'][ids] == u]
        r = r[np.argsort(data['start'][r])]
        if np.any(data['stop'][r[:-1]] > data['start'][r[1:]]):
            raise ValueError('Overlapping supports')
    return ids


@torch.inference_mode()
def evaluate(data, cfg, params, manifest):
    if sha(paired.ROOT/'paired.npz') != params['paired_sha256']:
        raise ValueError('Pairing mismatch')
    pairs = paired.load()
    results = []
    for fold in manifest['folds']:
        k = fold['fold']
        train = training_ids(data, fold, ['chest'])
        chest = data['X'][train]
        index, q = reference(chest, data['subject'][train], params['quantile'])
        ids = paired_rows(pairs, fold['outer'])
        y, users = pairs['y'][ids], pairs['subject'][ids]
        for pos in cfg['positions']:
            start = perf_counter()
            x = pairs[pos][ids]
            features = motion.features(x, params['bands_hz'])
            w = motion.cnn_weight(index.query(descriptor(x))[0], q)[:, None]
            row = dict(fold=k, site=pos, rows=len(ids), rows_sha256=recovery.arrays_sha(ids),
                       x_sha256=recovery.arrays_sha(x), weight=float(w.mean()), seeds={})
            for seed in cfg['seeds']:
                scores = {}
                for method in cfg['cnns']:
                    cnn, norm, digest = checkpoint(fold, method, seed, chest)
                    if digest != manifest['cnn'][f'{k}-{method}-{seed}']:
                        raise ValueError('CNN changed after freeze')
                    z = (x-np.array(norm['mean'])[None, :, None])/np.array(norm['scale'])[None, :, None]
                    inputs = torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32))
                    scores[method] = torch.cat([cnn(b) for b in inputs.split(128)]).softmax(1).numpy()
                for mode in ['strict', 'covered']:
                    forest = forest_for(f'{mode}-{k}', seed, manifest)
                    scores[mode] = forest.predict_proba(features)
                    scores[mode+'_adaptive'] = w*scores['sdmix']+(1-w)*scores[mode]
                scores['fixed'] = (scores['strict']+scores['sdmix'])/2
                if pos in cfg['sites']:
                    scores['proxy'] = forest_for(pos, seed, manifest).predict_proba(features)
                    scores['bridge'] = (scores['proxy']+scores['strict'])/2
                row['seeds'][str(seed)] = {m: motion.confusion(y, p.argmax(1), users) for m, p in scores.items()}
            row['seconds'] = perf_counter()-start
            results.append(row)
            write(OUT/f'fold{k}-{pos}.json', row)
            print('scored', k, pos, len(ids), flush=True)
    return results


def statistics(matrix):
    # seeds x people x truth x prediction
    tp = matrix.diagonal(axis1=-2, axis2=-1)
    recall = tp/matrix.sum(-1)
    f1 = (2*tp/(matrix.sum(-1)+matrix.sum(-2))).mean(-1)
    seeds = f1.mean(1)
    return dict(macro_f1=float(seeds.mean()), sd=float(seeds.std(ddof=1)), seeds=seeds.tolist(),
                people=f1.mean(0).tolist(), recall=recall.mean((0, 1)).tolist(),
                person_recall=recall.mean(0).tolist(), ba=float(recall.mean()),
                accuracy=float((tp.sum(-1)/matrix.sum((-1, -2))).mean()))


def summary(rows, cfg):
    report = {}
    draws = np.random.default_rng(cfg['bootstrap_seed']).integers(0, 8, (cfg['resamples'], 8))
    for site in cfg['positions']:
        subset = sorted([r for r in rows if r['site'] == site], key=lambda v: v['fold'])
        table = {}
        for method in subset[0]['seeds']['7']:
            cms = []
            for s in cfg['seeds']:
                maps = [r['seeds'][str(s)][method] for r in subset]
                people = [int(u) for item in maps for u in sorted(item)]
                if people != list(range(101, 109)):
                    raise ValueError('Each person must appear exactly once per seed')
                cms.append([item[u] for item in maps for u in sorted(item)])
            table[method] = statistics(np.asarray(cms))
        base = table['sdmix']
        for item in table.values():
            diff = np.subtract(item['people'], base['people'])
            ci = np.percentile(diff[draws].mean(1), [2.5, 97.5])
            positive = int((np.subtract(item['seeds'], base['seeds']) > 0).sum())
            zeros = np.argwhere(np.array(item['person_recall']) == 0)
            absolute = (item['macro_f1'] >= cfg['min_f1'] and min(item['recall']) >= cfg['min_recall']
                        and not len(zeros))
            gain = float(diff.mean())
            passed = absolute and (site == 'chest' or
                      (gain >= cfg['min_delta'] and ci[0] > 0 and positive >= cfg['min_positive']))
            item.update(delta=gain, ci=ci.tolist(), positive_seeds=positive,
                        zero_user_class=(zeros+[101, 0]).tolist(), passed=bool(passed))
        report[site] = table
    gates = {m: all(report[pos][m]['passed'] for pos in sites) for m, sites in [
        ('strict_adaptive', cfg['sites']), ('bridge', cfg['sites']), ('covered', cfg['positions'])]}
    return dict(sites=report, gates=gates)


def main():
    cfg, params = contracts()
    info = provenance()
    if info['working_tree_dirty']:
        raise ValueError('Commit before training')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = recovery.load('pamap2')
    OUT.mkdir(exist_ok=False)
    try:
        manifest = fit_all(data, cfg, params, info)
        results = evaluate(data, cfg, params, manifest)
        report = summary(results, cfg)
        write(OUT/'summary.json', report)
        print(report['gates'], flush=True)
    except Exception as exc:
        write(OUT/'failure.json', dict(error=repr(exc), provenance=info))
        raise


if __name__ == '__main__':
    main()
