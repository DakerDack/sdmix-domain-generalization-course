"""TC1: post-hoc unsupervised CORAL versus a matched source-only linear classifier."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.special import softmax
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

from analysis import fewshot as fs
from analysis.fewshot import read, require, sha256

PLAN = Path('configs/experiments/target_coral_v1.json')
PIN = 'ee7334b0f7e6d6736cbaf59a15bc9e5256d2587af68af64c1d472966c3aa766e'
PUBLIC = Path('artifacts/fewshot_v1')
WORK = Path('.tools/target_coral_v1')


def save(path, obj):
    with path.open('x', encoding='utf8', newline='\n') as file:
        json.dump(obj, file, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        file.write('\n')


def prepare(plan, tc):
    """Custodian validates G1 partitions against FS1 and exports role-specific files."""
    require(sha256(PUBLIC/'locked.json') == tc['fs1_seal'], 'FS1 lock')
    per_dataset = {}
    out = WORK/'inputs'
    out.mkdir(parents=True, exist_ok=False)
    for d in plan['directions']:
        name = fs.DIRECTIONS[d][0]
        roles = read(PUBLIC/(name+'.json'))
        fs.check_archive(name)
        data = fs.load_source(d)
        pool, query = data.partition(fs.TRAIN), data.partition(fs.VALID)
        fs.check_groups(pool, query, plan['query_subjects'][name])
        q = fs.WORK/name/'query.npz'
        require(sha256(q) == roles['query_sha256'], 'FS1 query seal')
        with np.load(q, allow_pickle=False) as held:
            require(np.array_equal(held['X'], query.X) and np.array_equal(held['y'], query.y)
                    and np.array_equal(held['users'], query.metadata.subject_id), 'FS1 partition')
        users = np.asarray(pool.metadata.subject_id.tolist())
        require(sorted(set(users)) == roles['pool_subjects'] and len(users) == tc['pools'][name], 'G1 pool')
        x, y = out/(name+'.npz'), out/(name+'-source-only.npy')
        with x.open('xb') as f:
            np.savez(f, X=pool.X, users=users)
        with y.open('xb') as f:
            np.save(f, pool.y, allow_pickle=False)
        per_dataset[name] = dict(subjects=sorted(set(users)), n=len(users), x=sha256(x),
                                 source_labels=sha256(y), query=sha256(q))
    save(out/'pins.json', per_dataset)
    print('Disjoint FS1 groups and files verified. Input seals:', sha256(out/'pins.json'))


def pool_features(path, pins, forbidden):
    require(sha256(path) == pins['x'], 'pool hash')
    with np.load(path, allow_pickle=False) as data:
        require(sorted(data.files) == ['X', 'users'], 'only X and users allowed')
        x, users = data['X'], data['users']
    require(sorted(set(users)) == pins['subjects'] and set(users).isdisjoint(forbidden), 'pool subjects')
    require(x.shape == (len(users), 3, 64) and len(x) == pins['n'] and np.isfinite(x).all(), 'shape')
    return x


def coral(source, target, ridge):
    """Row convention: center, whiten source, recolor it with the target covariance."""
    def cov(x):
        require(x.ndim == 2 and len(x) > 1 and np.isfinite(x).all(), 'invalid features')
        return np.cov(x, rowvar=False) + ridge*np.eye(x.shape[1])

    def power(c, p):
        values, vectors = np.linalg.eigh(c)
        require(values.min() > 0, 'nonpositive regularized eigenvalue')
        return (vectors * values**p) @ vectors.T

    cs, ct = cov(source), cov(target)
    a = power(cs, -.5) @ power(ct, .5)
    error = np.linalg.norm(a.T @ cs @ a - ct) / np.linalg.norm(ct)
    require(error < 1e-8, 'CORAL covariance identity')
    return (source - source.mean(0)) @ a, target.mean(0), a, float(error)


@torch.inference_mode()
def features(m, x, stats, batch):
    require(not m.training and not any(b.training for b in m.modules()), 'model must be in eval mode')
    z = torch.cat([m.features(b) for b in fs.with_source_stats(x, stats).split(batch)])
    require(z.shape == (len(x), 64) and torch.isfinite(z).all(), 'features')
    return z.double().numpy()


def key(d, m, s, arm):
    return f'{d}-{m}-{s}-{arm}'


def fit(plan, cfg, tc, expect):
    inputs = WORK/'inputs'
    require(expect and sha256(inputs/'pins.json') == expect, 'input seal')
    pins = read(inputs/'pins.json')
    history = [json.loads(l) for l in (PUBLIC/'source.jsonl').read_bytes().splitlines()]
    out = WORK/'heads'
    out.mkdir(exist_ok=False)
    runs = []
    for d, m, seed, root in fs.jobs(plan):
        src, tgt = fs.DIRECTIONS[d]
        yfile = inputs/(src+'-source-only.npy')
        require(sha256(yfile) == pins[src]['source_labels'], 'source labels')
        y = np.load(yfile, allow_pickle=False)
        x = pool_features(inputs/(src+'.npz'), pins[src], plan['query_subjects'][src])
        require(len(y) == len(x) and set(y) == set(range(6)), 'source classes')
        log = next(r for r in history if (r['direction'], r['method'], r['seed']) == (d,m,seed))
        require(sha256(root/'source/best.pt') == log['checkpoint_sha256'], 'source pin')
        model, stats, epoch = fs.load_model(root, d, m, seed, cfg)
        require(stats == log['normalization'] and sorted(stats['fit_subjects']) == pins[src]['subjects'],
                'source normalization')
        z = features(model, x, stats, cfg['batch_size'])
        for arm in tc['arms']:
            name = key(d,m,seed,arm)
            if arm == 'source_linear':
                start = perf_counter()
                center = z.mean(0)
                train, a, error = z-center, np.eye(64), None
            else:
                xt = pool_features(inputs/(tgt+'.npz'), pins[tgt], plan['query_subjects'][tgt])
                start = perf_counter()
                target = features(model, xt, stats, cfg['batch_size'])
                train, center, a, error = coral(z, target, tc['ridge'])
            transform = perf_counter() - start
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                clf = LogisticRegression(**tc['classifier']).fit(train, y)
            elapsed = perf_counter()-start
            require(np.array_equal(clf.classes_, np.arange(6)) and np.isfinite(clf.coef_).all(), 'classifier')
            path = out/(name+'.npz')
            with path.open('xb') as f:
                np.savez(f, mapping=a, center=center, w=clf.coef_, b=clf.intercept_)
            runs.append(dict(id=name, direction=d, method=m, seed=seed, arm=arm,
                             source_sha256=log['checkpoint_sha256'], source_epoch=epoch,
                             head=sha256(path), relative_error=error,
                             iterations=int(clf.n_iter_[0]), transform_s=transform, total_s=elapsed))
            print(name, runs[-1]['iterations'], round(elapsed,4), flush=True)
    env = dict(python=platform.python_version(), os=platform.system(), torch=torch.__version__,
               numpy=np.__version__, sklearn=sklearn.__version__, torch_threads=cfg['threads'], blas_threads=1)
    save(WORK/'lock.json', dict(protocol=PIN, code=sha256(__file__), inputs=pins,
                                input_sha256=expect, runs=runs, env=env))
    print('All heads locked', sha256(WORK/'lock.json'))


def check_lock(lock, expected, plan, tc):
    require(expected and sha256(lock) == expected, 'weight seal')
    obj = read(lock)
    require(obj['protocol'] == PIN and obj['code'] == sha256(__file__), 'protocol/code changed')
    ids = [key(d,m,s,a) for d,m,s,_ in fs.jobs(plan) for a in tc['arms']]
    require([r['id'] for r in obj['runs']] == ids and len(set(ids)) == 48, 'incomplete schedule')
    for r in obj['runs']:
        path = WORK/'heads'/(r['id']+'.npz')
        require(sha256(path) == r['head'], 'head changed')
        base = fs.WORK/r['direction']/r['method']/str(r['seed'])/'source/best.pt'
        require(sha256(base) == r['source_sha256'], 'source changed')
    return obj


def evaluate(plan, cfg, tc, expected):
    locked = check_lock(WORK/'lock.json', expected, plan, tc)
    out = WORK/'scores'
    out.mkdir(exist_ok=False)
    for r in locked['runs']:
        d, m, s = r['direction'], r['method'], r['seed']
        tgt = fs.DIRECTIONS[d][1]
        q = fs.WORK/tgt/'query.npz'
        require(sha256(q) == locked['inputs'][tgt]['query'], 'query changed')
        model, stats, _ = fs.load_model(fs.WORK/d/m/str(s), d, m, s, cfg)
        with np.load(q, allow_pickle=False) as held, np.load(WORK/'heads'/(r['id']+'.npz')) as head:
            z = features(model, held['X'], stats, cfg['batch_size'])
            logits = (z - head['center']) @ head['w'].T + head['b']
            pred = softmax(logits, axis=1)
            y, users = held['y'], held['users']
        require(set(users) == set(plan['query_subjects'][tgt]) and len(y) == plan['query_windows'][tgt],
                'wrong held-out users')
        sub = {u: fs.metrics(pred[users==u], y[users==u], plan['ece_bins']) for u in sorted(set(users))}
        save(out/(r['id']+'.json'), dict(id=r['id'], lock=expected, subjects=sub,
                                         overall=fs.metrics(pred,y,plan['ece_bins'])))
    print(len(locked['runs']), 'fixed conditions scored')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['prepare','fit','evaluate'])
    ap.add_argument('--seal')
    args = ap.parse_args()
    plan, cfg = fs.frozen()
    tc = read(PLAN)
    require(sha256(PLAN) == PIN and tc['encoders'] == plan['methods'] and tc['seeds'] == plan['seeds'], 'TC1')
    require(sha256(PUBLIC/'SHA256SUMS.txt') == tc['fs1_manifest'], 'FS1 manifest')
    for line in (PUBLIC/'SHA256SUMS.txt').read_text('utf8').splitlines():
        digest, name = line.split('  ')
        if name in ('source.jsonl','uci_har.json','pamap2.json'):
            require(sha256(PUBLIC/name) == digest, name)
    with threadpool_limits(limits=1, user_api='blas'):
        if args.stage == 'prepare':
            prepare(plan,tc)
        elif args.stage == 'fit':
            fit(plan,cfg,tc,args.seal)
        else:
            evaluate(plan,cfg,tc,args.seal)


if __name__ == '__main__':
    main()
