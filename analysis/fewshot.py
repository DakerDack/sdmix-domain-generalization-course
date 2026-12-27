"""FS1: retrospective supervised calibration. Never writes the G3 evaluation tree."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from analysis.export_target import read_release, sha256, validate_windows
from src.baselines.rf import score
from src.data.acquire import write_json
from src.data.preprocess import TRAIN, VALID
from src.data.protocol import DIRECTIONS, settings
from src.data.source import load_source
from src.models.cnn import ActivityCNN
from src.training.run import train_source, validate_config

PROTOCOL = Path('configs/experiments/fewshot_v1.json')
LOCK = '5e4f2dedd433b0500a6f8b018681376c03eba51e46e8f6facfd1e4f1e6a26933'
G3 = Path('artifacts/results/g3_v1')
WORK = Path('.tools/fewshot_v1')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def frozen():
    require(sha256(PROTOCOL) == LOCK, 'FS1 protocol changed')
    plan = read(PROTOCOL)
    require(sha256(plan['release']) == plan['release_sha256'], 'G2 changed')
    release = read_release(plan['release'])
    cfg = release['training_config']
    validate_config(cfg)
    for f in release['code']:
        require(sha256(f['path']) == f['sha256'], f['path'])
    require(sha256(G3 / 'evidence.sha256') ==
            '22531eaec50ec0961d0c36ebdba13726f76cda698b9e9a9e5fc13919feec6d27', 'G3 manifest')
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    return plan, cfg


def rank(*items):
    return hashlib.sha256('|'.join(map(str, ('fs1', *items))).encode()).hexdigest()


def support_indices(pool, forbidden):
    """Uses support-pool labels only. Each chosen person supplies one window per class."""
    m = pool.metadata
    users = set(m.subject_id)
    require(not users.intersection(forbidden) and m.split.eq(TRAIN).all(), 'query user in support pool')
    assigned = []
    for u in sorted(users, key=rank):
        rows = np.flatnonzero(m.subject_id.to_numpy() == u)
        if set(pool.y[rows]) != set(range(6)):
            continue
        for c in range(6):
            indices = rows[pool.y[rows] == c]
            i = min(indices, key=lambda j: rank(u, c, m.source_file.iloc[j], m.raw_start.iloc[j]))
            assigned.append(int(i))
        if len(assigned) == 30:
            return assigned
    raise ValueError('fewer than five eligible support users')


def check_groups(pool, query, query_users):
    require(set(query.metadata.subject_id) == set(query_users), 'wrong query group')
    require(query.metadata.split.eq(VALID).all(), 'query role')
    for field in ['subject_id', 'source_file', 'record_id']:
        overlap = set(pool.metadata[field]) & set(query.metadata[field])
        if field == 'record_id':
            overlap.discard('unknown')
        require(not overlap, 'shared ' + field)
    seen = {hashlib.sha256(x.tobytes()).digest() for x in pool.X}
    require(not any(hashlib.sha256(x.tobytes()).digest() in seen for x in query.X), 'duplicate signal')


def check_archive(dataset):
    info = read(Path('artifacts/data_manifest/stage_a_audit') / f'{dataset}_archive.json')
    for z in [info['outer'], *info['nested']]:
        require(sha256(z['path']) == z['sha256'], 'archive mismatch')
    # Verify the extracted inputs against the pinned inner ZIP, not just the ZIP itself.
    path = Path(info['nested'][0]['path'])
    with ZipFile(path) as z:
        for item in z.infolist():
            if item.is_dir() or '__MACOSX' in item.filename:
                continue
            if not item.filename.endswith(('.dat', '.txt')):
                continue
            file = path.parent / item.filename
            require(file.resolve().is_relative_to(path.parent.resolve()), 'archive path')
            with z.open(item) as raw:
                require(sha256(file) == hashlib.file_digest(raw, 'sha256').hexdigest(), 'raw input mismatch')


def prepare(which, plan):
    """Data custodian step. Physically separate support and scoring arrays before adaptation."""
    data = load_source(which)
    name = data.access.source
    validate_windows(data.windows, name)
    pool, query = data.partition(TRAIN), data.partition(VALID)
    query_users = plan['query_subjects'][name]
    check_groups(pool, query, query_users)
    require(len(query.y) == plan['query_windows'][name], 'query count')
    support = pool.take(support_indices(pool, query_users))
    selection = [{'subject': row.subject_id, 'class': int(y), 'file': row.source_file,
                  'start': int(row.raw_start), 'stop': int(row.raw_stop)}
                 for row, y in zip(support.metadata.itertuples(), support.y)]
    result = {'pool_subjects': sorted(set(pool.metadata.subject_id)), 'query_subjects': sorted(query_users),
              'query_windows': len(query.y), 'support': selection, 'protocol': LOCK}
    for role, part in [('support', support), ('query', query)]:
        dest = WORK / name / (role + '.npz')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as f:
            np.savez(f, X=part.X, y=part.y, users=np.asarray(part.metadata.subject_id.tolist()))
        result[role + '_sha256'] = sha256(dest)
    write_json(WORK / name / 'roles.json', result)


def with_source_stats(x, stats):
    mean, scale = (np.array(stats[k])[None, :, None] for k in ['mean', 'scale'])
    require(np.all(scale > 0) and np.isfinite(x).all(), 'invalid source normalization')
    return torch.from_numpy(((x - mean) / scale).astype(np.float32))


def adapt(model, x, y, plan):
    """Train only classifier on this support tensor. No query argument or validation metric."""
    m = copy.deepcopy(model).eval().requires_grad_(False)
    m.classifier.requires_grad_(True)
    start = perf_counter()
    opt = torch.optim.Adam(m.classifier.parameters(), lr=plan['lr'], weight_decay=plan['weight_decay'])
    with torch.no_grad():
        z = m.features(x)
    losses = []
    for _ in range(plan['steps']):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m.classifier(z), y)
        require(torch.isfinite(loss), 'nonfinite support loss')
        loss.backward()
        opt.step()
        losses.append(loss.item())
    elapsed = perf_counter() - start
    for key, tensor in m.state_dict().items():
        require(torch.isfinite(tensor).all(), 'nonfinite model')
        if not key.startswith('classifier.'):
            require(torch.equal(tensor, model.state_dict()[key]), 'non-head change: ' + key)
    return m, losses, elapsed


def jobs(plan):
    for direction in plan['directions']:
        for method in plan['methods']:
            for seed in plan['seeds']:
                yield direction, method, seed, WORK / direction / method / str(seed)


def source_training(direction, plan, cfg):
    check_archive(DIRECTIONS[direction][0])
    source = load_source(direction)
    for d, method, seed, root in jobs(plan):
        if d == direction:
            train_source(d, method, seed, cfg, root / 'source', source=source)


def load_model(root, d, method, seed, cfg):
    path = root / 'source/best.pt'
    report = read(root / 'source/result.json')
    require(sha256(path) == report['checkpoint_sha256'], 'wrong source weights')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    require((ck['direction'], ck['method'], ck['seed'], ck['config']) ==
            (d, method, seed, cfg), 'source condition')
    require(len(report['history']) == cfg['epochs'] and not report['target_accessed'], 'source budget')
    best = max(report['history'], key=lambda row: row['source_validation']['macro_f1'])
    require(best['epoch'] == ck['best_epoch'], 'source selection')
    stats = ck['normalization']
    require(all(u.startswith(DIRECTIONS[d][0]+':') for u in stats['fit_subjects']), 'normalization')
    model = ActivityCNN(bottleneck=cfg['bottleneck']).eval()
    model.load_state_dict(ck['model'])
    return model, stats, ck['best_epoch']


def fit_all(plan, cfg):
    locked = {'protocol': LOCK, 'code': sha256(__file__), 'runs': []}
    for d, method, seed, root in jobs(plan):
        target = DIRECTIONS[d][1]
        meta = read(WORK / target / 'roles.json')
        path = WORK / target / 'support.npz'
        require(meta['protocol'] == LOCK and sha256(path) == meta['support_sha256'], 'support identity')
        model, stats, epoch = load_model(root, d, method, seed, cfg)
        with np.load(path, allow_pickle=False) as pool:
            xx, yy, users = pool['X'], pool['y'], pool['users']
        require(not set(users).intersection(plan['query_subjects'][target]), 'query subject in support')
        require(np.array_equal(yy, np.tile(np.arange(6), 5)) and
                len(set(users)) == 5 and all(len(set(r)) == 1 for r in users.reshape(5,6)), 'support balance')
        for k in plan['shots_per_class']:
            path = root / 'source/best.pt'
            losses, seconds = [], 0.
            if k:
                path = root / f'head{k}.pt'
                x = with_source_stats(xx[:6*k], stats)
                m, losses, seconds = adapt(model, x, torch.tensor(yy[:6*k]), plan)
                with path.open('xb') as f:
                    torch.save(m.classifier.state_dict(), f)
            locked['runs'].append(dict(direction=d, method=method, seed=seed, shots=k,
                                       source_epoch=epoch, source_sha256=sha256(root/'source/best.pt'),
                                       support_sha256=meta['support_sha256'], query_sha256=meta['query_sha256'],
                                       weights_sha256=sha256(path), loss=losses, adapt_seconds=seconds))
    write_json(WORK / 'locked.json', locked)
    print('Locked', len(locked['runs']), 'conditions before scoring', sha256(WORK/'locked.json'))


def metrics(probs, y, nbin):
    decisions = probs.argmax(1)
    top = probs.max(1)
    bins = np.minimum((top * nbin).astype(int), nbin-1)
    hist = []
    for i in range(nbin):
        ix = bins == i
        hist.append([int(ix.sum()), int((decisions[ix] == y[ix]).sum()), float(top[ix].sum())])
    return {**score(y, decisions, settings()['labels']), 'bins': hist,
            'ece': sum(abs(correct-conf) for n, correct, conf in hist)/len(y)}


def evaluate(plan, cfg, expected_hash):
    lock = WORK / 'locked.json'
    require(expected_hash and sha256(lock) == expected_hash, 'specify the pre-evaluation weight lock')
    record = read(lock)
    require(record['protocol'] == LOCK and record['code'] == sha256(__file__), 'changed protocol or code')
    schedule = [(d, method, seed, root, k) for d, method, seed, root in jobs(plan)
                for k in plan['shots_per_class']]
    require(len(schedule) == len(record['runs']), 'incomplete run matrix')
    models = []
    for (d, method, seed, root, k), row in zip(schedule, record['runs']):
        require([d, method, seed, k] == [row[t] for t in ('direction','method','seed','shots')], 'condition')
        model, stats, epoch = load_model(root, d, method, seed, cfg)
        require(row['source_sha256'] == sha256(root/'source/best.pt') and row['source_epoch'] == epoch, 'base')
        if k:
            path = root / f'head{k}.pt'
            require(sha256(path) == row['weights_sha256'], 'modified head')
            model.classifier.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        models.append((model.eval(), stats))
    out = WORK/'scores'
    out.mkdir(exist_ok=False)
    for (model, stats), row in zip(models, record['runs']):
        target = DIRECTIONS[row['direction']][1]
        q = WORK / target / 'query.npz'
        require(sha256(q) == row['query_sha256'], 'changed query')
        with np.load(q, allow_pickle=False) as z:
            x, y, users = with_source_stats(z['X'], stats), z['y'], z['users']
        require(set(users) == set(plan['query_subjects'][target]) and len(y) == plan['query_windows'][target],
                'query membership')
        with torch.inference_mode():
            probabilities = torch.cat([model(batch) for batch in x.split(cfg['batch_size'])]).double().softmax(1).numpy()
        parts = {u: metrics(probabilities[users == u], y[users == u], plan['ece_bins']) for u in sorted(set(users))}
        name = '{direction}-{method}-{seed}-{shots}'.format(**row)
        write_json(out / (name+'.json'), {'lock': expected_hash, 'condition': row, 'subjects': parts,
                                          'overall': metrics(probabilities, y, plan['ece_bins'])})
    print(len(models), 'paired scores, no refitting')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step', choices=[*DIRECTIONS, 'prepare', 'fit', 'evaluate'])
    ap.add_argument('--lock')
    args = ap.parse_args()
    plan, cfg = frozen()
    if args.step in DIRECTIONS:
        source_training(args.step, plan, cfg)
    elif args.step == 'prepare':
        for *_, root in jobs(plan):
            require((root / 'source/result.json').exists(), 'source stage incomplete')
        for d in plan['directions']:
            prepare(d, plan)
    elif args.step == 'fit':
        require(not (WORK/'locked.json').exists(), 'an existing run must be preserved')
        fit_all(plan, cfg)
    else:
        evaluate(plan, cfg, args.lock)


if __name__ == '__main__':
    main()
