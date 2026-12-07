"""Bounded official DSADS run, kept separate from the unified course experiment."""

import argparse
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
import urllib.error
import urllib.request

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.algorithms.sdmix import large_margin_loss
from src.data.acquire import digest, write_json
from src.training.run import provenance

COMMIT = 'a9a986f1720569015cff7a48d7f59fe22675e142'
SNAPSHOT = Path('original/robustlearn')
OUT = Path('artifacts/pilot/author_check')


def fetch(url):
    headers = {'User-Agent': 'SDMix-course-author-audit'}
    if url.startswith('https://api.github.com/') and os.environ.get('GITHUB_TOKEN'):
        headers['Authorization'] = 'Bearer ' + os.environ['GITHUB_TOKEN']
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
        return response.read()


def snapshot():
    manifest = SNAPSHOT / 'snapshot.json'
    if manifest.exists():
        record = json.loads(manifest.read_text())
        if record['commit'] != COMMIT:
            raise ValueError('Unexpected author snapshot commit')
        for item in record['files']:
            if digest(SNAPSHOT / item['path'])['sha256'] != item['sha256']:
                raise ValueError('Author snapshot changed')
        return record
    base = 'https://api.github.com/repos/microsoft/robustlearn'
    tree = json.loads(fetch(f'{base}/git/trees/{COMMIT}?recursive=1'))['tree']
    files = []
    for item in tree:
        path = item['path']
        if item['type'] != 'blob' or not (path == 'LICENSE' or
                path.startswith('sdmix/') and path.endswith(('.py', '.txt', '.md'))):
            continue
        data = base64.b64decode(json.loads(fetch(item['url']))['content'])
        target = SNAPSHOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        files.append({'path': path, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
    record = {'repository': 'https://github.com/microsoft/robustlearn', 'commit': COMMIT,
              'license': 'MIT', 'files': files}
    write_json(manifest, record)
    return record


def compare_margin():
    path = SNAPSHOT / 'sdmix/loss/margin_loss.py'
    spec = importlib.util.spec_from_file_location('author_margin', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(7)
    feature = torch.randn(16, 8, requires_grad=True)
    classifier = torch.nn.Linear(8, 6)
    logits, labels = classifier(feature), torch.arange(16) % 6
    a = module.LargeMarginLoss(gamma=1., top_k=2, loss_type='avg_top_k', reduce='none')(logits, labels, [feature])
    b = large_margin_loss(logits, labels, feature, gamma=1., top_k=2)
    torch.testing.assert_close(a, b)
    ga, = torch.autograd.grad(a.mean(), classifier.weight, retain_graph=True)
    gb, = torch.autograd.grad(b.mean(), classifier.weight)
    torch.testing.assert_close(ga, gb)
    return {'status': 'PASS', 'loss_max_abs_error': float((a - b).abs().max().detach()),
            'classifier_gradient_max_abs_error': float((ga - gb).abs().max()), 'cases': 16}


def probe_author_data():
    probes = []
    for name in ('x', 'y'):
        url = f'https://wjdcloud.blob.core.windows.net/dataset/lwdata/act/dsads/dsads/dsads_{name}.npy'
        try:
            request = urllib.request.Request(url, headers={'Range': 'bytes=0-127'})
            with urllib.request.urlopen(request, timeout=30) as response:
                probes.append({'url': url, 'status': response.status,
                               'body_prefix': response.read(128).decode('utf-8', errors='replace')})
        except urllib.error.HTTPError as error:
            probes.append({'url': url, 'status': error.code,
                           'body_prefix': error.read(2048).decode('utf-8', errors='replace')})
        except (urllib.error.URLError, TimeoutError):
            probes.append({'url': url, 'status': 'NETWORK_FAILED'})
    return probes


def run_rebuilt(steps):
    x = np.load('data/processed/dsads_rebuilt/dsads/dsads_x.npy', allow_pickle=False)
    y = np.load('data/processed/dsads_rebuilt/dsads/dsads_y.npy', allow_pickle=False)
    if x.shape != (45600, 9, 125) or y.shape != (45600, 3):
        raise ValueError('Unexpected rebuilt DSADS layout')
    # Author ActList.comb_position concatenates the five position blocks in this order.
    people, activity = y[::5, 1], y[::5, 0]
    expected = np.repeat(y[::5, :2], 5, axis=0)
    np.testing.assert_array_equal(y[:, :2], expected)
    np.testing.assert_array_equal(y[:, 2], np.tile(np.arange(5), len(y) // 5))
    full = x.reshape(-1, 5, 9, 125).reshape(-1, 45, 1, 125)
    # CPU compatibility copy; never edit the fixed author snapshot.
    root = Path('original/robustlearn-cpu/sdmix')
    changes = []
    for path in (SNAPSHOT / 'sdmix').rglob('*.py'):
        text = path.read_text(encoding='utf-8')
        converted, count = re.subn(r'\.cuda\(\s*\)', '.cpu()', text)
        dest = root / path.relative_to(SNAPSHOT / 'sdmix')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(converted, encoding='utf-8')
        if count:
            changes.append({'path': path.relative_to(SNAPSHOT).as_posix(), 'cuda_to_cpu': count})
    sys.path.insert(0, str(root.resolve()))
    from alg.algs.SDMix import SDMix
    args = SimpleNamespace(dataset='dsads', bottleneck=256, layer='bn', num_classes=19,
                           classifier='linear', normstyle='max', disttype='2-norm',
                           mixup_ld_margin=100., top_k=2, ldmarginlosstype='avg_top_k', mixupalpha=.1)
    torch.manual_seed(7); np.random.seed(7); torch.set_num_threads(2)
    algorithm = SDMix(args).cpu()
    loaders, cohorts = [], []
    for domain, group in enumerate(((2, 3), (4, 5), (6, 7))):
        mask = np.isin(people, group)
        data = TensorDataset(torch.from_numpy(full[mask]), torch.from_numpy(activity[mask]),
                             torch.full((int(mask.sum()),), domain, dtype=torch.long))
        loaders.append(DataLoader(data, batch_size=64, shuffle=False))
        cohorts.append({'zero_based_subjects': list(group), 'windows': int(mask.sum())})
    start = perf_counter()
    algorithm.update_r(loaders, 19)
    radii = np.array([[float(v) for v in row] for row in algorithm.class_r])
    if not np.isfinite(radii).all() or (radii <= 0).any():
        raise FloatingPointError('Official radius estimator is not positive/finite on real DSADS')
    optimizer = torch.optim.Adam(algorithm.parameters(), lr=.01, weight_decay=.0005, betas=(.5, .9))
    # Real source minibatches shuffled once per domain; no held-out group is evaluated.
    batches = [iter(DataLoader(loader.dataset, batch_size=32, shuffle=True)) for loader in loaders]
    losses = []
    for step in range(steps):
        loss = algorithm.update([next(it) for it in batches], optimizer, None)['class']
        if not np.isfinite(loss):
            raise FloatingPointError('Official SDMix produced nonfinite loss')
        losses.append(loss)
        print(f'Official DSADS CPU source update {step + 1}/{steps}: loss={loss:.6f}', flush=True)
    return {'status': 'PASS', 'scope': 'bounded real source training; not full paper accuracy reproduction',
            'steps': steps, 'losses': losses, 'elapsed_s': perf_counter() - start,
            'cohorts': cohorts, 'held_out_group': [0, 1], 'held_out_group_evaluated': False,
            'input_shape': [45, 1, 125], 'radius_min': float(radii.min()), 'radius_max': float(radii.max()),
            'changes': changes, 'normalization': 'official-source raw values; original NPY normalization UNKNOWN',
            'source_archive': digest(Path('data/raw/dsads/dsads_256.zip')),
            'rebuilt_arrays': [digest(Path(f'data/processed/dsads_rebuilt/dsads/dsads_{v}.npy')) for v in ('x', 'y')]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild-and-run', action='store_true')
    parser.add_argument('--steps', type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    record = {'status': 'RUNNING', 'author_snapshot': snapshot(), 'margin_parity': compare_margin(),
              'author_data_probes': probe_author_data(), 'provenance': provenance(),
              'full_paper_accuracy': 'NOT RUN', 'rebuilt_run': {'status': 'NOT RUN'}}
    write_json(OUT / 'result.json', record)
    if args.rebuild_and_run:
        try:
            subprocess.run([sys.executable, '-u', '-m', 'src.data.acquire', 'dsads'], check=True)
            if not Path('data/processed/dsads_rebuilt/dsads').exists():
                subprocess.run([sys.executable, '-u', '-m', 'src.data.rebuild_dsads'], check=True)
            record['rebuilt_run'] = run_rebuilt(args.steps)
        except Exception as error:
            record['rebuilt_run'] = {'status': 'FAILED', 'error_type': type(error).__name__, 'message': str(error)}
            record['status'] = 'FAILED'
            write_json(OUT / 'result.json', record)
            raise
    record['status'] = 'PASS' if record['rebuilt_run']['status'] == 'PASS' else 'PARTIAL'
    write_json(OUT / 'result.json', record)
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
