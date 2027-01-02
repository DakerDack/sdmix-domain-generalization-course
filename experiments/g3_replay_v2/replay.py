"""Bounded G3 Replay V2. Source preparation/training and final evaluation are separate modes."""

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import csv
import ctypes
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
from time import perf_counter
import traceback
import zipfile
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def event(kind, **items):
    with (HERE / 'runs.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'utc': now(), 'event': kind, **items}, ensure_ascii=False, allow_nan=False) + '\n')


def memory_available():
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (key, ctypes.c_ulonglong) for key in ['total', 'available', 'page', 'freepage', 'virtual', 'freevirtual', 'extended']]
    m = Memory()
    m.length = ctypes.sizeof(m)
    if os.name == 'nt' and ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        return m.available
    return 0


def array_sha(array):
    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(json.dumps(list(array.shape)).encode())
    h.update(array.tobytes(order='C'))
    return h.hexdigest()


def state_sha(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(array_sha(tensor.detach().cpu().contiguous().numpy()).encode())
    return h.hexdigest()


def run_id(job):
    return '__'.join(str(job[k]) for k in ['direction', 'method', 'strategy', 'seed'])


def check_plan():
    frozen = read(HERE / 'plan.sha256.json')
    if sha(HERE / 'plan.json') != frozen['sha256']:
        raise ValueError('Preregistered plan changed')
    plan = read(HERE / 'plan.json')
    for path, expected in plan['code_sha256'].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f'Frozen code changed: {path}')
    for path, expected in plan['input_config_sha256'].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f'Frozen config changed: {path}')
    return plan


def init_plan():
    if (HERE / 'plan.json').exists():
        raise FileExistsError('Existing preregistration preserved')
    cfg = read(ROOT / 'configs/experiments/stage_b_final.v2.approved.json')['training_config']
    cfg = {**cfg, 'epochs': 50}
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    extras = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard', '-z'], cwd=ROOT).decode().split('\0')
    protected = {p: sha(ROOT / p) for p in files + extras if p and (ROOT / p).is_file()
                 and not p.startswith('experiments/g3_replay_v2/')}
    write(HERE / 'protected_before.json', {'created_utc': now(), 'files': protected})
    code = [*sorted((ROOT / 'src').rglob('*.py')), HERE / 'replay.py', HERE / 'test_replay.py']
    jobs = [dict(direction=d, method=m, strategy=lr, seed=s)
            for d in cfg['directions'] for m in ['erm', 'sdmix']
            for s in cfg['seeds'] for lr in ['constant', 'step25']]
    plan = {
        'name': 'G3 Replay V2: 50 Epoch paired CPU budget experiment',
        'created_utc': now(), 'status': 'PREREGISTERED_FROZEN',
        'authorization': 'User explicitly approved 24 fresh 50-epoch CPU runs and one frozen unified exploratory target evaluation',
        'parent_git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'working_tree_status_before': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True).strip(),
        'training_config': cfg, 'jobs': jobs, 'number_of_runs': 24,
        'learning_rate_strategies': {'constant': {'epochs1_50': 0.001},
                                     'step25': {'epochs1_25': 0.001, 'epochs26_50': 0.0001,
                                                'scheduler': 'StepLR(step_size=25,gamma=0.1), step AFTER epoch logging/checkpoint'}},
        'train_from_scratch': True, 'early_stopping': False, 'warmup': False,
        'checkpoint_policy': 'Every epoch saves complete model/Adam/scheduler/RNG state. Retain fixed20/25/50, best_source20/25/50; strict improvement only, earliest ties.',
        'selection': 'Only source-validation Macro-F1; no target feedback',
        'target_protocol': {
            'authorization': 'Allowed only after all 24 complete and model/config/selector fingerprints frozen',
            'status': 'EXPLORATORY_PREVIOUSLY_OBSERVED_G3_TARGET_NOT_BLIND',
            'datasets': ['uci_har', 'pamap2'],
            'subjects': 'Original G3 all eligible target subjects/windows; G1 preprocessing unchanged',
            'normalization': 'Only each checkpoint source-training mean and scale; model.eval; no target statistics update',
            'checkpoints_per_run': ['best_source20', 'best_source25', 'best_source50', 'fixed20', 'fixed25', 'fixed50'],
            'deduplication': 'Evaluate each unique run/epoch once in a single final pass, then map frozen aliases; no target-based choice',
            'budget_comparison': 'Source-selected best epochs <=20 versus <=50 within each new run; never compare only last20 versus best50',
            'target_feedback': 'Reporting only; cannot determine next budget or learning rate'
        },
        'analysis': {
            'metrics': ['accuracy', 'macro_f1', 'balanced_accuracy', 'class_recall'],
            'seed_summary': 'All seeds 7/17/27; mean, sample SD(ddof=1), observed min-max, paired deltas; seeds are not independent people',
            'stability': 'Epoch41-50 source-validation F1 SD/range per seed; seed SD of source-selected best and paired target results',
            'static_classes': ['sitting', 'standing', 'lying'],
            'collapse_flag': 'Source or target recall<0.05 with nonzero support, reported descriptively per class',
            'recommendation_source_only': 'Consider future100 only if mean best50-best20 sourceF1>=0.01, >=2/3 seeds improve, no source static recall mean drop>0.05, and all3 seeds epoch41-50 OLS fitted9-interval sourceF1 improvement>=0.005. Otherwise do not recommend100/150. No automatic continuation.',
            'caution': 'Best50 >= best20 on reused source validation is mechanically favored by more checkpoint opportunities, not independent proof of improved generalization'
        },
        'environment': {**{name: version(name) for name in ['torch', 'numpy', 'scipy', 'pandas', 'scikit-learn']},
                        'python': platform.python_version(), 'platform': platform.platform(), 'device': 'cpu', 'threads_per_worker': 2},
        'parallelism': {'first_full_run': 1, 'maximum_workers': 2, 'launch_second_only_if_available_memory_GiB': 1.5},
        'code_sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in code},
        'input_config_sha256': {str(p): sha(ROOT / p) for p in [
            'configs/experiments/stage_b_final.v2.approved.json', 'configs/data/stage_a.v1.json', 'configs/protocol.v1.json']},
        'estimated_optimizer_updates': 60600,
        'history_policy': 'G3, V1-V7, reports, PPT and final packages read-only; no other datasets or candidates'
    }
    write(HERE / 'plan.json', plan)
    write(HERE / 'plan.sha256.json', {'sha256': sha(HERE / 'plan.json'), 'frozen_utc': now()})
    event('PLAN_FROZEN', sha256=sha(HERE / 'plan.json'), runs=24)
    print('PLAN FROZEN', sha(HERE / 'plan.json'), flush=True)


def prepare(direction):
    plan = check_plan()
    import numpy as np
    from src.data.source import load_source
    from src.data.preprocess import TRAIN, VALID
    from src.data.protocol import DIRECTIONS
    dataset = DIRECTIONS[direction][0]
    destination = HERE / 'source_inputs' / direction
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    archive = read(ROOT / 'artifacts/data_manifest/stage_a_audit' / f'{dataset}_archive.json')
    for item in [archive['outer'], *archive['nested']]:
        assert sha(ROOT / item['path']) == item['sha256']
    # Validate every extracted file consumed by the frozen reader against official ZIP CRC.
    release = ROOT / 'data/raw' / dataset / 'extracted' / ('UCI HAR Dataset' if dataset == 'uci_har' else 'PAMAP2_Dataset')
    paths = list(release.glob('*/Inertial Signals/total_acc_*.txt')) + list(release.glob('*/y_*.txt')) + list(release.glob('*/subject_*.txt')) if dataset == 'uci_har' else list((release / 'Protocol').glob('subject*.dat'))
    file_records = []
    with zipfile.ZipFile(ROOT / archive['nested'][0]['path']) as z:
        for path in sorted(paths):
            entry = z.getinfo(release.name + '/' + path.relative_to(release).as_posix())
            crc, size = 0, 0
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                    crc = zlib.crc32(block, crc)
                    size += len(block)
            assert crc == entry.CRC and size == entry.file_size, path
            file_records.append({'relative_path': path.relative_to(release).as_posix(), 'bytes': size, 'sha256': sha(path), 'zip_crc_verified': True})
    source = load_source(direction)
    norm = source.fit_normalizer()
    train, valid = norm.apply(source.partition(TRAIN)), norm.apply(source.partition(VALID))
    reference = read(ROOT / 'artifacts/results/g3_v1/source' / direction / 'erm/7/result.json')
    assert list(train.X.shape) == reference['source_summary']['train_shape']
    assert list(valid.X.shape) == reference['source_summary']['validation_shape']
    assert list(norm.fit_subjects) == reference['normalization']['fit_subjects']
    assert np.allclose(norm.mean, reference['normalization']['mean'], atol=1e-8, rtol=0)
    assert np.allclose(norm.scale, reference['normalization']['scale'], atol=1e-8, rtol=0)
    users = sorted(train.metadata.domain_id.unique())
    domain = np.asarray([users.index(user) for user in train.metadata.domain_id], dtype=np.int64)
    arrays = {'X': train.X, 'y': train.y, 'domain': domain, 'Xv': valid.X, 'yv': valid.y,
              'validation_subject_id': np.asarray(valid.metadata.subject_id.tolist(), dtype=np.str_)}
    np.savez(destination / 'source.npz', **arrays)
    record = {'direction': direction, 'source_dataset': dataset, 'target_accessed': False,
              'train_shape': list(train.X.shape), 'validation_shape': list(valid.X.shape),
              'train_subjects': list(norm.fit_subjects), 'validation_subjects': list(source.split.validation),
              'normalization': {'mean': norm.mean.tolist(), 'scale': norm.scale.tolist(),
                                'fit_subjects': list(norm.fit_subjects), 'train_windows': norm.n_windows},
              'array_sha256': {k: array_sha(v) for k, v in arrays.items()},
              'train_metadata_sha256': hashlib.sha256(train.metadata.to_csv(index=False).encode()).hexdigest(),
              'validation_metadata_sha256': hashlib.sha256(valid.metadata.to_csv(index=False).encode()).hexdigest(),
              'train_class_counts': np.bincount(train.y, minlength=6).tolist(),
              'validation_class_counts': np.bincount(valid.y, minlength=6).tolist(),
              'source_npz_sha256': sha(destination / 'source.npz'), 'raw_files': file_records,
              'normalization_matches_G3': True, 'exclusions': source.exclusions,
              'created_utc': now(), 'plan_sha256': sha(HERE / 'plan.json')}
    assert set(record['train_subjects']).isdisjoint(record['validation_subjects'])
    write(destination / 'manifest.json', record)
    print('PREPARED', direction, record['train_shape'], record['validation_shape'], flush=True)


def training_guard(direction):
    """Deny raw/processed datasets and the other direction's cache in each training process."""
    allowed = (HERE / 'source_inputs' / direction).resolve()
    raw = (ROOT / 'data').resolve()
    inputs = (HERE / 'source_inputs').resolve()
    target = (HERE / 'target_inputs').resolve()
    def guard(name, arguments):
        if name != 'open' or not arguments or not isinstance(arguments[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(arguments[0])).resolve()
        if path.is_relative_to(raw) or path.is_relative_to(target) or (path.is_relative_to(inputs) and not path.is_relative_to(allowed)):
            raise PermissionError(f'Training source-only guard blocked: {path}')
    sys.addaudithook(guard)


def train(job):
    plan = check_plan()
    import numpy as np
    import torch
    from torch.nn import functional as F
    from src.algorithms.sdmix import class_radii, mixed_loss, pair_indices
    from src.baselines.rf import score
    from src.models.cnn import ActivityCNN
    from src.training.run import extract
    training_guard(job['direction'])
    identifier = run_id(job)
    out = HERE / 'runs' / identifier
    weights = HERE / 'checkpoints' / identifier
    if out.exists() or weights.exists():
        raise FileExistsError(f'Existing run preserved: {identifier}')
    out.mkdir(parents=True)
    weights.mkdir(parents=True)
    original_stdout = sys.stdout
    with (out / 'training.txt').open('x', encoding='utf-8', buffering=1) as log:
        sys.stdout = log
        try:
            cfg = plan['training_config']
            write(out / 'config.json', {'job': job, 'training_config': cfg, 'plan_sha256': sha(HERE / 'plan.json')})
            start = perf_counter()
            random.seed(job['seed']); np.random.seed(job['seed']); torch.manual_seed(job['seed'])
            torch.set_num_threads(cfg['threads'])
            torch.use_deterministic_algorithms(True)
            data_root = HERE / 'source_inputs' / job['direction']
            meta = read(data_root / 'manifest.json')
            assert sha(data_root / 'source.npz') == meta['source_npz_sha256']
            with np.load(data_root / 'source.npz', allow_pickle=False) as bundle:
                data = {key: bundle[key] for key in bundle.files}
            for key, value in data.items():
                assert array_sha(value) == meta['array_sha256'][key]
            x, y, domain = [torch.from_numpy(data[key]) for key in ['X', 'y', 'domain']]
            xv, yv = torch.from_numpy(data['Xv']), data['yv']
            labels = read(ROOT / 'configs/protocol.v1.json')['labels']
            model = ActivityCNN(classes=6, bottleneck=cfg['bottleneck'])
            assert sum(p.numel() for p in model.parameters()) == 26118
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.1) if job['strategy'] == 'step25' else None
            order_rng = torch.Generator().manual_seed(job['seed'])
            pair_rng = torch.Generator().manual_seed(job['seed'] + 1000)
            mix_rng = np.random.default_rng(job['seed'] + 2000)
            radii = torch.ones(len(meta['train_subjects']), 6)
            history, best = [], None
            for epoch in range(1, 51):
                tick = perf_counter()
                lr = optimizer.param_groups[0]['lr']
                assert math.isclose(lr, 0.0001 if job['strategy'] == 'step25' and epoch >= 26 else 0.001, rel_tol=0, abs_tol=1e-15)
                model.eval()
                if job['method'] == 'sdmix':
                    radii = class_radii(extract(model, x, cfg['batch_size']), y, domain,
                                        domains=len(meta['train_subjects']), classes=6, robust=False,
                                        quantile=cfg['robust_quantile'], shrink=cfg['robust_shrink'],
                                        momentum=cfg['radius_momentum'], previous=None)
                model.train()
                losses = []
                order = torch.randperm(len(x), generator=order_rng)
                for ids in order.split(cfg['batch_size']):
                    optimizer.zero_grad(set_to_none=True)
                    partner = pair_indices(y, domain, ids, balanced=False,
                                           same_class_probability=cfg['same_class_probability'], generator=pair_rng)
                    lam = float(mix_rng.beta(cfg['alpha'], cfg['alpha']))
                    loss, _ = mixed_loss(model, x, y, domain, partner, anchors=ids, lam=lam,
                                         radii=radii, method=job['method'], gamma=cfg['gamma'], top_k=cfg['top_k'])
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite training loss')
                    loss.backward()
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise FloatingPointError('Nonfinite gradient')
                    optimizer.step()
                    losses.append(float(loss.detach()))
                model.eval()
                with torch.no_grad():
                    logits = torch.cat([model(part) for part in xv.split(cfg['batch_size'])])
                    prediction = logits.argmax(1).numpy()
                    validation_ce = float(F.cross_entropy(logits, torch.from_numpy(yv)))
                metrics = score(yv, prediction, labels)
                if best is None or metrics['macro_f1'] > best['macro_f1']:
                    best = {'epoch': epoch, 'macro_f1': metrics['macro_f1']}
                # Save scheduler/RNG state for the NEXT epoch; lr_used remains the actual epoch LR.
                if scheduler:
                    scheduler.step()
                model_hash = state_sha(model.state_dict())
                checkpoint = weights / f'epoch_{epoch:03d}.pt'
                np_state = np.random.get_state()
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                            'scheduler': scheduler.state_dict() if scheduler else None,
                            'epoch': epoch, 'lr_used': lr, 'next_lr': optimizer.param_groups[0]['lr'],
                            'job': job, 'config': cfg, 'plan_sha256': sha(HERE / 'plan.json'),
                            'normalization': meta['normalization'], 'best': dict(best),
                            'random_state': random.getstate(), 'numpy_state': [np_state[0], np_state[1].tolist(), *np_state[2:]],
                            'torch_state': torch.get_rng_state(), 'order_rng': order_rng.get_state(),
                            'pair_rng': pair_rng.get_state(), 'mix_rng': mix_rng.bit_generator.state,
                            'radii': radii, 'model_state_sha256': model_hash}, checkpoint)
                row = {'run_id': identifier, **job, 'epoch': epoch, 'training_loss': float(np.mean(losses)),
                       'source_validation_ce': validation_ce, 'source_validation_macro_f1': metrics['macro_f1'],
                       'source_validation_accuracy': metrics['accuracy'],
                       'source_validation_balanced_accuracy': metrics['balanced_accuracy'],
                       'learning_rate': lr, 'next_learning_rate': optimizer.param_groups[0]['lr'],
                       'elapsed_s': perf_counter() - tick, 'best_epoch': best['epoch'],
                       'optimizer_steps': len(losses), 'model_state_sha256': model_hash,
                       'checkpoint_sha256': sha(checkpoint), 'source_validation': metrics}
                history.append(row)
                with (out / 'history.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                print(f"epoch={epoch}/50 lr={lr:.8f} loss={row['training_loss']:.8f} source_ce={validation_ce:.8f} source_f1={metrics['macro_f1']:.8f} best={best['epoch']} seconds={row['elapsed_s']:.3f}", flush=True)
            selectors = {f'best_source{limit}': max(history[:limit], key=lambda row: row['source_validation_macro_f1'])['epoch'] for limit in [20, 25, 50]}
            selectors.update({f'fixed{epoch}': epoch for epoch in [20, 25, 50]})
            for name, epoch in selectors.items():
                shutil.copyfile(weights / f'epoch_{epoch:03d}.pt', weights / f'{name}.pt')
            write(out / 'result.json', {'status': 'PASS', 'job': job, 'epochs': 50, 'selectors': selectors,
                                       'target_accessed': False, 'total_seconds': perf_counter() - start,
                                       'parameters': 26118, 'source_manifest_sha256': sha(data_root / 'manifest.json'),
                                       'plan_sha256': sha(HERE / 'plan.json'), 'best': best,
                                       'checkpoint_sha256': {name: sha(weights / f'{name}.pt') for name in selectors}})
            write_csv(out / 'metrics.csv', [{k: v for k, v in row.items() if k != 'source_validation'} for row in history])
            return {'status': 'PASS', 'job': job, 'seconds': perf_counter() - start}
        except Exception:
            failure = {'status': 'FAILED', 'job': job, 'utc': now(), 'traceback': traceback.format_exc(), 'target_accessed': False}
            write(out / 'failure.json', failure)
            print(failure['traceback'], flush=True)
            raise
        finally:
            sys.stdout = original_stdout


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dispatch(first=False):
    plan = check_plan()
    jobs = plan['jobs'][:1] if first else plan['jobs'][1:]
    if not first:
        assert read(HERE / 'runs' / run_id(plan['jobs'][0]) / 'result.json')['status'] == 'PASS'
    pending = list(jobs)
    active = {}
    with ProcessPoolExecutor(max_workers=2 if not first else 1) as pool:
        while pending or active:
            capacity = 1 if first or memory_available() < 1.5 * 2**30 else 2
            while pending and len(active) < capacity:
                job = pending.pop(0)
                event('TRAIN_START', job=job, available_memory_bytes=memory_available(), active_before=len(active))
                print('RUN', run_id(job), 'active', len(active) + 1, flush=True)
                active[pool.submit(train, job)] = job
            done, _ = wait(active, timeout=15, return_when=FIRST_COMPLETED)
            for future in done:
                job = active.pop(future)
                try:
                    result = future.result()
                    event('TRAIN_COMPLETE', **result)
                    print('DONE', run_id(job), round(result['seconds'], 2), flush=True)
                except Exception:
                    event('TRAIN_FAILED', job=job, traceback=traceback.format_exc())
                    raise


def freeze():
    plan = check_plan()
    if (HERE / 'evaluation_freeze.json').exists():
        raise FileExistsError('Evaluation freeze already exists')
    runs = []
    for job in plan['jobs']:
        identifier = run_id(job)
        out = HERE / 'runs' / identifier
        result = read(out / 'result.json')
        history = [json.loads(line) for line in (out / 'history.jsonl').read_text(encoding='utf-8').splitlines()]
        assert result['status'] == 'PASS' and len(history) == 50
        assert [r['epoch'] for r in history] == list(range(1, 51))
        assert sum(r['optimizer_steps'] for r in history) == (2900 if job['direction'].startswith('uci') else 2150)
        for row in history:
            path = HERE / 'checkpoints' / identifier / f"epoch_{row['epoch']:03d}.pt"
            assert sha(path) == row['checkpoint_sha256']
        paired = {**job, 'strategy': 'constant'}
        other_path = HERE / 'runs' / run_id(paired) / 'history.jsonl'
        other = [json.loads(line) for line in other_path.read_text(encoding='utf-8').splitlines()]
        assert all(a['model_state_sha256'] == b['model_state_sha256'] for a, b in zip(history[:25], other[:25]))
        for name, epoch in result['selectors'].items():
            assert sha(HERE / 'checkpoints' / identifier / f'{name}.pt') == history[epoch-1]['checkpoint_sha256']
        runs.append({'job': job, 'selectors': result['selectors'],
                     'model_checkpoints': {name: {'epoch': epoch, 'sha256': result['checkpoint_sha256'][name]} for name, epoch in result['selectors'].items()},
                     'result_sha256': sha(out / 'result.json'), 'history_sha256': sha(out / 'history.jsonl')})
    write(HERE / 'evaluation_freeze.json', {'status': 'FROZEN_AFTER_24_COMPLETE', 'created_utc': now(),
                                          'plan_sha256': sha(HERE / 'plan.json'), 'runs': runs,
                                          'target_protocol': plan['target_protocol'], 'prefix25_tensor_parity': True})
    event('MODELS_AND_SELECTORS_FROZEN', sha256=sha(HERE / 'evaluation_freeze.json'), completed=24)
    print('FROZEN: all24, all1200 epoch hashes, paired first25 tensor equality', flush=True)


def evaluate():
    plan = check_plan()
    frozen = read(HERE / 'evaluation_freeze.json')
    assert frozen['status'] == 'FROZEN_AFTER_24_COMPLETE' and len(frozen['runs']) == 24
    if (HERE / 'target_evaluation_started.json').exists():
        raise FileExistsError('One-pass target evaluation already started; preserve evidence and investigate')
    import numpy as np
    import torch
    from src.baselines.rf import score
    from src.models.cnn import ActivityCNN
    from analysis.export_target import export
    from src.data.protocol import DIRECTIONS
    from src.training.run import predict
    for run in frozen['runs']:
        out = HERE / 'runs' / run_id(run['job'])
        assert sha(out / 'result.json') == run['result_sha256']
        assert sha(out / 'history.jsonl') == run['history_sha256']
        for name, record in run['model_checkpoints'].items():
            assert sha(HERE / 'checkpoints' / run_id(run['job']) / f'{name}.pt') == record['sha256']
    write(HERE / 'target_evaluation_started.json', {'utc': now(), 'evaluation_freeze_sha256': sha(HERE / 'evaluation_freeze.json'), 'scope': plan['target_protocol']['status']})
    event('UNIFIED_TARGET_EVALUATION_STARTED', freeze_sha256=sha(HERE / 'evaluation_freeze.json'))
    for target in ['uci_har', 'pamap2']:
        manifest = export(target, ROOT / 'configs/experiments/stage_b_final.v2.approved.json',
                          HERE / 'target_inputs' / f'{target}.npz', HERE / 'target_inputs' / f'{target}_manifest.json')
        old = read(ROOT / 'artifacts/results/g3_v1/target_manifests' / f'target_manifest_{target}.json')
        for key in ['shape', 'windows', 'subjects', 'per_subject', 'per_class']:
            assert manifest[key] == old[key], key
    torch.set_num_threads(2)
    labels = read(ROOT / 'configs/protocol.v1.json')['labels']
    count = 0
    for run in frozen['runs']:
        job = run['job']; identifier = run_id(job)
        with np.load(HERE / 'target_inputs' / f"{DIRECTIONS[job['direction']][1]}.npz", allow_pickle=False) as bundle:
            x, y, subjects = bundle['X'], bundle['y'], bundle['subject_id']
        for epoch in sorted(set(run['selectors'].values())):
            checkpoint_path = HERE / 'checkpoints' / identifier / f'epoch_{epoch:03d}.pt'
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
            norm = checkpoint['normalization']
            standardized = ((x - np.asarray(norm['mean'])[None, :, None]) / np.asarray(norm['scale'])[None, :, None]).astype(np.float32)
            model = ActivityCNN(bottleneck=plan['training_config']['bottleneck'])
            model.load_state_dict(checkpoint['model']); model.eval()
            original_state = state_sha(model.state_dict())
            predicted = predict(model, torch.from_numpy(standardized), 128)
            assert state_sha(model.state_dict()) == original_state
            result = {'status': 'PASS', 'scope': plan['target_protocol']['status'], 'job': job, 'epoch': epoch,
                      'aliases': [name for name, e in run['selectors'].items() if e == epoch],
                      'checkpoint_sha256': sha(checkpoint_path), 'model_state_sha256': original_state,
                      'target_input_sha256': sha(HERE / 'target_inputs' / f"{DIRECTIONS[job['direction']][1]}.npz"),
                      'normalization_fitted_on_target': False, 'model_unchanged_after_eval': True,
                      'overall': score(y, predicted, labels),
                      'subjects': {str(s): score(y[subjects == s], predicted[subjects == s], labels) for s in sorted(set(subjects.tolist()))}}
            write(HERE / 'target_results' / identifier / f'epoch_{epoch:03d}.json', result)
            count += 1
        print('EVALUATED', identifier, 'unique_epochs', len(set(run['selectors'].values())), flush=True)
    event('UNIFIED_TARGET_EVALUATION_COMPLETE', unique_model_epoch_evaluations=count)
    write(HERE / 'target_evaluation_complete.json', {'status': 'PASS', 'utc': now(), 'unique_model_epoch_evaluations': count, 'aliases': 144, 'training_runs': 24})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['init', 'prepare', 'first', 'remaining', 'freeze', 'evaluate'])
    parser.add_argument('--direction')
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.mode == 'init': init_plan()
    elif args.mode == 'prepare': prepare(args.direction)
    elif args.mode in ['first', 'remaining']: dispatch(args.mode == 'first')
    elif args.mode == 'freeze': freeze()
    elif args.mode == 'evaluate': evaluate()


if __name__ == '__main__':
    main()
