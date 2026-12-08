"""Fixed-budget source development; USC-HAD has no reader in this module."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import subprocess
from time import perf_counter

import numpy as np
import torch

from src.algorithms.sdmix import SEMANTIC, class_radii, mixed_loss, pair_indices
from src.baselines.rf import score
from src.data.acquire import digest, write_json
from src.data.preprocess import TRAIN, VALID, combine
from src.models.cnn import ActivityCNN
from src.performance_v2.data import CONFIG, apply_normalizer, config, describe, fit_normalizer, load_development, validate_development
from src.performance_v2.physics import representation, rotations, stress_matrices
from src.training.run import extract, predict

MODES = {'uci_only': ['uci_har'], 'pam_only': ['pamap2'], 'pooled': ['uci_har', 'pamap2']}


def validate_request(mode, candidate, seed, cfg):
    if cfg.get('holdout_status') != 'HOLDOUT_NOT_OPENED':
        raise PermissionError('This entry is source development only')
    if mode not in MODES or seed not in cfg['seeds'] or candidate not in cfg['candidates']:
        raise ValueError('Undeclared development mode, seed or candidate')
    if cfg['epochs'] < 1 or cfg['batch_size'] < 2 or cfg['threads'] != 2:
        raise ValueError('Invalid development budget')


def provenance():
    paths = sorted(p for folder in ('src', 'configs/performance_v2') for p in Path(folder).rglob('*')
                   if p.is_file() and p.suffix in ('.py', '.json'))
    return {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'working_tree_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
            'code_and_configs': [digest(p) for p in paths],
            'python': platform.python_version(), 'platform': platform.platform(),
            'environment': {n: version(n) for n in ('torch', 'numpy', 'scipy', 'pandas', 'scikit-learn')},
            'torch_backend': torch.__config__.show(), 'logical_cpus': __import__('os').cpu_count()}


def view(model, windows, candidate, normalizer, cfg):
    x = representation(windows.X, candidate['representation'])
    x = torch.from_numpy(apply_normalizer(x, normalizer))
    return predict(model, x, cfg['batch_size'])


def train_one(mode, candidate, seed, cfg, output, data):
    validate_request(mode, candidate, seed, cfg)
    if output.exists():
        raise FileExistsError('Existing development experiment preserved')
    if set(data) != set(cfg['datasets']):
        raise PermissionError('Only both declared development releases may be supplied')
    for w in data.values():
        validate_development(w)
    output.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(cfg['threads']); torch.use_deterministic_algorithms(True)
    train_sets = MODES[mode]
    train = combine([data[d].take(np.flatnonzero(data[d].metadata.split.eq(TRAIN).to_numpy())) for d in train_sets], 64)
    valid = {d: w.take(np.flatnonzero(w.metadata.split.eq(VALID).to_numpy())) for d, w in data.items()}
    physical = representation(train.X, candidate['representation'])
    norm = fit_normalizer(physical, train.metadata, candidate['normalization'])
    clean_train = torch.from_numpy(apply_normalizer(physical, norm))
    y = torch.from_numpy(train.y)
    users = sorted(train.metadata.subject_id.unique())
    domain = torch.tensor([users.index(u) for u in train.metadata.subject_id], dtype=torch.long)
    model = ActivityCNN(channels=physical.shape[1], classes=5, bottleneck=cfg['bottleneck'])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    order_rng = torch.Generator().manual_seed(seed)
    pair_rng = torch.Generator().manual_seed(seed + 1000)
    mix_rng = np.random.default_rng(seed + 2000)
    rotation_rng = torch.Generator().manual_seed(seed + 3000)
    method = candidate['method']
    radii = torch.ones(len(users), 5)
    previous, best = None, None
    history, steps = [], 0
    train_start = perf_counter()
    for epoch in range(1, cfg['epochs'] + 1):
        epoch_start = perf_counter()
        # One independent proper rotation per source-training window per epoch.
        # Same augmented view is used for radii, anchors and partners that epoch.
        x = clean_train
        if candidate['rotate_train']:
            augmented = (rotations(len(physical), rotation_rng) @ torch.from_numpy(physical)).numpy()
            x = torch.from_numpy(apply_normalizer(augmented, norm))
        model.eval()
        if method in SEMANTIC:
            radii = class_radii(extract(model, x, cfg['batch_size']), y, domain,
                                domains=len(users), classes=5, robust=method == 'sdmix_ab',
                                quantile=cfg['robust_quantile'], shrink=cfg['robust_shrink'],
                                momentum=cfg['radius_momentum'], previous=previous)
            previous = radii
        model.train()
        losses = []
        for anchors in torch.randperm(len(x), generator=order_rng).split(cfg['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            partner = pair_indices(y, domain, anchors, balanced=method == 'sdmix_ab',
                                   same_class_probability=cfg['same_class_probability'], generator=pair_rng)
            lam = float(mix_rng.beta(cfg['alpha'], cfg['alpha']))
            loss, _ = mixed_loss(model, x, y, domain, partner, anchors=anchors, lam=lam,
                                 radii=radii, method=method, gamma=cfg['gamma'], top_k=cfg['top_k'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite source loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError('Nonfinite source gradient')
            optimizer.step(); steps += 1
            losses.append(float(loss.detach()))
        model.eval()
        selection = {d: score(valid[d].y, view(model, valid[d], candidate, norm, cfg), cfg['labels'])['macro_f1']
                     for d in train_sets}
        criterion = float(np.mean(list(selection.values())))
        history.append({'epoch': epoch, 'mean_loss': float(np.mean(losses)), 'source_selection': selection,
                        'selection_macro_f1': criterion, 'elapsed_s': perf_counter() - epoch_start})
        if best is None or criterion > best['selection_macro_f1']:
            best = {'epoch': epoch, 'selection_macro_f1': criterion}
            torch.save({'model': model.state_dict(), 'candidate': candidate, 'config': cfg, 'seed': seed,
                        'mode': mode, 'normalization': norm, 'best': best}, output / 'best.pt')
        write_json(output / 'history.json', history)
        print(f'{mode} {candidate["id"]} seed={seed} epoch={epoch}/{cfg["epochs"]} '
              f'source_F1={criterion:.6f} loss={np.mean(losses):.6f}', flush=True)
    training_seconds = perf_counter() - train_start
    saved = torch.load(output / 'best.pt', weights_only=True, map_location='cpu')
    model.load_state_dict(saved['model']); model.eval()
    evaluations = {}
    for dataset, w in valid.items():
        prediction = view(model, w, candidate, norm, cfg)
        clean = score(w.y, prediction, cfg['labels'])
        subjects = {}
        for user in sorted(w.metadata.subject_id.unique()):
            mask = w.metadata.subject_id.eq(user).to_numpy()
            subjects[user] = score(w.y[mask], prediction[mask], cfg['labels'])
        stress = {}
        for name, matrix in stress_matrices().items():
            rotated = type(w)((matrix @ w.X).astype(np.float32), w.y, w.metadata)
            pred = view(model, rotated, candidate, norm, cfg)
            stress[name] = {**score(w.y, pred, cfg['labels']),
                            'prediction_agreement_with_clean': float((pred == prediction).mean())}
        timing = []
        for _ in range(cfg['inference_repeats']):
            start = perf_counter(); view(model, w, candidate, norm, cfg); timing.append(perf_counter() - start)
        evaluations[dataset] = {'role': 'source_validation' if dataset in train_sets else 'previously_seen_cross_library_development',
                                'clean': clean, 'subjects': subjects, 'stress': stress,
                                'predicted_counts': np.bincount(prediction, minlength=5).tolist(),
                                'batch_transform_inference_us_per_window': float(np.median(timing) / len(w.y) * 1e6)}
    result = {'status': 'PASS', 'scope': cfg['scope'], 'started_utc': started,
              'holdout_status': 'HOLDOUT_NOT_OPENED', 'independent_holdout_accessed': False,
              'mode': mode, 'training_datasets': train_sets, 'candidate': candidate, 'seed': seed,
              'config': cfg, 'config_file': digest(CONFIG),
              'effective_config_sha256': hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
              'provenance': provenance(), 'source_partitions': {d: describe(w) for d, w in data.items()},
              'normalization': norm, 'best': best, 'history': history, 'optimizer_steps': steps,
              'validation': evaluations, 'checkpoint': digest(output / 'best.pt'),
              'resource': {'device': 'cpu', 'threads': cfg['threads'], 'training_seconds': training_seconds,
                           'parameters': sum(p.numel() for p in model.parameters()),
                           'checkpoint_bytes': (output / 'best.pt').stat().st_size}}
    write_json(output / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--candidate')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = config()
    candidates = [c for c in cfg['candidates'] if args.candidate in (None, c['id'])]
    if not candidates:
        parser.error('Unknown declared candidate')
    if args.output.exists():
        raise FileExistsError('Existing experiment preserved; use a new output directory')
    args.output.mkdir(parents=True)
    if args.smoke:
        cfg['epochs'] = 1; cfg['seeds'] = [7]
    data = {d: load_development(d)[0] for d in cfg['datasets']}
    for candidate in candidates:
        for seed in cfg['seeds']:
            output = args.output / candidate['id'] / str(seed)
            try:
                train_one(args.mode, candidate, seed, cfg, output, data)
            except Exception as error:
                write_json(output / 'failure.json', {'status': 'FAILED', 'type': type(error).__name__,
                                                    'error': str(error), 'holdout_status': 'HOLDOUT_NOT_OPENED'})
                raise
    write_json(args.output / 'completed.json', {'status': 'PASS', 'mode': args.mode,
                                               'smoke': args.smoke, 'holdout_status': 'HOLDOUT_NOT_OPENED'})


if __name__ == '__main__':
    main()
