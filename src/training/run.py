"""Unified source-only training; no target dataset reader or target selection path."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import platform
import random
import subprocess
from time import perf_counter

import numpy as np
import torch

from src.algorithms.coral import coral_loss
from src.algorithms.sdmix import METHODS as SDMIX_METHODS, SEMANTIC, class_radii, mixed_loss, pair_indices
from src.baselines.rf import score
from src.data.acquire import digest, write_json
from src.data.preprocess import TRAIN, VALID
from src.data.protocol import DIRECTIONS, settings
from src.data.source import load_source
from src.models.cnn import ActivityCNN

METHODS = SDMIX_METHODS + ('coral',)


def read_config(path):
    record = json.loads(path.read_text(encoding='utf-8'))
    return record.get('training_config', record)


def validate_config(cfg):
    if (cfg['selection_split'] != VALID or cfg['selection_metric'] != 'macro_f1' or
            cfg['target_evaluation'] != 'NOT_ALLOWED_IN_STAGE_B'):
        raise ValueError('Training and model selection are source-only')
    for path, expected in ((cfg['data_config'], cfg['data_config_sha256']),
                           ('configs/protocol.v1.json', cfg['label_contract_sha256'])):
        if digest(Path(path))['sha256'] != expected:
            raise ValueError('Frozen G1 configuration fingerprint mismatch')
    if (cfg['epochs'] < 1 or cfg['batch_size'] < 2 or cfg['alpha'] <= 0 or
            cfg['learning_rate'] <= 0 or cfg['radius_update_epochs'] < 1):
        raise ValueError('Invalid training budget or algorithm parameters')


@torch.no_grad()
def extract(model, x, batch_size):
    return torch.cat([model.features(part) for part in x.split(batch_size)])


@torch.no_grad()
def predict(model, x, batch_size):
    return torch.cat([model(part).argmax(1) for part in x.split(batch_size)]).cpu().numpy()


def provenance():
    paths = sorted(p for folder in ('src/models', 'src/algorithms', 'src/training')
                   for p in Path(folder).glob('*.py'))
    return {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'working_tree_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
            'code': [digest(path) for path in paths],
            'environment': {name: version(name) for name in ('torch', 'numpy', 'scipy', 'pandas', 'scikit-learn')},
            'python': platform.python_version(), 'platform': platform.platform()}


def train_source(direction, method, seed, cfg, output, *, source_root=None, source=None):
    validate_config(cfg)  # reject forbidden requests before opening any data
    if direction not in DIRECTIONS or method not in METHODS:
        raise ValueError('Unknown direction or algorithm')
    if method == 'coral' and (not isinstance(cfg.get('coral_weight'), (int, float)) or
                              not np.isfinite(cfg['coral_weight']) or cfg['coral_weight'] < 0):
        raise ValueError('CORAL requires a preregistered finite nonnegative coral_weight')
    if output.exists():
        raise FileExistsError(f'Existing experiment preserved: {output}')
    output.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    device = torch.device(cfg['device'])
    source = load_source(direction, source_root=source_root) if source is None else source
    if source.access.direction != direction:
        raise PermissionError('Source object belongs to a different direction')
    archive = None
    default_root = Path('data/raw') / source.access.source / 'extracted' / source.access.root.name
    if source_root is None and source.access.root == default_root.resolve():
        manifest = Path('artifacts/data_manifest/stage_a_audit') / (source.access.source + '_archive.json')
        if not manifest.exists():
            raise ValueError('Acquire and verify the source archive before training')
        saved = read_config(manifest)['outer']
        archive = digest(Path(saved['path']))
        reference = read_config(Path('artifacts/baselines/stage_a_rf_v1') / (direction + '.json'))
        if archive['sha256'] != reference['provenance']['source_archive']['sha256']:
            raise ValueError('Source archive differs from G1 audited data')
    normalizer = source.fit_normalizer()
    train = normalizer.apply(source.partition(TRAIN))
    valid = normalizer.apply(source.partition(VALID))
    users = sorted(train.metadata.domain_id.unique())
    domain = torch.tensor([users.index(user) for user in train.metadata.domain_id], device=device)
    x = torch.from_numpy(train.X).to(device)
    y = torch.from_numpy(train.y).to(device)
    xv = torch.from_numpy(valid.X).to(device)
    names = settings()['labels']
    model = ActivityCNN(classes=len(names), bottleneck=cfg['bottleneck']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    # Independent random streams keep anchors/lambda identical across component ablations.
    order_rng = torch.Generator().manual_seed(seed)
    pair_rng = torch.Generator().manual_seed(seed + 1000)
    mix_rng = np.random.default_rng(seed + 2000)
    radii = torch.ones(len(users), len(names), device=device)
    robust, balanced = method in ('sdmix_a', 'sdmix_ab'), method in ('sdmix_b', 'sdmix_ab')
    previous = None
    history, best, epoch_times = [], None, []
    train_start = perf_counter()
    for epoch in range(1, cfg['epochs'] + 1):
        epoch_start = perf_counter()
        model.eval()
        if method in SEMANTIC and (epoch - 1) % cfg['radius_update_epochs'] == 0:
            radii = class_radii(extract(model, x, cfg['batch_size']), y, domain,
                                domains=len(users), classes=len(names), robust=robust,
                                quantile=cfg['robust_quantile'], shrink=cfg['robust_shrink'],
                                momentum=cfg['radius_momentum'], previous=previous)
            previous = radii
        model.train()
        losses = []
        coral_stats = []
        order = torch.randperm(len(x), generator=order_rng)
        for ids in order.split(cfg['batch_size']):
            anchors = ids.to(device)
            optimizer.zero_grad(set_to_none=True)
            if method == 'coral':
                loss, info = coral_loss(model, x[anchors], y[anchors], domain[anchors], cfg['coral_weight'])
                coral_stats.append(info)
            else:
                partner = pair_indices(y, domain, anchors, balanced=balanced,
                                       same_class_probability=cfg['same_class_probability'], generator=pair_rng)
                lam = float(mix_rng.beta(cfg['alpha'], cfg['alpha']))
                loss, _ = mixed_loss(model, x, y, domain, partner, anchors=anchors, lam=lam,
                                     radii=radii, method=method, gamma=cfg['gamma'], top_k=cfg['top_k'])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite {method} loss at epoch {epoch}')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError(f'Non-finite {method} gradient at epoch {epoch}')
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        prediction = predict(model, xv, cfg['batch_size'])
        metrics = score(valid.y, prediction, names)
        elapsed = perf_counter() - epoch_start
        epoch_times.append(elapsed)
        history.append({'epoch': epoch, 'mean_loss': float(np.mean(losses)), 'source_validation': metrics,
                        'elapsed_s': elapsed})
        if coral_stats:
            history[-1].update({
                'mean_classification_loss': float(np.mean([s['classification_loss'] for s in coral_stats])),
                'mean_coral_penalty': float(np.mean([s['coral_penalty'] for s in coral_stats])),
                'mean_valid_source_pairs': float(np.mean([s['valid_source_pairs'] for s in coral_stats])),
                'batches_without_alignment': sum(s['valid_source_pairs'] == 0 for s in coral_stats),
                'optimizer_steps': len(losses)})
        if best is None or metrics['macro_f1'] > best['metrics']['macro_f1']:
            best = {'epoch': epoch, 'metrics': metrics}
            norm = {'mean': normalizer.mean.tolist(), 'scale': normalizer.scale.tolist(),
                    'fit_subjects': list(normalizer.fit_subjects), 'train_windows': normalizer.n_windows}
            torch.save({'model': model.state_dict(), 'config': cfg, 'direction': direction,
                        'method': method, 'seed': seed, 'best_epoch': epoch, 'normalization': norm}, output / 'best.pt')
        print(f'{direction} {method} seed={seed} epoch={epoch}/{cfg["epochs"]} '
              f'source_macro_f1={metrics["macro_f1"]:.6f} loss={np.mean(losses):.5f} seconds={elapsed:.2f}', flush=True)
        write_json(output / 'history.json', history)
    training_seconds = perf_counter() - train_start
    checkpoint = torch.load(output / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    prediction = predict(model, xv, cfg['batch_size'])
    by_subject = {}
    for user in sorted(valid.metadata.subject_id.unique()):
        mask = valid.metadata.subject_id.eq(user).to_numpy()
        by_subject[user] = score(valid.y[mask], prediction[mask], names)
    # CPU batch throughput, explicitly not single-window online latency.
    timing = []
    predict(model, xv, cfg['batch_size'])
    for _ in range(cfg['inference_repeats']):
        start = perf_counter()
        predict(model, xv, cfg['batch_size'])
        if device.type == 'cuda':
            torch.cuda.synchronize()
        timing.append(perf_counter() - start)
    result = {'status': 'PASS', 'scope': 'source-only pilot/development, not final target evaluation',
              'started_utc': started, 'direction': direction, 'method': method, 'seed': seed,
              'config': cfg, 'config_sha256': hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
              'provenance': provenance(), 'data_config': digest(Path(cfg['data_config'])),
              'source_archive_recomputed': archive,
              'source_summary': {'train_shape': list(x.shape), 'validation_shape': list(xv.shape),
                                 'train_domains': len(users), 'validation_domains': len(by_subject)},
              'normalization': checkpoint['normalization'], 'best': best, 'by_source_subject': by_subject,
              'history': history, 'target_accessed': False, 'checkpoint_sha256': digest(output / 'best.pt')['sha256'],
              'resource': {'device': str(device), 'threads': cfg['threads'],
                           'parameters': sum(p.numel() for p in model.parameters()),
                           'training_seconds': training_seconds, 'epoch_seconds': epoch_times,
                           'batch_inference_us_per_window': float(np.median(timing) / len(valid.y) * 1e6),
                           'peak_cuda_bytes': torch.cuda.max_memory_allocated() if device.type == 'cuda' else None,
                           'checkpoint_bytes': (output / 'best.pt').stat().st_size}}
    write_json(output / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('direction', choices=DIRECTIONS)
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/stage_b_pilot.v1.json'))
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--output', type=Path, default=Path('artifacts/pilot/runs/stage_b_v1'))
    args = parser.parse_args()
    cfg = read_config(args.config)
    validate_config(cfg)
    source = load_source(args.direction, source_root=args.source_root)
    for method in ([args.method] if args.method else cfg['methods']):
        for seed in cfg['seeds']:
            output = args.output / args.direction / method / str(seed)
            try:
                train_source(args.direction, method, seed, cfg, output, source=source, source_root=args.source_root)
            except Exception as error:
                write_json(output / 'failure.json', {'status': 'FAILED', 'error': str(error),
                                                     'type': type(error).__name__, 'target_accessed': False})
                raise


if __name__ == '__main__':
    main()
