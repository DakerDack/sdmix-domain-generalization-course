"""Frozen target inference for Stage C; Stage B tests use synthetic arrays only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.baselines.rf import score
from src.data.acquire import digest, write_json
from src.data.protocol import DIRECTIONS, settings
from src.models.cnn import ActivityCNN
from src.training.run import predict, validate_config


def evaluate_checkpoint(checkpoint_path, target_path, release):
    if release.get('status') != 'FROZEN':
        raise ValueError('FROZEN configuration required before target evaluation')
    if release.get('gate') != 'G2_APPROVED':
        raise PermissionError('Target evaluation requires G2_APPROVED; configuration freeze alone is insufficient')
    cfg = release['training_config']
    validate_config(cfg)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if (checkpoint['config'] != cfg or checkpoint['seed'] not in release['seeds'] or
            checkpoint['direction'] not in release['directions']):
        raise ValueError('Checkpoint differs from the frozen training protocol')
    if 'code' in release:
        for item in release['code']:
            if digest(Path(item['path']))['sha256'] != item['sha256']:
                raise ValueError('Implementation differs from the G2 frozen release')
    target_dataset = DIRECTIONS[checkpoint['direction']][1]
    # Custodian exports physical-unit, unstandardized G1 windows after G2 only.
    with np.load(target_path, allow_pickle=False) as bundle:
        x, y, subjects = bundle['X'], bundle['y'], bundle['subject_id']
        dataset = str(bundle['dataset_id'].item())
    if (dataset != target_dataset or x.dtype != np.float32 or x.shape != (len(y), 3, 64) or
            y.dtype != np.int64 or not np.isfinite(x).all() or len(y) == 0 or
            not np.isin(y, range(6)).all() or subjects.shape != y.shape or
            not all(str(user).startswith(target_dataset + ':') for user in subjects)):
        raise ValueError('Invalid target bundle: expected frozen G1 physical-unit windows and metadata')
    normalizer = checkpoint['normalization']
    mean = np.asarray(normalizer['mean'])[None, :, None]
    scale = np.asarray(normalizer['scale'])[None, :, None]
    standardized = ((x - mean) / scale).astype(np.float32)
    if not np.isfinite(standardized).all():
        raise ValueError('Nonfinite target transform')
    model = ActivityCNN(bottleneck=cfg['bottleneck'])
    model.load_state_dict(checkpoint['model'])
    model.eval()
    torch.set_num_threads(cfg['threads'])
    predicted = predict(model, torch.from_numpy(standardized), cfg['batch_size'])
    names = settings()['labels']
    return {'status': 'PASS', 'direction': checkpoint['direction'], 'method': checkpoint['method'],
            'seed': checkpoint['seed'], 'selected_source_epoch': checkpoint['best_epoch'],
            'target_dataset': target_dataset, 'checkpoint': digest(checkpoint_path),
            'target_bundle': digest(target_path), 'normalization_fitted_on_target': False,
            'overall': score(y, predicted, names),
            'subjects': {str(user): score(y[subjects == user], predicted[subjects == user], names)
                         for user in sorted(set(subjects.tolist()))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--target-bundle', required=True, type=Path)
    parser.add_argument('--freeze', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Existing final evaluation preserved')
    release = json.loads(args.freeze.read_text(encoding='utf-8'))
    write_json(args.output, evaluate_checkpoint(args.checkpoint, args.target_bundle, release))


if __name__ == '__main__':
    main()
