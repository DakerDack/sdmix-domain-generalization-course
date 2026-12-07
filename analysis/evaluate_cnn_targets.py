"""Evaluate frozen CNN checkpoints on the exported target NPZ.

This only calls the frozen `src.training.predict` entry, which enforces
`status=FROZEN` and `gate=G2_APPROVED` before any checkpoint or target read.
It never selects or tunes anything on the target. It is executed only in an
explicitly authorized target evaluation, not in ordinary pull-request CI.

Run from the repository root:

    python -m analysis.evaluate_cnn_targets \
        --checkpoints artifacts/results/checkpoints/g2_v1 \
        --targets data/processed/final \
        --release configs/experiments/stage_b_final.v2.approved.json \
        --output artifacts/results/raw
"""

import argparse
import json
from pathlib import Path

from src.data.acquire import write_json
from src.training.predict import evaluate_checkpoint

TARGET_FOR_DIRECTION = {
    'uci_har_to_pamap2': 'pamap2',
    'pamap2_to_uci_har': 'uci_har',
}
DEFAULT_METHODS = ('erm', 'mixup', 'semantic_mixup', 'margin_mixup',
                   'sdmix', 'sdmix_a', 'sdmix_b', 'sdmix_ab', 'coral')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', required=True, type=Path)
    parser.add_argument('--targets', required=True, type=Path)
    parser.add_argument('--release', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seeds', default='7,17,27')
    parser.add_argument('--methods', default=','.join(DEFAULT_METHODS))
    args = parser.parse_args()

    release = json.loads(args.release.read_text(encoding='utf-8'))
    seeds = [int(value) for value in args.seeds.split(',')]
    methods = [value for value in args.methods.split(',') if value]

    for direction, target in TARGET_FOR_DIRECTION.items():
        target_bundle = args.targets / f'{target}.npz'
        if not target_bundle.exists():
            raise FileNotFoundError(f'Missing target bundle: {target_bundle}')
        for method in methods:
            for seed in seeds:
                checkpoint = args.checkpoints / direction / method / str(seed) / 'best.pt'
                if not checkpoint.exists():
                    raise FileNotFoundError(f'Missing checkpoint: {checkpoint}')
                output = args.output / 'cnn' / direction / method / f'{seed}.json'
                if output.exists():
                    raise FileExistsError(f'Existing target result preserved: {output}')
                result = evaluate_checkpoint(checkpoint, target_bundle, release)
                if (result['direction'], result['method'], result['seed']) != (direction, method, seed):
                    raise ValueError(f'Result metadata mismatch: {output}')
                write_json(output, result)
                print(f'{direction} {method} seed={seed} '
                      f'macro_f1={result["overall"]["macro_f1"]:.6f}', flush=True)


if __name__ == '__main__':
    main()
