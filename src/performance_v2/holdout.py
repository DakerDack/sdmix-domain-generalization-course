"""Sealed, one-batch independent evaluation of every approved frozen source model.

No downloader or raw USC parser is provided here. A separately authorized custodian
must verify the preregistered complete trial inventory and export the physical bundle.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.baselines.rf import score
from src.data.acquire import digest, write_json
from src.models.cnn import ActivityCNN
from src.performance_v2.data import apply_normalizer
from src.performance_v2.physics import representation
from src.training.run import predict


def authorize(release, approval, flag, protocol_sha, custody_sha):
    if (release.get('status') != 'FROZEN_APPROVED' or release.get('gate') != 'G3_5_APPROVED'
            or release.get('target_license') != 'ACCEPTED' or not release.get('development_qualified')
            or release.get('holdout_dataset') != 'usc_had' or flag != 'G3_5_USC_HAD_ONCE'
            or approval.get('decision') != 'APPROVED' or not approval.get('approved_by')
            or approval.get('protocol_sha256') != protocol_sha or approval.get('custody_sha256') != custody_sha
            or not approval.get('license_evidence') or approval.get('semantic_review') != 'ACCEPTED'):
        raise PermissionError('Independent holdout requires explicit owner approval, license, semantics and one-time flag')


def evaluate(release_path, approval_path, custody_path, bundle_path, model_root, output, flag):
    release = json.loads(release_path.read_text(encoding='utf-8'))
    if release.get('gate') != 'G3_5_APPROVED':
        raise PermissionError('P2 review pending: HOLDOUT_NOT_OPENED')
    approval = json.loads(approval_path.read_text(encoding='utf-8'))
    authorize(release, approval, flag, digest(release_path)['sha256'], digest(custody_path)['sha256'])
    for item in release['code']:
        if digest(Path(item['path']))['sha256'] != item['sha256']:
            raise ValueError('Frozen implementation fingerprint mismatch')
    cfg = release['development_config']
    models = release['models']
    required = {'b0_erm', 'b0_mixup', 'b0_sdmix', 'b0_sdmix_ab', release['selected_candidate']}
    if set(release['evaluation_candidates']) != required or cfg['seeds'] != [7, 17, 27]:
        raise ValueError('All four fair baselines and selected innovation with three fixed seeds required')
    expected = {(c, s) for c in release['evaluation_candidates'] for s in cfg['seeds']}
    if {(r['candidate'], r['seed']) for r in models} != expected or len(models) != len(expected):
        raise ValueError('All preregistered models/seeds required in one evaluation batch')
    custody = json.loads(custody_path.read_text(encoding='utf-8'))
    if (not custody.get('complete_trial_inventory_verified') or not custody.get('mapping_and_exclusions_verified')
            or custody.get('normalizer_fitted_on_target') is not False
            or digest(bundle_path)['sha256'] != custody['bundle_sha256']):
        raise ValueError('Independent custodian integrity/mapping verification required')
    loaded = []
    for item in models:
        path = model_root / item['path']
        if digest(path)['sha256'] != item['sha256']:
            raise ValueError('Frozen source checkpoint mismatch')
        ckpt = torch.load(path, weights_only=True, map_location='cpu')
        if (ckpt['config'] != cfg or ckpt['mode'] != 'pooled' or ckpt['seed'] != item['seed']
                or ckpt['candidate']['id'] != item['candidate']):
            raise ValueError('Checkpoint differs from frozen pooled five-class training')
        loaded.append((item, ckpt))
    # This directory is the local one-time ledger. It is reserved before target I/O,
    # retained on failure, and must not be deleted/replaced to repeat the test.
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'ledger.json', {'status': 'RUNNING', 'protocol': digest(release_path),
                                      'custody': digest(custody_path), 'models': models})
    try:
        with np.load(bundle_path, allow_pickle=False) as bundle:
            x, y, subjects = bundle['X'], bundle['y'], bundle['subject_id']
            dataset = str(bundle['dataset_id'].item())
        if (dataset != 'usc_had' or x.shape != (len(y), 3, 64) or x.dtype != np.float32
                or y.dtype != np.int64 or not np.isfinite(x).all() or subjects.shape != y.shape
                or set(y.tolist()) != set(range(5)) or len(y) != custody['windows']
                or set(subjects.tolist()) != set(custody['subjects'])
                or set(custody['subjects']) != {f'usc_had:{u}' for u in range(1, 15)}):
            raise ValueError('Invalid complete independent physical-unit five-class bundle')
        torch.set_num_threads(cfg['threads']); torch.use_deterministic_algorithms(True)
        results, predictions = [], []
        for item, ckpt in loaded:
            candidate = ckpt['candidate']
            physical = representation(x, candidate['representation'])
            standardized = apply_normalizer(physical, ckpt['normalization'])
            model = ActivityCNN(channels=physical.shape[1], classes=5, bottleneck=cfg['bottleneck'])
            model.load_state_dict(ckpt['model']); model.eval()
            pred = predict(model, torch.from_numpy(standardized), cfg['batch_size'])
            predictions.append(pred)
            results.append({'candidate': item['candidate'], 'seed': item['seed'], 'checkpoint_sha256': item['sha256'],
                            'overall': score(y, pred, cfg['labels']),
                            'subjects': {u: score(y[subjects == u], pred[subjects == u], cfg['labels'])
                                         for u in sorted(set(subjects.tolist()))}})
        summaries = {}
        for candidate in release['evaluation_candidates']:
            group = [r for r in results if r['candidate'] == candidate]
            summaries[candidate] = {metric: {'mean': float(np.mean([r['overall'][metric] for r in group])),
                                            'sample_sd': float(np.std([r['overall'][metric] for r in group], ddof=1))}
                                    for metric in ('macro_f1', 'balanced_accuracy', 'accuracy')}
        selected = release['selected_candidate']
        def subject_means(candidate):
            group = [r for r in results if r['candidate'] == candidate]
            return np.array([np.mean([r['subjects'][u]['macro_f1'] for r in group]) for u in sorted(set(subjects.tolist()))])
        delta = subject_means(selected) - subject_means('b0_sdmix')
        rng = np.random.default_rng(20261208)
        boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(1)
        comparison = {'estimand': 'equal-weight subject Macro-F1, seeds averaged within subject; not pooled-window main table CI',
                      'selected_minus_b0_sdmix': float(delta.mean()), 'percentile_95_ci': np.quantile(boot, [.025, .975]).tolist(),
                      'subjects': len(delta), 'bootstrap_replicates': 10000, 'bootstrap_seed': 20261208,
                      'new_seed_uncertainty_included': False}
        np.savez_compressed(output / 'predictions.npz', predictions=np.stack(predictions), y=y, subject_id=subjects,
                            candidate=np.array([r['candidate'] for r in results]), seed=np.array([r['seed'] for r in results]))
        report = {'status': 'PASS', 'protocol': digest(release_path), 'target_bundle': digest(bundle_path),
                  'holdout_status': 'ONE_FROZEN_EVALUATION_COMPLETED', 'results': results,
                  'summary': summaries, 'comparison': comparison, 'target_feedback': 'NO_RETUNING'}
        write_json(output / 'results.json', report)
        write_json(output / 'ledger.json', {'status': 'COMPLETED', 'results': digest(output / 'results.json')})
        return report
    except Exception as error:
        write_json(output / 'failure.json', {'status': 'FAILED', 'type': type(error).__name__, 'error': str(error),
                                             'rerun_without_new_owner_decision': 'FORBIDDEN'})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('release', 'approval', 'custody', 'bundle', 'model-root', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--unlock-holdout', default='')
    a = parser.parse_args()
    evaluate(a.release, a.approval, a.custody, a.bundle, a.model_root, a.output, a.unlock_holdout)


if __name__ == '__main__':
    main()
