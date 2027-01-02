"""Verify every actual epoch/checkpoint and the post-freeze one-pass evaluation."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from replay import check_plan, read, write, run_id, sha, state_sha


def verify_scores(metrics):
    cm = metrics['confusion']
    support = [sum(row) for row in cm]
    predicted = [sum(row[i] for row in cm) for i in range(6)]
    f1 = st.mean(2 * cm[i][i] / (support[i] + predicted[i]) if support[i] + predicted[i] else 0 for i in range(6))
    ba = st.mean(cm[i][i] / support[i] for i in range(6) if support[i])
    accuracy = sum(cm[i][i] for i in range(6)) / sum(support)
    for key, expected in [('macro_f1', f1), ('balanced_accuracy', ba), ('accuracy', accuracy)]:
        assert abs(metrics[key] - expected) < 1e-12, key
    assert sum(support) == metrics['windows']
    for i, values in enumerate(metrics['classes'].values()):
        assert values['support'] == support[i]
        assert abs(values['recall'] - (cm[i][i] / support[i] if support[i] else 0)) < 1e-12


def main(final=False):
    import torch
    plan = check_plan()
    count, optimizer_steps = 0, 0
    histories, mixing_streams = {}, {}
    for job in plan['jobs']:
        identifier = run_id(job)
        out = HERE / 'runs' / identifier
        result = read(out / 'result.json')
        h = [json.loads(line) for line in (out / 'history.jsonl').read_text(encoding='utf-8').splitlines()]
        histories[identifier] = h
        mixing_streams[identifier] = []
        assert result['status'] == 'PASS' and result['epochs'] == len(h) == 50
        assert result['target_accessed'] is False and result['parameters'] == 26118
        assert [r['epoch'] for r in h] == list(range(1, 51))
        meta = read(HERE / 'source_inputs' / job['direction'] / 'manifest.json')
        assert set(meta['train_subjects']).isdisjoint(meta['validation_subjects'])
        assert sha(HERE / 'source_inputs' / job['direction'] / 'source.npz') == meta['source_npz_sha256']
        for i, row in enumerate(h):
            file = HERE / 'checkpoints' / identifier / f"epoch_{i+1:03d}.pt"
            assert file.is_file() and sha(file) == row['checkpoint_sha256']
            cp = torch.load(file, map_location='cpu', weights_only=True)
            assert state_sha(cp['model']) == row['model_state_sha256'] == cp['model_state_sha256']
            assert cp['job'] == job and cp['normalization'] == meta['normalization']
            assert cp['epoch'] == i + 1 and cp['plan_sha256'] == sha(HERE / 'plan.json')
            assert len(cp['optimizer']['state']) == len(cp['optimizer']['param_groups'][0]['params'])
            assert all(key in cp for key in ['random_state','numpy_state','torch_state','order_rng','pair_rng','mix_rng'])
            mixing_streams[identifier].append(hashlib.sha256(
                cp['order_rng'].numpy().tobytes() + cp['pair_rng'].numpy().tobytes()
                + json.dumps(cp['mix_rng'], sort_keys=True).encode()).hexdigest())
            expected_lr = .0001 if job['strategy'] == 'step25' and i >= 25 else .001
            assert abs(row['learning_rate'] - expected_lr) < 1e-15 and cp['lr_used'] == row['learning_rate']
            assert all(math.isfinite(row[key]) for key in ['training_loss','source_validation_ce','source_validation_macro_f1','elapsed_s'])
            assert row['source_validation_ce'] >= 0 and row['elapsed_s'] > 0
            verify_scores(row['source_validation'])
            best = max(h[:i+1], key=lambda r:r['source_validation_macro_f1'])['epoch']
            assert row['best_epoch'] == cp['best']['epoch'] == best
            count += 1; optimizer_steps += row['optimizer_steps']
        for limit in [20,25,50]:
            assert result['selectors'][f'best_source{limit}'] == max(h[:limit],key=lambda r:r['source_validation_macro_f1'])['epoch']
    assert count == 1200 and optimizer_steps == 60600
    for job in plan['jobs']:
        pair = {**job, 'strategy':'constant'}
        a,b = histories[run_id(job)],histories[run_id(pair)]
        assert all(x['model_state_sha256'] == y['model_state_sha256'] and x['training_loss'] == y['training_loss']
                   and x['source_validation_ce'] == y['source_validation_ce'] for x,y in zip(a[:25],b[:25]))
        assert mixing_streams[run_id(job)] == mixing_streams[run_id(pair)]
    before = read(HERE / 'protected_before.json')
    changed = [p for p, expected in before['files'].items() if not (ROOT/p).is_file() or sha(ROOT/p) != expected]
    assert not changed,changed
    info = {'status':'PASS','stage':'final' if final else 'trained_before_target',
            'training_runs':24,'epochs':1200,'all1200_checkpoints_safe_loaded':True,
            'all_model_tensor_hashes_recomputed':True,'optimizer_updates':optimizer_steps,
            'paired_first25_all_losses_CE_and_model_tensors_identical':True,
            'paired_order_pairing_mix_rng_identical_all50epochs':True,
            'source_confusion_matrices_recomputed':1200,'all_lr_values_verified':True,
            'existing_files_unchanged':len(before['files']),
            'plan_sha256':sha(HERE/'plan.json')}
    if final:
        done=read(HERE/'target_evaluation_complete.json')
        events=[json.loads(line) for line in (HERE/'runs.jsonl').read_text(encoding='utf-8').splitlines()]
        completed=[r for r in events if r['event'] in ['TRAIN_COMPLETE','TRAIN_COMPLETE_FRESH_WORKER']]
        recovered=[r for r in events if r['event']=='TRAIN_COMPLETION_RECOVERED_FROM_FROZEN_RESULT']
        freezes=[r for r in events if r['event']=='MODELS_AND_SELECTORS_FROZEN']
        starts=[r for r in events if r['event']=='UNIFIED_TARGET_EVALUATION_STARTED']
        finishes=[r for r in events if r['event']=='UNIFIED_TARGET_EVALUATION_COMPLETE']
        assert len(completed)+len(recovered)==24 and len(freezes)==len(starts)==len(finishes)==1
        assert max(r['utc'] for r in completed)<freezes[0]['utc']<starts[0]['utc']<finishes[0]['utc']
        frozen=read(HERE/'evaluation_freeze.json')
        for recovery in recovered:
            frozen_run=next(r for r in frozen['runs'] if r['job']==recovery['job'])
            assert frozen_run['result_sha256']==recovery['result_sha256']
            assert recovery['result_file_mtime_utc']<freezes[0]['utc']
        assert len({run_id(r['job']) for r in completed+recovered})==24
        amendment=read(HERE/'launch_amendment.json')
        assert amendment['launcher_sha256']==sha(HERE/'launch.py')
        failed=list((HERE/'failed_attempts').glob('*/run/failure.json'))
        assert len(failed)==1
        assert not (failed[0].parent/'history.jsonl').exists()
        target_count=0
        for file in sorted((HERE/'target_results').glob('*/*.json')):
            r=read(file);verify_scores(r['overall'])
            for values in r['subjects'].values(): verify_scores(values)
            assert not r['normalization_fitted_on_target'] and r['model_unchanged_after_eval']
            cp=HERE/'checkpoints'/run_id(r['job'])/f"epoch_{r['epoch']:03d}.pt"
            assert sha(cp)==r['checkpoint_sha256']
            assert r['overall']['windows']==(7199 if r['job']['direction'].startswith('uci') else 10299)
            target_count+=1
        assert target_count==done['unique_model_epoch_evaluations']
        with (HERE/'metrics.csv').open(encoding='utf-8-sig') as f:
            flat=list(csv.DictReader(f))
        assert len(flat)==1200
        for r in flat:
            h=histories[r['run_id']][int(r['epoch'])-1]
            for key in ['training_loss','source_validation_ce','source_validation_macro_f1','learning_rate']:
                assert float(r[key])==h[key]
        with (HERE/'summary.csv').open(encoding='utf-8-sig') as f:
            summaries=list(csv.DictReader(f))
        assert len(summaries)==24
        for r in summaries:
            ident=run_id(r)
            for budget in [20,25,50]:
                epoch=int(r[f'best_epoch_{budget}']);src=histories[ident][epoch-1]
                target=read(HERE/'target_results'/ident/f'epoch_{epoch:03d}.json')
                assert float(r[f'source_macro_f1_{budget}'])==src['source_validation_macro_f1']
                assert float(r[f'target_macro_f1_{budget}'])==target['overall']['macro_f1']
        info.update({'target_unique_model_epoch_evaluations':target_count,
                     'temporal_order_training_then_freeze_then_one_target_pass_verified':True,
                     'zero_update_failed_initializations_preserved':len(failed),
                     'completion_events_recovered_from_existing_frozen_result':len(recovered),
                     'source_target_metrics_recomputed':True,'aggregate_metrics_csv_rows':1200,'summary_rows':24,
                     'target_scope':'EXPLORATORY_PREVIOUSLY_OBSERVED_NOT_BLIND','no_additional_training_authorized':True})
    else:
        assert not (HERE/'target_inputs').exists() and not (HERE/'target_evaluation_started.json').exists()
        info['target_inputs_absent_at_training_acceptance']=True
    write(HERE/('verification_final.json' if final else 'verification_training.json'),info)
    print(json.dumps(info,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--final',action='store_true')
    main(parser.parse_args().final)
