"""Read-only verification of public Replay V2 evidence, without Torch or sensor data."""
import csv
import hashlib
import json
from pathlib import Path
import statistics as st

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'artifacts/g3_replay_v2'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def scores(m):
    cm=m['confusion'];actual=list(map(sum,cm));pred=list(map(sum,zip(*cm)));tp=[cm[i][i] for i in range(6)]
    values={'macro_f1':st.mean(2*t/(a+b) if a+b else 0 for t,a,b in zip(tp,actual,pred)),
            'accuracy':sum(tp)/sum(actual),'balanced_accuracy':st.mean(t/a for t,a in zip(tp,actual) if a)}
    assert sum(actual)==m['windows']
    for k,v in values.items():assert abs(m[k]-v)<1e-12
def main():
    for line in (P/'PUBLIC.sha256').read_text(encoding='utf-8').splitlines():
        expected,name=line.split('  ',1);file=(P/name).resolve()
        assert file.is_relative_to(P.resolve()) and file.is_file() and sha(file)==expected,name
    plan=read(P/'plan.json');assert sha(P/'plan.json')==read(P/'plan.sha256.json')['sha256']
    compatibility={row['path']:row for row in read(P/'source_checkout_compatibility.json')}
    core={row['path'] for row in read(ROOT/'configs/experiments/stage_b_final.v2.approved.json')['code']}
    for name,expected in plan['code_sha256'].items():
        if sha(ROOT/name)==expected:continue
        row=compatibility[name]
        assert name not in core and not name.startswith('experiments/g3_replay_v2/')
        assert row['frozen_worktree_sha256']==expected and row['used_by_G3_training'] is False
        content=(ROOT/name).read_bytes()
        assert sha(ROOT/name)==row['git_lf_sha256']
        restored=bytearray(content)
        for position in reversed(row['lf_byte_offsets_requiring_CR']):
            assert restored[position]==10
            restored[position:position]=b'\r'
        assert hashlib.sha256(restored).hexdigest()==expected
    for name,expected in plan['input_config_sha256'].items():assert sha(ROOT/name)==expected,name
    histories={};n=0
    for job in plan['jobs']:
        ident='__'.join(str(job[k]) for k in ['direction','method','strategy','seed'])
        history=[json.loads(s) for s in (P/'runs'/ident/'history.jsonl').read_text(encoding='utf-8').splitlines()]
        result=read(P/'runs'/ident/'result.json');assert len(history)==50 and result['target_accessed'] is False
        assert result['epochs']==50 and result['parameters']==26118
        assert [r['epoch'] for r in history]==list(range(1,51));histories[ident]=history
        for r in history:
            scores(r['source_validation']);n+=1
            expected=.0001 if job['strategy']=='step25' and r['epoch']>=26 else .001
            assert abs(r['learning_rate']-expected)<1e-15
        for budget in [20,25,50]:
            assert result['selectors'][f'best_source{budget}']==max(history[:budget],key=lambda r:r['source_validation_macro_f1'])['epoch']
    assert len(histories)==24 and n==1200
    for ident,h in histories.items():
        other=ident.replace('__step25__','__constant__')
        assert all(a['model_state_sha256']==b['model_state_sha256'] for a,b in zip(h[:25],histories[other][:25]))
    count=0
    for f in (P/'target_results').glob('*/*.json'):
        result=read(f);scores(result['overall'])
        for m in result['subjects'].values():scores(m)
        assert result['normalization_fitted_on_target'] is False and result['model_unchanged_after_eval'] is True;count+=1
    assert count==103==read(P/'target_evaluation_complete.json')['unique_model_epoch_evaluations']
    with (P/'metrics.csv').open(encoding='utf-8-sig') as f:epochs=list(csv.DictReader(f))
    assert len(epochs)==1200
    for row in epochs:
        h=histories[row['run_id']][int(row['epoch'])-1]
        for key in ['training_loss','source_validation_ce','source_validation_macro_f1','learning_rate']:
            assert float(row[key])==h[key]
    with (P/'summary.csv').open(encoding='utf-8-sig') as f:summary=list(csv.DictReader(f))
    assert len(summary)==24
    for r in summary:
        ident='__'.join(str(r[k]) for k in ['direction','method','strategy','seed'])
        for budget in [20,25,50]:
            e=int(r[f'best_epoch_{budget}']);target=read(P/'target_results'/ident/f'epoch_{e:03d}.json')
            for metric in ['macro_f1','accuracy','balanced_accuracy']:
                assert float(r[f'target_{metric}_{budget}'])==target['overall'][metric]
                assert float(r[f'source_{metric}_{budget}'])==histories[ident][e-1]['source_validation'][metric]
    with (P/'aggregate.csv').open(encoding='utf-8-sig') as f:aggregates=list(csv.DictReader(f))
    assert len(aggregates)==8
    for aggregate in aggregates:
        group=[r for r in summary if all(r[k]==aggregate[k] for k in ['direction','method','strategy'])]
        assert len(group)==3
        for budget in [20,25,50]:
            for split in ['source','target']:
                for metric in ['macro_f1','accuracy','balanced_accuracy']:
                    key=f'{split}_{metric}_{budget}';v=[float(r[key]) for r in group]
                    assert abs(float(aggregate[key+'_mean'])-st.mean(v))<1e-12
                    assert abs(float(aggregate[key+'_sd'])-st.stdev(v))<1e-12
    print('PASS: public SHA, 24x50 source epochs, paired prefix25, 103 frozen exploratory target matrices and all24 summaries. No training/inference.')
if __name__=='__main__':main()
