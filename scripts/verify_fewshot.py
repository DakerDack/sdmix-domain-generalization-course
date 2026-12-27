"""Offline FS1 verification and paired summaries. Python 3.12+ standard library only."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/fewshot_v1'
CONFIG = ROOT / 'configs/experiments/fewshot_v1.json'
METRICS = ['macro_f1', 'balanced_accuracy', 'accuracy', 'ece', 'adapt_seconds']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def verify_metrics(m):
    cm = m['confusion']
    assert len(cm) == 6 and all(len(r) == 6 and all(type(n) is int and n >= 0 for n in r) for r in cm)
    n = m['windows']
    counts = list(map(sum,cm))
    cols = list(map(sum,zip(*cm)))
    tp = [cm[i][i] for i in range(6)]
    assert sum(counts) == n
    recall = [t / s if s else 0 for t, s in zip(tp, counts)]
    assert math.isclose(m['accuracy'], sum(tp)/n)
    assert math.isclose(m['balanced_accuracy'], sum(recall)/sum(s>0 for s in counts))
    f1 = [2*t/(s+c) if s+c else 0 for t, s, c in zip(tp, counts, cols)]
    assert math.isclose(m['macro_f1'], st.mean(f1))
    hist = m['bins']
    assert len(hist) == 15 and sum(r[0] for r in hist) == n and sum(r[1] for r in hist) == sum(tp)
    assert all(0 <= correct <= size and i*size/15-1e-8 <= conf <= (i+1)*size/15+1e-8
               for i, (size,correct,conf) in enumerate(hist))
    assert math.isclose(m['ece'], sum(abs(hit-conf) for _,hit,conf in hist)/n)
    for i, item in enumerate(m['classes'].values()):
        assert item['support'] == counts[i]
        assert math.isclose(item['recall'], recall[i]) and math.isclose(item['f1'], f1[i])


def tabulate():
    cfg = load(CONFIG)
    release = ROOT / cfg['release']
    assert sha(release) == cfg['release_sha256']
    train_cfg = load(release)['training_config']
    for item in load(release)['code']:
        assert sha(ROOT / item['path']) == item['sha256']
    names = load(ROOT / 'configs/protocol.v1.json')['labels']
    locked = load(OUT / 'locked.json')
    assert locked['protocol'] == sha(CONFIG) and locked['code'] == sha(ROOT/'analysis/fewshot.py')
    seal = sha(OUT/'locked.json')
    logs = [json.loads(s) for s in (OUT/'source.jsonl').read_bytes().splitlines()]
    raw = [json.loads(s) for s in (OUT/'metrics.jsonl').read_bytes().splitlines()]
    assert len(logs)==24 and len(raw)==len(locked['runs'])==72
    keys = ('direction','method','seed')
    runs = {tuple(r[k] for k in keys):r for r in logs}
    labels = {}
    conditions = {}
    for row, lock in zip(raw,locked['runs']):
        assert row['lock']==seal and row['condition']==lock
        key = tuple(lock[k] for k in keys)
        d,m,s = key
        src,tgt = d.split('_to_')
        k = lock['shots']
        l = runs[key]
        assert l['config']==train_cfg and not l['target_accessed'] and l['status']=='PASS'
        assert len(l['history'])==20 and len(lock['loss'])==(20 if k else 0)
        assert lock['source_sha256']==l['checkpoint_sha256'] and (k or lock['weights_sha256']==lock['source_sha256'])
        assert lock['source_epoch']==max(l['history'], key=lambda x:x['source_validation']['macro_f1'])['epoch']
        assert all(u.startswith(src+':') for u in l['normalization']['fit_subjects'])
        roles = load(OUT/(tgt+'.json'))
        assert roles['protocol']==sha(CONFIG)
        assert roles['query_sha256']==lock['query_sha256'] and roles['support_sha256']==lock['support_sha256']
        assert set(roles['query_subjects'])==set(cfg['query_subjects'][tgt])==set(row['subjects'])
        assert set(roles['query_subjects']).isdisjoint(roles['pool_subjects'])
        support = roles['support']
        assert len(support)==30 and [p['class'] for p in support]==list(range(6))*5
        persons = [p['subject'] for p in support]
        assert set(persons)<=set(roles['pool_subjects']) and len(set(persons))==5
        assert all(len(set(persons[i:i+6]))==1 for i in range(0,30,6))
        a = row['overall']
        assert list(a['classes'])==names and a['windows']==cfg['query_windows'][tgt]
        for part in [a,*row['subjects'].values()]:
            verify_metrics(part)
        for i in range(6):
            for j in range(6):
                assert a['confusion'][i][j]==sum(v['confusion'][i][j] for v in row['subjects'].values())
        hist = {u: list(map(sum,p['confusion'])) for u,p in row['subjects'].items()}
        assert labels.setdefault(d,hist)==hist
        conditions[d,m,s,k] = {**a,'adapt_seconds':lock['adapt_seconds']}
    results = []
    for d in cfg['directions']:
        for m in cfg['methods']:
            for k in cfg['shots_per_class']:
                data = [conditions[d,m,s,k] for s in cfg['seeds']]
                row = {'direction':d,'method':m,'shots_per_class':k,'query_windows':data[0]['windows']}
                def stats(field, values):
                    row[field]=st.mean(values)
                    row[field+'_sd']=st.stdev(values)
                for field in METRICS:
                    stats(field,[v[field] for v in data])
                for activity in names:
                    stats(activity,[v['classes'][activity]['recall'] for v in data])
                deltas = [v['macro_f1']-conditions[d,m,s,0]['macro_f1'] for v,s in zip(data,cfg['seeds'])]
                stats('paired_f1',deltas)
                row['declines'] = sum(x<0 for x in deltas)
                row.update({f'delta_{s}':v for s,v in zip(cfg['seeds'],deltas)})
                results.append(row)
    stream=io.StringIO()
    w=csv.DictWriter(stream, fieldnames=list(results[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(results)
    return stream.getvalue()


def main():
    if not __debug__:
        raise SystemExit('Run without -O')
    for folder, manifest in [(ROOT/'artifacts/results/g3_v1','evidence.sha256'),(OUT,'SHA256SUMS.txt')]:
        for row in (folder/manifest).read_text(encoding='utf8').splitlines():
            digest, name = row.split('  ',1)
            assert sha(folder/name)==digest, name
    assert sha(ROOT/'artifacts/results/g3_v1/evidence.sha256')=='22531eaec50ec0961d0c36ebdba13726f76cda698b9e9a9e5fc13919feec6d27'
    assert tabulate()==(OUT/'summary.csv').read_text(encoding='utf8')
    print('FS1 verified: 24 source fits, 48 classifier fits, 72 conditions, paired summaries, G3 unchanged')


if __name__=='__main__':
    main()
