"""Offline verification of the published TC1 archive. No torch, inputs or model access."""
import csv
import io
import json
from pathlib import Path
import statistics as st
import verify_fewshot as fs

ROOT = fs.ROOT
OUT = ROOT/'artifacts/target_coral_v1'
PLAN = ROOT/'configs/experiments/target_coral_v1.json'
SEAL = '1f1242ccd141140fcbc8d1209e247a55c62e659e6618a92e4cf6262ca0a3c8e5'


def tabulate():
    plan = fs.load(PLAN)
    base = fs.load(fs.CONFIG)
    locked = fs.load(OUT/'lock.json')
    assert fs.sha(OUT/'lock.json') == SEAL
    assert fs.sha(PLAN) == locked['protocol']
    assert fs.sha(ROOT/'analysis/target_coral.py') == locked['code']
    assert fs.sha(fs.OUT/'SHA256SUMS.txt') == plan['fs1_manifest']
    assert fs.sha(fs.OUT/'locked.json') == plan['fs1_seal']
    for name, pins in locked['inputs'].items():
        roles = fs.load(fs.OUT/(name+'.json'))
        assert pins['subjects'] == roles['pool_subjects'] and pins['n'] == plan['pools'][name]
        assert pins['query'] == roles['query_sha256']
        assert set(pins['subjects']).isdisjoint(base['query_subjects'][name])
    reference = {}
    for line in (fs.OUT/'metrics.jsonl').read_bytes().splitlines():
        row = json.loads(line)
        c = row['condition']
        if c['shots'] == 0:
            reference[c['direction'],c['method'],c['seed']] = row
    raw = [json.loads(l) for l in (OUT/'metrics.jsonl').read_bytes().splitlines()]
    assert len(raw) == len(locked['runs']) == 48
    items = {}
    names = fs.load(ROOT/'configs/protocol.v1.json')['labels']
    for r, fit in zip(raw, locked['runs']):
        d,m,s,a = (fit[k] for k in ['direction','method','seed','arm'])
        old = reference[d,m,s]
        assert r['id'] == fit['id'] == f'{d}-{m}-{s}-{a}' and r['lock'] == SEAL
        assert fit['source_sha256'] == old['condition']['source_sha256']
        assert fit['source_epoch'] == old['condition']['source_epoch']
        assert fit['iterations'] <= plan['classifier']['max_iter']
        assert 0 <= fit['transform_s'] <= fit['total_s']
        if a == 'source_linear':
            assert fit['relative_error'] is None
        else:
            assert 0 <= fit['relative_error'] < 1e-8
        subjects = r['subjects']
        assert subjects.keys() == old['subjects'].keys()
        for u,part in subjects.items():
            fs.verify_metrics(part)
            assert list(map(sum,part['confusion'])) == list(map(sum,old['subjects'][u]['confusion']))
        overall = r['overall']
        assert list(overall['classes']) == names
        fs.verify_metrics(overall)
        for i in range(6):
            for j in range(6):
                assert sum(p['confusion'][i][j] for p in subjects.values()) == overall['confusion'][i][j]
        items[d,m,s,a] = {**overall, **fit}
    result = []
    for d in base['directions']:
        for m in plan['encoders']:
            for a in plan['arms']:
                values = [items[d,m,s,a] for s in plan['seeds']]
                row = dict(direction=d, method=m, arm=a)
                def add(k, vs):
                    row[k],row[k+'_sd'] = st.mean(vs),st.stdev(vs)
                for f in ['accuracy','macro_f1','balanced_accuracy','ece','transform_s','total_s']:
                    add(f, [v[f] for v in values])
                for f in names:
                    add(f, [v['classes'][f]['recall'] for v in values])
                diffs = [v['macro_f1']-items[d,m,s,'source_linear']['macro_f1']
                         for s,v in zip(plan['seeds'],values)]
                add('paired_f1',diffs)
                row.update({f'delta_{s}':v for s,v in zip(plan['seeds'],diffs)})
                result.append(row)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(result[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(result)
    return buf.getvalue()


def main():
    if not __debug__:
        raise SystemExit('Run without -O')
    fs.main()
    for line in (OUT/'SHA256SUMS.txt').read_text('utf8').splitlines():
        h, f = line.split('  ')
        assert fs.sha(OUT/f)==h, f
    actual = list(csv.DictReader(io.StringIO(tabulate())))
    expected = list(csv.DictReader((OUT/'summary.csv').read_text('utf8').splitlines()))
    assert len(actual)==len(expected)==16
    for r, e in zip(actual,expected):
        assert r.keys()==e.keys()
        for k in r:
            if k in ('direction','method','arm'):
                assert r[k]==e[k]
            else:
                assert abs(float(r[k])-float(e[k]))<1e-12
    print('TC1 verified: 24 paired heads, 48 scores, group membership, confusion, calibration, timing and deltas')


if __name__ == '__main__':
    main()
