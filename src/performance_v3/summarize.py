"""Complete V3 source matrix and the immutable preregistered reliability gates."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.data.acquire import digest, write_json
from src.performance_v3.protocol import read_config


def select_candidate(rows, cfg):
    expected={(m,c['id'],s) for m in cfg['modes'] for c in cfg['candidates'] for s in cfg['seeds']}
    if set(rows)!=expected:
        raise ValueError('Complete preregistered 72-run matrix required')
    frozen=json.loads(Path('artifacts/performance_v2/dev/summary_v1/summary.json').read_text())
    floors={d:next(r['macro_f1_mean'] for r in frozen['metrics'] if r['mode']=='pooled' and
                  r['candidate']=='b0_sdmix' and r['validation_dataset']==d) for d in cfg['datasets']}
    rules=cfg['selection']; audit=[]
    for cid in rules['eligible']:
        directions={};all_gains=[]
        for mode,d in [('uci_only','pamap2'),('pam_only','uci_har')]:
            metrics=[rows[mode,cid,s]['validation'][d]['clean'] for s in cfg['seeds']]
            gains=[r['macro_f1']-rows[mode,rules['reference'],s]['validation'][d]['clean']['macro_f1']
                   for r,s in zip(metrics,cfg['seeds'])]
            all_gains.extend(gains)
            directions[mode]={'validation_dataset':d,'seed_gains_vs_r2_erm':gains,'mean_gain':float(np.mean(gains)),
                'noninferior_seeds':sum(v>=-rules['seed_noninferiority_margin'] for v in gains),
                'mean_class_recall':{c:float(np.mean([r['classes'][c]['recall'] for r in metrics])) for c in cfg['labels']}}
        pooled_gains={d:float(np.mean([rows['pooled',cid,s]['validation'][d]['clean']['macro_f1'] for s in cfg['seeds']]))-floors[d]
                      for d in cfg['datasets']}
        current_gains={d:float(np.mean([rows['pooled',cid,s]['validation'][d]['clean']['macro_f1']-
                        rows['pooled','b0_sdmix',s]['validation'][d]['clean']['macro_f1'] for s in cfg['seeds']])) for d in cfg['datasets']}
        checks={'mean_gain':np.mean(all_gains)>=rules['minimum_bidirectional_mean_gain'],
                'each_direction_noninferior':all(r['mean_gain']>=rules['minimum_direction_mean_gain'] for r in directions.values()),
                'every_class_recall':all(min(r['mean_class_recall'].values())>=rules['minimum_mean_class_recall_each_direction'] for r in directions.values()),
                'pooled_source_retained':min(pooled_gains.values())>=-rules['maximum_pooled_f1_drop_from_v2_b0_sdmix'],
                'seed_stability':all(r['noninferior_seeds']>=rules['minimum_noninferior_seeds_each_direction'] for r in directions.values())}
        audit.append({'candidate':cid,'directions':directions,'mean_gain':float(np.mean(all_gains)),
                      'pooled_gain_vs_frozen_v2':pooled_gains,'pooled_gain_vs_current_b0':current_gains,
                      'checks':{k:bool(v) for k,v in checks.items()},'eligible':bool(all(checks.values()))})
    eligible=[r for r in audit if r['eligible']]
    selected=max(eligible,key=lambda r:r['mean_gain'])['candidate'] if eligible else None
    return {'selected':selected,'development_status':'DEVELOPMENT_QUALIFIED' if selected else 'DEVELOPMENT_FAILED',
            'candidate_audit':audit,'generate_holdout_candidate':selected is not None,
            'gate':'P2_REVIEW_PENDING','holdout_status':'HOLDOUT_NOT_OPENED'}


def aggregate(root, output):
    cfg=read_config()
    if output.exists():raise FileExistsError('Existing V3 summary preserved')
    rows={};evidence=[]
    for mode in cfg['modes']:
        for c in cfg['candidates']:
            for seed in cfg['seeds']:
                path=root/mode/c['id']/str(seed)/'result.json';r=json.loads(path.read_text())
                if (r['status']!='PASS' or r['smoke'] or r['config']!=cfg or r['candidate']!=c or r['seed']!=seed or r['mode']!=mode
                    or r['independent_holdout_accessed'] or r['holdout_status']!='HOLDOUT_NOT_OPENED' or r['provenance']['working_tree_dirty']):
                    raise ValueError('Run does not match clean frozen V3 matrix: '+str(path))
                rows[mode,c['id'],seed]=r;evidence.append(digest(path))
    commits={r['provenance']['commit'] for r in rows.values()}
    if len(commits)!=1:raise ValueError('All 72 runs require the same clean scientific commit')
    selection=select_candidate(rows,cfg);metrics=[]
    for mode in cfg['modes']:
        for c in cfg['candidates']:
            for d in cfg['datasets']:
                group=[rows[mode,c['id'],s] for s in cfg['seeds']]
                row={'mode':mode,'candidate':c['id'],'validation_dataset':d}
                for metric in ('macro_f1','balanced_accuracy','accuracy'):
                    values=[r['validation'][d]['clean'][metric] for r in group]
                    row[metric+'_mean']=float(np.mean(values));row[metric+'_sample_sd']=float(np.std(values,ddof=1))
                row['parameters']=group[0]['resource']['parameters']
                row['training_seconds_mean']=float(np.mean([r['resource']['training_seconds'] for r in group]))
                row['transform_inference_us_per_window_mean']=float(np.mean([r['validation'][d]['batch_transform_inference_us_per_window'] for r in group]))
                row['worst_fixed_rotation_f1_mean']=float(np.mean([min(v['macro_f1'] for v in r['validation'][d]['stress'].values()) for r in group]))
                metrics.append(row)
    output.mkdir(parents=True)
    with (output/'metrics.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    write_json(output/'summary.json',{'status':'PASS','run_count':len(rows),'scientific_commit':next(iter(commits)),
        'scope':cfg['scope'],'config':cfg,'selection':selection,'metrics':metrics,'evidence':evidence,
        'frozen_v2_reference':digest(Path('artifacts/performance_v2/dev/summary_v1/summary.json')),
        'gate':'P2_REVIEW_PENDING','holdout_status':'HOLDOUT_NOT_OPENED'})
    print(json.dumps(selection,indent=2),flush=True)
    return selection


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();aggregate(args.runs,args.output)


if __name__=='__main__':main()
