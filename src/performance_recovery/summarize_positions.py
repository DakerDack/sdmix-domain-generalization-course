"""S2 statistics, only executable on the exact complete frozen matrix."""
from pathlib import Path
import json
import numpy as np
from src.performance_recovery.common import write,sha,config
from src.performance_recovery.positions import position_config

def summarize(root,output):
 p=position_config();rows=[json.loads(f.read_text()) for f in Path(root).rglob('result.json')]
 keys=[(r['target_position'],r['fold']['fold'],r['method'],r['seed']) for r in rows]
 expected={(t,f['fold'],m,s) for t in p['positions'] for f in p['folds'] for m in p['methods'] for s in p['seeds']}
 if len(rows)!=144 or len(set(keys))!=144 or set(keys)!=expected or any(r['smoke'] for r in rows):raise ValueError('Not the complete144-run matrix')
 if len({r['provenance']['commit'] for r in rows})!=1:raise ValueError('Mixed scientific commits')
 for r in rows:
  if r['positions_config_sha256']!=sha('configs/performance_recovery/positions.v1.json') or r['fold']!=p['folds'][r['fold']['fold']]:raise ValueError('Configuration drift')
  if r['budget']['epochs']!=20:raise ValueError('Training budget drift')
 methods={};vals={};recalls={};seeds=p['seeds'];users=[f'pamap2:{u}' for u in range(101,109)];positions=p['positions'];labels=config()['data']['six_labels']
 for m in p['methods']:
  for selection in ['pooled','worst_source_location']:
   key=m+'/'+selection
   cube=np.empty((3,3,8));recall=np.empty((3,3,8,6));f1=np.empty_like(recall);pooled={}
   for i,t in enumerate(positions):
    for j,s in enumerate(seeds):
     group=[r for r in rows if r['target_position']==t and r['method']==m and r['seed']==s]
     for k,u in enumerate(users):
      rr=next(r['outer'][selection]['by_subject'][u] for r in group if u in r['outer'][selection]['by_subject'])
      cube[i,j,k]=rr['macro_f1'];recall[i,j,k]=[rr['classes'][c]['recall'] for c in labels];f1[i,j,k]=[rr['classes'][c]['f1'] for c in labels]
   vals[key]=cube;recalls[key]=recall
   methods[key]={'subject_equal_macro_f1':float(cube.mean()),'seed_sd':float(cube.mean((0,2)).std(ddof=1)),
      'per_position':{t:{'subject_equal_macro_f1':float(cube[i].mean()),'seed_sd':float(cube[i].mean(1).std(ddof=1)),
                        'recall':dict(zip(labels,recall[i].mean((0,1)).tolist())),'f1':dict(zip(labels,f1[i].mean((0,1)).tolist()))} for i,t in enumerate(positions)},
      'by_subject_seed_position_average':dict(zip(users,cube.mean((0,1)).tolist()))}
 comparisons={}
 for expression in p['comparisons']['per_target_position']:
  a,b=expression.split(' - ');delta=vals[a]-vals[b];subjectdelta=delta.mean((0,1));rng=np.random.default_rng(20261208)
  ci=np.quantile(rng.choice(subjectdelta,size=(10000,8),replace=True).mean(1),[.025,.975]).tolist()
  seedgains=delta.mean((0,2));posgains=delta.mean((1,2));g=p['gates']
  gates={'gain_ge_2pp':float(delta.mean())>=g['mean_gain_min'],'every_position_ge_minus2pp':bool((posgains>=g['each_position_gain_min']).all()),
   'each_position_all_classes_recall_ge_20percent':bool((recalls[a].mean((1,2))>=g['each_target_position_six_class_subjectmean_recall_min']).all()),
   'at_least2_positive_seeds':int((seedgains>0).sum())>=g['positive_seed_count_min'],'descriptive_CI_lower_gt0':ci[0]>0}
  comparisons[expression]={'mean_gain':float(delta.mean()),'descriptive_CI95':ci,'seed_gains':seedgains.tolist(),'position_gains':dict(zip(positions,posgains.tolist())),'gates':gates,'eligible':all(gates.values())}
 result={'status':'PASS','full_runs':len(rows),'scientific_commit':rows[0]['provenance']['commit'],'positions_config_sha256':sha('configs/performance_recovery/positions.v1.json'),
   'scope':'exploratory subject+position holdout of already-seen source assets, not independent target','estimand':'seed-average per subject and position, then position-average within each subject, then equal subject mean. CI resamples8people, not24sensors or seeds; conditional on fitted folds; fold dependence/new-seed variance not covered; no multiplicity correction',
   'methods':methods,'comparisons':comparisons,'eligible':[k for k,v in comparisons.items() if v['eligible']],
   'USC_HAD':'HOLDOUT_NOT_OPENED','fingerprints':{f.relative_to(root).as_posix():sha(f) for f in Path(root).rglob('*.json')}}
 write(output,result);return result

if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--output',type=Path,required=True);v=a.parse_args();r=summarize(v.root,v.output);print({k:round(v['subject_equal_macro_f1'],5) for k,v in r['methods'].items()});print(r['comparisons'])
