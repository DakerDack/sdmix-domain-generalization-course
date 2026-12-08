"""Recovery summaries: grouped subjects are the resampling unit, not windows/seeds."""
import argparse,json
from pathlib import Path
import numpy as np
from src.performance_recovery.common import config,write,sha


def from_cm(cm):
 cm=np.asarray(cm);tp=cm.diagonal();s=cm.sum(1);p=cm.sum(0)
 recall=np.divide(tp,s,out=np.zeros(len(tp)),where=s>0)
 f1=np.divide(2*tp,s+p,out=np.zeros(len(tp)),where=s+p>0)
 return {'macro_f1':float(f1.mean()),'balanced_accuracy':float(recall.mean()),'accuracy':float(tp.sum()/cm.sum())}


def summarize_b(root,output):
 plan=config();rows=[json.loads(p.read_text()) for p in Path(root).rglob('evaluation.json')]
 expected={(d,f['fold'],m,s) for d in plan['B']['datasets'] for f in plan['data']['folds'][d] for m in plan['B']['methods'] for s in plan['seeds']}
 keys=[(r['dataset'],r['fold']['fold'],r['method'],r['seed']) for r in rows]
 if len(keys)!=len(set(keys)) or set(keys)!=expected or any(r['smoke'] for r in rows):raise ValueError('Incomplete/duplicate/smoke matrix')
 commits={r['provenance']['commit'] for r in rows}
 codes={json.dumps(r['provenance']['code_sha256'],sort_keys=True) for r in rows}
 if len(commits)!=1 or len(codes)!=1:raise ValueError('Mixed scientific versions')
 for r in rows:
  if r['provenance']['plan_sha256']!=sha('configs/performance_recovery/plan.v1.json') or r['fold']!=plan['data']['folds'][r['dataset']][r['fold']['fold']]:
   raise ValueError('Configuration or split mismatch')
  if set(r['outer']['by_subject'])!={str(u) for u in r['fold']['outer']}:
   raise ValueError('Outer subject mismatch')
 result={'status':'PASS','track':'B','full_runs':len(rows),'scientific_commit':next(iter(commits)),
         'scope':'already-seen source, exploratory grouped evaluation; frozen G3 cross-dataset results remain unchanged',
         'estimand':'subject-equal, first seed-average within subject; bootstrap conditional on fitted folds and fixed seeds, does not include training-sample/fold dependence or new-seed uncertainty',
         'methods':{},'comparisons':{},'fingerprints':{p.relative_to(root).as_posix():sha(p) for p in Path(root).rglob('*.json')}}
 for d in plan['B']['datasets']:
  methods={};subject_values={};seed_values={}
  for m in plan['B']['methods']:
   group=[r for r in rows if r['dataset']==d and r['method']==m]
   users=sorted(set(u for r in group for u in r['outer']['by_subject']),key=int)
   perseed={s:{u:next(r['outer']['by_subject'][u] for r in group if r['seed']==s and u in r['outer']['by_subject']) for u in users} for s in plan['seeds']}
   values=np.array([[perseed[s][u]['macro_f1'] for u in users] for s in plan['seeds']])
   recalls=np.array([[[perseed[s][u]['classes'][c]['recall'] for c in plan['data']['six_labels']] for u in users] for s in plan['seeds']])
   class_f1=np.array([[[perseed[s][u]['classes'][c]['f1'] for c in plan['data']['six_labels']] for u in users] for s in plan['seeds']])
   pooled=[from_cm(sum(np.asarray(r['outer']['metrics']['confusion']) for r in group if r['seed']==s)) for s in plan['seeds']]
   methods[m]={'subject_equal_macro_f1':float(values.mean()),'seed_sd_subject_equal':float(values.mean(1).std(ddof=1)),
               'subject_sd_seed_average':float(values.mean(0).std(ddof=1)),
               'pooled_oof':{k:{'mean':float(np.mean([v[k] for v in pooled])),'seed_sd':float(np.std([v[k] for v in pooled],ddof=1))} for k in pooled[0]},
               'per_class_recall':dict(zip(plan['data']['six_labels'],recalls.mean((0,1)).tolist())),
               'per_class_f1':dict(zip(plan['data']['six_labels'],class_f1.mean((0,1)).tolist())),
               'by_subject_seed_average':dict(zip(users,values.mean(0).tolist())),
               'training_seconds':float(sum(r['resource']['training_seconds'] for r in group)),
               'parameters':sorted(set(r['resource']['parameters'] for r in group))}
   subject_values[m]=values.mean(0);seed_values[m]=values.mean(1)
  result['methods'][d]=methods;result['comparisons'][d]={}
  for pair in plan['statistics']['comparisons']:
   a,b=pair.split('-');difference=subject_values[a]-subject_values[b]
   rng=np.random.default_rng(20261208);samples=rng.choice(difference,size=(10000,len(difference)),replace=True).mean(1)
   low,high=np.quantile(samples,[.025,.975]).tolist();gain=float(difference.mean());seed_gain=(seed_values[a]-seed_values[b]).tolist()
   gates={'gain_ge_2pp':gain>=.02,'descriptive_CI_low_gt_0':low>0,'two_of_three_seed_gains_positive':sum(v>0 for v in seed_gain)>=2,
          'all_six_class_recall_ge_20percent':min(methods[a]['per_class_recall'].values())>=.2}
   result['comparisons'][d][pair]={'gain':gain,'CI95':[low,high],'n_subjects':len(difference),'seed_gains':seed_gain,'gates':gates,'eligible':all(gates.values())}
 write(output,result);print(json.dumps({d:{m:round(v['subject_equal_macro_f1'],4) for m,v in ms.items()} for d,ms in result['methods'].items()},indent=2))
 return result


def summarize_a(root,output):
 rows=[json.loads(p.read_text()) for p in Path(root).rglob('result.json')]
 rows=[r for r in rows if r.get('track')=='A' and not r['smoke']]
 expected={(e,m,s) for e in range(4) for m in config()['A']['methods'] for s in config()['seeds']}
 keys=[(r['env'],r['method'],r['seed']) for r in rows]
 if len(keys)!=36 or set(keys)!=expected:raise ValueError('Incomplete author matrix')
 result={'status':'PASS','full_runs':36,'run':48026207971,'methods':{},'comparisons':{},
         'scope':'official SDMix CPU algorithm and four-task protocol on raw-UCI reconstruction; original NPY preprocessing parity UNKNOWN',
         'scientific_commits':sorted(set(r['provenance']['commit'] for r in rows))}
 for r in rows:
  if r['updates']!=8551 or max(r['history'],key=lambda x:x['valid'])!=r['best']:
   raise ValueError('Author budget or source checkpoint selection mismatch')
 for m in config()['A']['methods']:
  group=[r for r in rows if r['method']==m];details={}
  seedmean=np.array([[next(r['target']['accuracy'] for r in group if r['env']==e and r['seed']==s) for e in range(4)] for s in config()['seeds']]).mean(1)
  for e in range(4):
   values=[r['target']['accuracy'] for r in group if r['env']==e]
   details[str(e)]={'accuracy_mean':float(np.mean(values)),'accuracy_sd':float(np.std(values,ddof=1))}
  result['methods'][m]={'envs':details,'accuracy_mean':float(seedmean.mean()),'accuracy_seed_sd':float(seedmean.std(ddof=1)),
                        'macro_f1_mean':float(np.mean([r['target']['macro_f1'] for r in group])),
                        'by_subject_seed_average':{str(u):float(np.mean([r['by_subject'][str(u)]['macro_f1'] for r in group if str(u) in r['by_subject']])) for u in range(8)}}
 for other in ('erm','mixup'):
  differences=np.array([result['methods']['sdmix']['by_subject_seed_average'][str(u)]-result['methods'][other]['by_subject_seed_average'][str(u)] for u in range(8)])
  samples=np.random.default_rng(20261208).choice(differences,size=(10000,8),replace=True).mean(1)
  result['comparisons']['sdmix-'+other]={'accuracy_gain':result['methods']['sdmix']['accuracy_mean']-result['methods'][other]['accuracy_mean'],
    'subject_equal_macro_f1_gain':float(differences.mean()),'descriptive_subject_CI95':np.quantile(samples,[.025,.975]).tolist(),
    'scope':'conditional fixed models and seeds, exploratory, no multiplicity correction'}
 write(output,result)
 return result


if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--track',choices=['A','B'],default='B');ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();(summarize_a if a.track=='A' else summarize_b)(a.root,a.output)
