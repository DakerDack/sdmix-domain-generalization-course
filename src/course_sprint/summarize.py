from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from src.course_sprint.run import plan,matrix,sha,write,PUBLIC,PLAN_SHA
from analysis.statistics import paired_bootstrap

ROOT=PUBLIC  # Offline regeneration from public evidence; no raw data/checkpoints needed.
assert len(list((ROOT/'fits').rglob('sprint.json')))==24
p=plan();result={'plan_sha256':PLAN_SHA,'formal_fits':24,'smokes':2,'new_extensions':0,'directions':{},'comparisons':{},'scope':p['independence']}
for d in p['directions']:
    methods={};matrices={}
    for m in p['training']['methods']:
        rows=[json.loads((ROOT/'evaluations'/d/m/(str(s)+'.json')).read_text()) for s in p['training']['seeds']]
        trains=[json.loads((ROOT/'fits'/d/m/str(s)/'result.json').read_text()) for s in p['training']['seeds']]
        people=sorted(rows[0]['by_subject'])
        v=np.array([[r['by_subject'][u]['macro_f1'] for u in people] for r in rows]);matrices[m]=v
        for row,tr in zip(rows,trains):
            assert not tr['target_accessed'] and not tr['provenance']['working_tree_dirty']
            best=max(tr['history'],key=lambda a:a['source_validation']['macro_f1'])
            assert best['epoch']==tr['best']['epoch']
            assert tr['resource']['parameters']==26118
            assert row['checkpoint_sha256']==tr['checkpoint_sha256']
        pooled={metric:{'mean':float(np.mean([r['pooled'][metric] for r in rows])),
                        'sample_sd':float(np.std([r['pooled'][metric] for r in rows],ddof=1)),
                        'seeds':[r['pooled'][metric] for r in rows]} for metric in ['macro_f1','balanced_accuracy','accuracy']}
        classes={c:{k:float(np.mean([r['by_subject'][u]['classes'][c][k] for r in rows for u in people])) for k in ['recall','f1']} for c in p['labels']}
        methods[m]={'subject_equal_macro_f1':float(v.mean()),'subject_equal_seed_sd':float(v.mean(1).std(ddof=1)),
                    'per_seed_subject_macro_f1':v.mean(1).tolist(),'by_subject_seed_average':dict(zip(people,v.mean(0).tolist())),
                    'pooled':pooled,'classes_subject_equal':classes,
                    'source_validation_macro_f1':[tr['best']['metrics']['macro_f1'] for tr in trains],
                    'training_seconds':[tr['resource']['training_seconds'] for tr in trains],
                    'inference_us':[tr['resource']['batch_inference_us_per_window'] for tr in trains],
                    'best_epochs':[tr['best']['epoch'] for tr in trains]}
    result['directions'][d]=methods;result['comparisons'][d]={}
    for cmp in p['statistics']['comparisons']:
        a,b=cmp.split('-');gain=(matrices[a]-matrices[b]).mean(1)
        ci=paired_bootstrap(matrices[a].mean(0),matrices[b].mean(0),10000,20261209)
        ci.update(per_seed_gain=gain.tolist(),positive_seeds=int((gain>0).sum()),
                  all_six_mean_recalls_ge_20=all(c['recall']>=.2 for c in methods[a]['classes_subject_equal'].values()))
        ci['reliable_gain_gate']=bool(ci['point_estimate']>=.02 and ci['ci_low']>0 and ci['positive_seeds']>=2 and ci['all_six_mean_recalls_ge_20'])
        result['comparisons'][d][cmp]=ci
result['SDMix_both_directions_robust']=all(result['comparisons'][d][cmp]['reliable_gain_gate'] for d in p['directions'] for cmp in ['sdmix-erm','sdmix-mixup'])
write(PUBLIC/'exploratory_summary.json',result)
for d,methods in result['directions'].items():
    print(d,{m:(round(r['subject_equal_macro_f1']*100,3),round(r['pooled']['macro_f1']['mean']*100,3)) for m,r in methods.items()})
print('Robust SDMix success',result['SDMix_both_directions_robust'])
