"""Paired factorial and physical-probe summaries, no new fits or selection."""
import json
from pathlib import Path
import numpy as np
from src.performance_recovery.common import write
from .protocol import config, PUBLIC, ROOT


def ci(values):
    values=np.asarray(values)
    samples=np.random.default_rng(20261209).choice(values,size=(10000,len(values)),replace=True).mean(1)
    return {'mean':float(values.mean()),'CI95':np.quantile(samples,[.025,.975]).tolist(),'n_subjects':len(values)}


def load_probes(path):
    path=Path(path);record=json.loads(path.read_text())
    if record.get('sharded'):
        for dataset in ['PAM','UCI']:
            record[dataset]=[json.loads((path.parent/name).read_text()) for name in record[dataset]]
        record.pop('sharded')
    return record


def summarize(root,probe_path,output):
    cfg=config();rows=[json.loads(p.read_text()) for p in Path(root).rglob('result.json')]
    expected={(p,f,m,s) for p in ['chest','wrist'] for f in range(4) for m in ['erm','sdmix'] for s in [7,17,27]}
    keys=[(r['source'],r['fold']['fold'],r['method'],r['seed']) for r in rows]
    if set(keys)!=expected or len(keys)!=48 or any(r['smoke'] for r in rows):raise ValueError('Incomplete matched matrix')
    if len({r['provenance']['commit'] for r in rows})!=1:raise ValueError('Mixed D1 code versions')
    methods={};contrast={}
    for method in ['erm','sdmix']:
        cells={};bycell={}
        for source in ['chest','wrist']:
            for target in ['chest','wrist','ankle']:
                group=[r for r in rows if r['method']==method and r['source']==source]
                matrix=np.array([[next(r['outer'][target]['by_subject'][str(u)]['macro_f1'] for r in group if r['seed']==s and str(u) in r['outer'][target]['by_subject']) for u in range(101,109)] for s in [7,17,27]])
                classes={c:{metric:float(np.mean([v['classes'][c][metric] for r in group for v in r['outer'][target]['by_subject'].values()])) for metric in ['recall','f1']} for c in cfg['data']['labels']}
                key=source+'>'+target;bycell[key]=matrix
                cells[key]={'subject_F1':float(matrix.mean()),'seed_SD':float(matrix.mean(1).std(ddof=1)),'by_subject_seed_average':dict(zip(map(str,range(101,109)),matrix.mean(0).tolist())),'classes':classes}
        diag=(bycell['chest>chest']+bycell['wrist>wrist'])/2
        off=(bycell['chest>wrist']+bycell['wrist>chest'])/2
        contrast[method]={'same_position_F1':float(diag.mean()),'cross_position_F1':float(off.mean()),'same_minus_cross':ci((diag-off).mean(0)),
                          'source_chest_same_minus_cross':ci((bycell['chest>chest']-bycell['chest>wrist']).mean(0)),
                          'source_wrist_same_minus_cross':ci((bycell['wrist>wrist']-bycell['wrist>chest']).mean(0))}
        methods[method]=cells
    p=load_probes(probe_path);probes={}
    for kind in cfg['D2']['features']:
        probes[kind]={}
        for source in ['chest','wrist']:
            for target in ['chest','wrist','ankle']:
                group=[r for r in p['PAM'] if r['source']==source and r['features']==kind]
                six=[v for r in group if not r['binary_diagnostic'] for v in r['partitions']['outer'][target]['by_subject'].values()]
                binary=[v for r in group if r['binary_diagnostic'] for v in r['partitions']['outer'][target]['by_subject'].values()]
                probes[kind][source+'>'+target]={'six_F1':float(np.mean([v['macro_f1'] for v in six])),
                    'binary_BA':float(np.mean([v['balanced_accuracy'] for v in binary])),
                    'sitting_recall_six':float(np.mean([v['classes']['sitting']['recall'] for v in six])),
                    'standing_recall_six':float(np.mean([v['classes']['standing']['recall'] for v in six]))}
    result={'status':'PASS','full_runs':48,'probe_fits':p['fits'],'D1_scientific_commit':rows[0]['provenance']['commit'],'D2_scientific_commit':p['provenance']['commit'],
        'factorial':methods,'contrasts':contrast,'probes':probes,'D3_inner_gate':p['D3_inner_gate'],'D3_allowed':p['D3_allowed'],
        'D3_candidate_runs':0,'scope':'diagnostic only; 8pairedpeople conditional fixedseeds/models, no multiplicity correction; no fundamental information-impossibility claim','USC_HAD':'HOLDOUT_NOT_OPENED'}
    write(output,result);return result


if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=ROOT/'formal');a.add_argument('--probes',type=Path,default=ROOT/'probes.json');a.add_argument('--output',type=Path,default=ROOT/'summary.json');v=a.parse_args()
    r=summarize(v.root,v.probes,v.output);print(r['contrasts']);print('D3 allowed',r['D3_allowed'])
