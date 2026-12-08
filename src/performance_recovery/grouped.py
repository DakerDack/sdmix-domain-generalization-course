"""Fixed six-class grouped outer CV, using the frozen G2 training engine read-only."""
import argparse
from pathlib import Path
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import torch
from src.data.source import SubjectSplit, SourceData
from src.data.protocol import SourceAccess, settings
from src.data.preprocess import Windows, TRAIN, VALID
from src.training.run import train_source, predict
from src.models.cnn import ActivityCNN
from src.baselines.rf import score
from .data import load, folds, arrays_sha
from .common import config, provenance, write, sha


def split_indices(data, fold, positions):
    allowed = np.isin(data['position'], positions)
    groups = [np.flatnonzero(allowed & np.isin(data['subject'],fold[k])) for k in ('train','validation','outer')]
    if any(not len(g) for g in groups):
        raise ValueError('Empty group')
    if any(set(fold[a]) & set(fold[b]) for a,b in [('train','validation'),('train','outer'),('validation','outer')]):
        raise ValueError('Subject leakage')
    for indices in groups:
        if (np.bincount(data['y'][indices],minlength=6)==0).any():
            raise ValueError('Missing preregistered class')
    return groups


def evaluate(model,x,y,subject,batch=128):
    prediction=predict(model,torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)),batch)
    return {'metrics':score(y,prediction,settings()['labels']),
            'by_subject':{str(u):score(y[subject==u],prediction[subject==u],settings()['labels']) for u in sorted(set(subject))}}


def run(name, fold_id, method, seed, output, smoke=False):
    plan=config(); p=plan['B']; proof=provenance()
    if name not in p['datasets'] or method not in p['methods'] or seed not in plan['seeds']:
        raise ValueError('Outside preregistered matrix')
    if smoke and (fold_id!=0 or name!='pamap2' or seed!=7):
        raise ValueError('Only the seven fixed smokes are allowed')
    fold=folds(name)[fold_id]
    if fold!=plan['data']['folds'][name][fold_id]: raise ValueError('Fold drift')
    data=load(name)
    ti,vi,oi=split_indices(data,fold,[p['position'][name]])
    ids=np.concatenate([ti,vi])
    subject=np.array([name+':'+str(u) for u in data['subject'][ids]])
    meta=pd.DataFrame({'subject_id':subject,'domain_id':subject,'dataset_id':name,
                       'record_id':data['record'][ids], 'split':np.where(np.isin(data['subject'][ids],fold['train']),TRAIN,VALID)})
    direction='uci_har_to_pamap2' if name=='uci_har' else 'pamap2_to_uci_har'
    split=SubjectSplit(tuple(name+':'+str(u) for u in fold['train']),tuple(name+':'+str(u) for u in fold['validation']))
    source=SourceData(SourceAccess.for_direction(direction),Windows(np.ascontiguousarray(data['X'][ids]),data['y'][ids],meta),split,{})
    cfg=json.loads(Path('configs/experiments/stage_b_pilot.v1.json').read_text())
    for key in cfg.keys() & p.keys(): cfg[key]=p[key]
    cfg['coral_weight']=p['coral_weight'];cfg['epochs']=1 if smoke else p['epochs']
    cfg['seeds']=plan['seeds']; cfg['methods']=p['methods']
    result=train_source(direction,method,seed,cfg,Path(output),source=source)
    # Outer signals only transformed and predicted after source-selected checkpoint exists.
    ck=torch.load(Path(output)/'best.pt',map_location='cpu',weights_only=True)
    model=ActivityCNN(classes=6,bottleneck=cfg['bottleneck']); model.load_state_dict(ck['model']);model.eval()
    norm=ck['normalization'];mean=np.array(norm['mean']);scale=np.array(norm['scale'])
    outer=evaluate(model,((data['X'][oi]-mean[None,:,None])/scale[None,:,None]).astype(np.float32),data['y'][oi],data['subject'][oi])
    final={'status':'PASS','track':'B','exploratory':True,'dataset':name,'fold':fold,'method':method,'seed':seed,'smoke':smoke,
           'provenance':proof,'data_sha256':{k:arrays_sha(v) for k,v in data.items()},
           'normalization':norm,'best_epoch':ck['best_epoch'],'checkpoint_sha256':sha(Path(output)/'best.pt'),
           'outer':outer,'source_validation':result['best']['metrics'],'resource':result['resource']}
    write(Path(output)/'evaluation.json',final)
    print('OUTER',name,fold_id,method,seed,outer['metrics']['macro_f1'],flush=True)
    return final


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('dataset');ap.add_argument('fold',type=int);ap.add_argument('method');ap.add_argument('seed',type=int);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    try: run(a.dataset,a.fold,a.method,a.seed,a.output,a.smoke)
    except Exception as error:
        write(a.output/'failure.json',{'status':'FAILED','error':repr(error)});raise
