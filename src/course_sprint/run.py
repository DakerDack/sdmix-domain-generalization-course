"""Issue9 fixed exploratory matrix. Frozen G1/G2 engines remain read-only."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import numpy as np
import pandas as pd
import torch
from src.data.source import SourceData, SubjectSplit
from src.data.preprocess import Windows, TRAIN, VALID
from src.models.cnn import ActivityCNN
from src.training.run import train_source, predict
from src.baselines.rf import score
from src.performance_recovery.data import load as old_load

PLAN=Path('configs/course_sprint/plan.v1.json')
PLAN_SHA='52824295f40f956145a8d88455ac8be9001c7705a116448e03933436b120ced2'
ROOT=Path('.tools/course_sprint')
PUBLIC=Path('artifacts/course_sprint')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')


def plan():
    if sha(PLAN)!=PLAN_SHA:raise ValueError('Preregistered plan changed')
    return json.loads(PLAN.read_text(encoding='utf8'))


def matrix():
    p=plan()
    return [(d,m,s) for d in p['directions'] for m in p['training']['methods'] for s in p['training']['seeds']]


def dsads_arrays(x,y):
    mapping={a-1:i for i,a in enumerate(plan()['dsads_activity_ids'])}
    ids=np.flatnonzero((y[:,2]==0)&np.isin(y[:,0],list(mapping)))
    return {'X':np.ascontiguousarray(x[ids,:3,:64]),'y':np.array([mapping[a] for a in y[ids,0]],dtype=np.int64),
            'subject':y[ids,1]+1,'record':np.array([f'p{y[i,1]+1}/a{y[i,0]+1:02}/s{(i//5)%60+1:02}' for i in ids])}


def prepare():
    p=plan(); cache=ROOT/'data'
    if cache.exists():raise FileExistsError('Preserve existing prepared data')
    cache.mkdir()
    x=ROOT/'dsads/dsads_x.npy';y=ROOT/'dsads/dsads_y.npy'
    assert sha(x)==p['dsads']['x_sha256'] and sha(y)==p['dsads']['y_sha256']
    assert sha('.tools/recovery/data/pamap2.npz')==p['pamap2']['cache_sha256']
    ds=dsads_arrays(np.load(x,allow_pickle=False),np.load(y,allow_pickle=False))
    old=old_load('pamap2');mask=old['position']=='chest'
    pam={k:np.ascontiguousarray(old[k][mask]) for k in ['X','y','subject','record']}
    summary={'plan_sha256':PLAN_SHA,'datasets':{},'scope':'already-seen source data; no performance inspection'}
    for name,arrays in [('dsads',ds),('pamap2',pam)]:
        assert arrays['X'].shape==(len(arrays['y']),3,64) and np.isfinite(arrays['X']).all()
        assert arrays['X'].dtype==np.float32
        counts={str(u):np.bincount(arrays['y'][arrays['subject']==u],minlength=6).tolist() for u in sorted(set(arrays['subject']))}
        assert all(min(c)>0 for c in counts.values())
        # Exact cross-person duplicates would make user grouping suspect; refuse them.
        owners={}
        for w,u in zip(arrays['X'],arrays['subject']):
            h=hashlib.sha256(w.tobytes()).digest()
            if owners.setdefault(h,u)!=u:raise ValueError('Exact window duplicate across people')
        path=cache/(name+'.npz');np.savez_compressed(path,**arrays)
        summary['datasets'][name]={'cache_sha256':sha(path),'shape':list(arrays['X'].shape),
                                  'counts':counts,'duplicate_cross_subject':False,
                                  'array_sha256':{k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in arrays.items()}}
    write(PUBLIC/'prepared_data.json',summary)
    print('PASS PREPARED', {k:v['shape'] for k,v in summary['datasets'].items()},flush=True)


def load(name):
    proof=json.loads((PUBLIC/'prepared_data.json').read_text())
    path=ROOT/'data'/(name+'.npz')
    if sha(path)!=proof['datasets'][name]['cache_sha256']:raise ValueError('Prepared input fingerprint mismatch')
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def source_object(name,data):
    p=plan();valid=p[name]['validation'];train=p[name]['train']
    if set(train)&set(valid):raise ValueError('Subject overlap')
    users=np.unique(data['subject']);observed_train=sorted(set(users)&set(train));observed_valid=sorted(set(users)&set(valid))
    if not observed_train or not observed_valid:raise ValueError('Empty source partition')
    if set(users)!=set(observed_train+observed_valid):raise ValueError('Unassigned source subject')
    subject=np.array([name+':'+str(u) for u in data['subject']])
    meta=pd.DataFrame({'subject_id':subject,'domain_id':subject,'dataset_id':name,'record_id':data['record'],
                       'split':np.where(np.isin(data['subject'],train),TRAIN,VALID)})
    split=SubjectSplit(tuple(name+':'+str(u) for u in observed_train),tuple(name+':'+str(u) for u in observed_valid))
    actual=name+'_to_'+('pamap2' if name=='dsads' else 'dsads')
    # Explicit object + non-default source_root avoid all legacy engine data readers.
    access=SimpleNamespace(source=name,direction=p['engine_aliases'][actual],root=(ROOT/'data').resolve())
    return SourceData(access,Windows(np.ascontiguousarray(data['X']),data['y'],meta),split,{})


def train(direction,method,seed,smoke=False):
    p=plan();key=(direction,method,seed)
    if key not in matrix():raise ValueError('Not in frozen matrix')
    if smoke and list(key) not in p['smokes']:raise ValueError('Unregistered smoke')
    if subprocess.check_output(['git','status','--porcelain']).strip():raise ValueError('Commit code and preparation before training')
    name=direction.split('_to_')[0];source=source_object(name,load(name))
    cfg=dict(p['training']);cfg['epochs']=1 if smoke else cfg['epochs']
    output=ROOT/('smoke' if smoke else 'fits')/direction/method/str(seed)
    result=train_source(p['engine_aliases'][direction],method,seed,cfg,output,source=source,source_root=ROOT/'data')
    write(output/'sprint.json',{'actual_direction':direction,'engine_direction_alias':p['engine_aliases'][direction],
                              'source_dataset':name,'plan_sha256':PLAN_SHA,'smoke':smoke,
                              'checkpoint_sha256':sha(output/'best.pt'),'training_commit':result['provenance']['commit'],
                              'target_evaluated':False})
    return result


def require_complete_matrix(root):
    for d,m,s in matrix():
        path=root/d/m/str(s)
        if not (path/'sprint.json').is_file():raise PermissionError('All 24 source checkpoints must be frozen before target evaluation')
        record=json.loads((path/'sprint.json').read_text())
        if record['smoke'] or record['plan_sha256']!=PLAN_SHA or record['checkpoint_sha256']!=sha(path/'best.pt'):
            raise ValueError('Checkpoint/contract fingerprint mismatch')


def evaluate_all():
    p=plan();root=ROOT/'fits';require_complete_matrix(root)
    out=ROOT/'evaluations'
    if out.exists():raise FileExistsError('Preserve first exploratory evaluation')
    out.mkdir();torch.set_num_threads(p['training']['threads'])
    for d,m,s in matrix():
        name=d.split('_to_')[1];data=load(name);path=root/d/m/str(s)
        ck=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
        model=ActivityCNN(classes=6,bottleneck=p['training']['bottleneck']);model.load_state_dict(ck['model']);model.eval()
        norm=ck['normalization'];mean=np.array(norm['mean']);scale=np.array(norm['scale'])
        x=np.ascontiguousarray(((data['X']-mean[None,:,None])/scale[None,:,None]).astype(np.float32))
        pred=predict(model,torch.from_numpy(x),p['training']['batch_size'])
        metrics=score(data['y'],pred,p['labels'])
        subjects={str(u):score(data['y'][data['subject']==u],pred[data['subject']==u],p['labels']) for u in sorted(set(data['subject']))}
        value={'scope':p['independence'],'direction':d,'method':m,'seed':s,'plan_sha256':PLAN_SHA,
               'checkpoint_sha256':sha(path/'best.pt'),'training_commit':json.loads((path/'sprint.json').read_text())['training_commit'],
               'pooled':metrics,'by_subject':subjects,'all_24_source_checkpoints_verified_before_evaluation':True}
        write(out/d/m/(str(s)+'.json'),value)
        print('EXPLORE',d,m,s,metrics['macro_f1'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','smoke','train','evaluate']);a=ap.parse_args()
    try:
        if a.action=='prepare':prepare()
        elif a.action=='evaluate':evaluate_all()
        else:
            keys=[tuple(k) for k in plan()['smokes']] if a.action=='smoke' else matrix()
            for d,m,s in keys:train(d,m,s,a.action=='smoke')
    except Exception as e:
        write(ROOT/('failure_'+a.action+'.json'),{'status':'FAILED','error':repr(e),'action':a.action})
        raise
