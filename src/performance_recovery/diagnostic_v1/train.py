"""One small six-class CNN trajectory; matched cross-position evaluation after freeze."""
import argparse
from pathlib import Path
import random
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from src.models.cnn import ActivityCNN
from src.training.run import extract, predict
from src.algorithms.sdmix import class_radii, pair_indices, mixed_loss
from src.performance_recovery.common import write, sha
from src.performance_recovery.data import arrays_sha
from src.data.protocol import settings
from .protocol import config, proof, ROOT
from .data import load, partitions
from .probes import evaluate


def normalizer(data,ids):
    # Both paired TRAINING positions only, identical for both factorial rows.
    x=np.concatenate([data[p][ids] for p in ['chest','wrist']])
    mean=x.mean((0,2),dtype=np.float64);scale=x.std((0,2),dtype=np.float64)
    return mean,np.where(scale>0,scale,1.)


def run(source,fold_id,method,seed,output,smoke=False):
    cfg=config();d=cfg['D1'];pr=proof()
    if source not in cfg['data']['source_positions'] or method not in d['methods'] or seed not in d['seeds'] or fold_id not in range(4):raise ValueError('Outside fixed diagnostic budget')
    if smoke and (source!='chest' or fold_id!=0 or seed!=7):raise ValueError('Outside two-smoke budget')
    if output.exists():raise FileExistsError('Existing outcome preserved')
    data=load();fold=cfg['data']['folds'][fold_id];parts=partitions(data,fold)
    ti,vi=parts['train'],parts['validation'];mean,scale=normalizer(data,ti)
    tx=lambda pos,ids:torch.from_numpy(np.ascontiguousarray((data[pos][ids]-mean[None,:,None])/scale[None,:,None],dtype=np.float32))
    x=tx(source,ti);y=torch.from_numpy(data['y'][ti]);xv=tx(source,vi)
    users=sorted(set(data['subject'][ti]));domain=torch.tensor([users.index(u) for u in data['subject'][ti]])
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(d['threads']);torch.use_deterministic_algorithms(True)
    model=ActivityCNN(classes=6,bottleneck=d['bottleneck']);opt=torch.optim.Adam(model.parameters(),lr=d['lr'],weight_decay=d['wd'])
    order_rng=torch.Generator().manual_seed(seed);pair_rng=torch.Generator().manual_seed(seed+1000);mix_rng=np.random.default_rng(seed+2000)
    history=[];best=None;started=perf_counter();output.mkdir(parents=True)
    for epoch in range(1,(1 if smoke else d['epochs'])+1):
        model.eval();radii=class_radii(extract(model,x,128),y,domain,domains=len(users),classes=6) if method=='sdmix' else None
        model.train();losses=[];order=torch.randperm(len(x),generator=order_rng)
        for anchors in order.split(d['batch']):
            opt.zero_grad(set_to_none=True)
            if method=='erm':loss=F.cross_entropy(model(x[anchors]),y[anchors])
            else:
                partner=pair_indices(y,domain,anchors,generator=pair_rng);lam=float(mix_rng.beta(d['alpha'],d['alpha']))
                loss,_=mixed_loss(model,x,y,domain,partner,anchors=anchors,lam=lam,radii=radii,method='sdmix',gamma=d['gamma'],top_k=d['top_k'])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite diagnostic loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite diagnostic gradients')
            opt.step();losses.append(float(loss.detach()))
        model.eval();ev=evaluate(data['y'][vi],predict(model,xv,128),data['subject'][vi],settings()['labels'])
        metric=float(np.mean([v['macro_f1'] for v in ev['by_subject'].values()]))
        history.append({'epoch':epoch,'loss':float(np.mean(losses)),'source_validation':ev,'selection':metric,'updates':len(losses)})
        if best is None or metric>best['value']:
            best={'epoch':epoch,'value':metric};torch.save({'model':model.state_dict(),'mean':mean.tolist(),'scale':scale.tolist(),'best':best},output/'best.pt')
        write(output/'history.json',history)
    model.load_state_dict(torch.load(output/'best.pt',weights_only=True)['model']);model.eval()
    outer={p:evaluate(data['y'][parts['outer']],predict(model,tx(p,parts['outer']),128),data['subject'][parts['outer']],settings()['labels']) for p in cfg['data']['evaluation_positions']}
    r={'status':'PASS','source':source,'fold':fold,'method':method,'seed':seed,'smoke':smoke,'provenance':pr,'best':best,'outer':outer,
       'data_manifest_sha256':sha('artifacts/performance_recovery/diagnostic_v1/paired_manifest.json'),
       'rows':{k:{'count':len(ids),'sha256':arrays_sha(ids)} for k,ids in parts.items()},'normalization':{'mean':mean.tolist(),'scale':scale.tolist(),'people':fold['train'],'positions':['chest','wrist']},
       'checkpoint_sha256':sha(output/'best.pt'),'resource':{'seconds':perf_counter()-started,'parameters':sum(p.numel() for p in model.parameters()),'total_updates':sum(h['updates'] for h in history),'epochs':len(history),'threads':2}}
    write(output/'result.json',r);print('D1',source,fold_id,method,seed,{p:round(v['metrics']['macro_f1'],4) for p,v in outer.items()},flush=True)
    return r


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('source');a.add_argument('fold',type=int);a.add_argument('method');a.add_argument('seed',type=int);a.add_argument('--output',type=Path,required=True);a.add_argument('--smoke',action='store_true');v=a.parse_args()
    try:run(v.source,v.fold,v.method,v.seed,v.output,v.smoke)
    except Exception as e:write(v.output/'failure.json',{'status':'FAILED','error':repr(e)});raise
