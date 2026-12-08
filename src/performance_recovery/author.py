"""Full fixed official cross_people loop, CPU migration and explicit ERM/Mixup controls.

The immutable Microsoft snapshot remains ignored. Original SDMix updates, radius
estimators, architecture, optimizer, data loader and source split are imported.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from src.training.author_check import snapshot, SNAPSHOT
from src.baselines.rf import score
from .common import config, provenance, sha, write


def cpu_snapshot():
    record=snapshot(); dest=Path('.tools/recovery/official_cpu/sdmix'); changes=[]
    for path in (SNAPSHOT/'sdmix').rglob('*.py'):
        text=path.read_text(encoding='utf8')
        converted,count=re.subn(r'\.cuda\(\s*\)', '.cpu()',text)
        # The only torchvision use creates a transform that ActList immediately
        # overwrites with None. Remove that unused dependency, not an input transform.
        unused=0
        if path.name=='util.py' and path.parent.name=='actdata':
            converted=converted.replace('from torchvision import transforms','')
            converted,unused=re.subn(r'return transforms.Compose\(\[\s*transforms.ToTensor\(\)\s*\]\)', 'return None',converted)
            if unused!=2: raise ValueError('Upstream transform changed')
        target=dest/path.relative_to(SNAPSHOT/'sdmix');target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(converted.encode())
        changes.append({'path':path.relative_to(SNAPSHOT).as_posix(),'original_sha256':sha(path),'cpu_sha256':sha(target),'cuda_to_cpu':count,'unused_transform_removed':unused})
    return dest,record,changes


def control_update(self,minibatches,opt,sch):
    from datautil.util import random_pairs_of_minibatches_by_domainperm
    if self.args.recovery_method=='erm':
        x=torch.cat([b[0] for b in minibatches]).float();y=torch.cat([b[1] for b in minibatches]).long()
        objective=F.cross_entropy(self.predict(x),y)
    else:
        objective=0
        for (xi,yi,_),(xj,yj,_) in random_pairs_of_minibatches_by_domainperm(minibatches):
            lam=np.random.beta(self.args.mixupalpha,self.args.mixupalpha)
            prediction=self.predict(lam*xi.float()+(1-lam)*xj.float())
            objective+=lam*F.cross_entropy(prediction,yi.long())+(1-lam)*F.cross_entropy(prediction,yj.long())
        objective/=len(minibatches)
    opt.zero_grad();objective.backward();opt.step()
    return {'class':objective.item()}


def run(env,method,seed,output,data_root,smoke=False):
    plan=config();p=plan['A'];proof=provenance()
    if env not in p['test_envs'] or method not in p['methods'] or seed not in plan['seeds']:
        raise ValueError('Unregistered author run')
    if smoke and (env!=0 or seed!=7): raise ValueError('Only fixed author smokes allowed')
    if output.exists(): raise FileExistsError(output)
    output.mkdir(parents=True)
    root,reference,changes=cpu_snapshot();sys.path.insert(0,str(root.resolve()))
    from utils.util import get_args,act_param_init,set_random_seed,train_valid_target_eval_names
    from datautil.getdataloader import get_act_dataloader
    from alg.algs.SDMix import SDMix
    from alg.opt import get_optimizer,get_scheduler
    from alg.modelopera import accuracy
    old=sys.argv;sys.argv=['train.py'];args=get_args();sys.argv=old
    args=act_param_init(args);task=p['task_parameters'][env]
    for key,value in {'data_dir':str(data_root.resolve())+'/', 'N_WORKERS':0,'seed':0,'seed1':seed,'test_envs':[env],
                      'mixupalpha':task['alpha'],'normstyle':task['normstyle'],'disttype':task['disttype'],
                      'mixup_ld_margin':task['gamma'],'top_k':task['top_k'],'mixupregtype':'ld-margin',
                      'algorithm':'SDMix','recovery_method':method}.items(): setattr(args,key,value)
    set_random_seed(seed);torch.set_num_threads(p['threads']);torch.use_deterministic_algorithms(True)
    loaders,tr_loaders,evaluations,in_splits,_,eval_names,weights,_=get_act_dataloader(args)
    # Assert the removed transform was already disabled in the upstream dataset.
    assert all(d.transform is None for d,_ in in_splits)
    model=SDMix(args).cpu()
    if method!='sdmix':
        from types import MethodType
        model.update=MethodType(control_update,model)
    model.train();opt=get_optimizer(model,args);sch=get_scheduler(opt,args)
    args.steps_per_epoch=min(len(d)/args.batch_size for d,_ in in_splits)
    if args.steps_per_epoch!=57: raise ValueError('Unexpected official cohort size')
    steps=p['smoke_updates'] if smoke else int(args.max_epoch*args.steps_per_epoch)+1
    if not smoke and steps!=p['total_updates']: raise ValueError('Budget drift')
    iterator=zip(*loaders);names=train_valid_target_eval_names(args)
    best=None;history=[];started=perf_counter();losses=[]
    for step in range(steps):
        minibatches=list(next(iterator))
        if method=='sdmix' and step%int(args.steps_per_epoch*args.r_update_feq)==0:
            model.update_r(tr_loaders,args.num_classes)
            radii=np.array([[float(v) for v in row] for row in model.class_r])
            if not np.isfinite(radii).all() or (radii<=0).any(): raise FloatingPointError('Official radii invalid')
        value=model.update(minibatches,opt,sch)['class']
        if not np.isfinite(value) or any(not torch.isfinite(v).all() for v in model.parameters()):
            raise FloatingPointError('Nonfinite official training')
        losses.append(value)
        if step%args.checkpoint_freq==0 or step==steps-1:
            scores={n:accuracy(model,dl,w) for n,dl,w in zip(eval_names,evaluations,weights)}
            metrics={k:float(np.mean([scores[n] for n in v])) for k,v in names.items()}
            row={'step':step,'epoch':step/args.steps_per_epoch,'mean_loss':float(np.mean(losses)),**metrics,'elapsed_s':perf_counter()-started}
            history.append(row);losses=[]
            if best is None or metrics['valid']>best['valid']:
                best=copy.deepcopy(row)
                torch.save({'model':model.state_dict(),'args':vars(args),'step':step},output/'best.pt')
            write(output/'history.json',history)
            print('AUTHOR',env,method,seed,step,metrics,'seconds',round(perf_counter()-started,2),flush=True)
    checkpoint=torch.load(output/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['model']);model.eval()
    target_loader=evaluations[eval_names.index(names['target'][0])]
    ys=[];ps=[]
    with torch.no_grad():
        for b in target_loader:
            ys.extend(b[1].numpy());ps.extend(model.predict(b[0].float()).argmax(1).numpy())
    y=np.array(ys);pred=np.array(ps);labels=[f'activity_{i+1}' for i in range(19)]
    metric=score(y,pred,labels)
    if abs(metric['accuracy']-best['target'])>1e-12: raise AssertionError('Checkpoint/official target mismatch')
    # ActList concatenates the two people in documented group order, 1140 each.
    subject_metrics={str(u):score(y[i*1140:(i+1)*1140],pred[i*1140:(i+1)*1140],labels) for i,u in enumerate(p['groups'][env])}
    result={'status':'PASS','track':'A','env':env,'method':method,'seed':seed,'smoke':smoke,'updates':steps,
            'provenance':proof,'author':reference,'compatibility':changes,'args':vars(args),'best':best,'target':metric,
            'by_subject':subject_metrics,'history':history,'checkpoint_sha256':sha(output/'best.pt'),
            'data':{str(k):sha(data_root/'dsads'/('dsads_'+k+'.npy')) for k in ('x','y')},
            'resource':{'seconds':perf_counter()-started,'parameters':sum(p.numel() for p in model.parameters()),'threads':p['threads']},
            'scope':'published DSADS reconstruction benchmark; original NPY parity UNKNOWN; not independent target'}
    write(output/'result.json',result);return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('env',type=int);ap.add_argument('method');ap.add_argument('seed',type=int);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--data-root',type=Path,default=Path('.tools/recovery/dsads'));ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    try:run(a.env,a.method,a.seed,a.output,a.data_root,a.smoke)
    except Exception as e:write(a.output/'failure.json',{'status':'FAILED','error':repr(e)});raise
