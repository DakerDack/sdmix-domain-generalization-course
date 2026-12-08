"""Two preregistered source-position strategies; no architecture or target tuning."""
from pathlib import Path
import argparse,json,random,math,time
import numpy as np
import torch
from torch.nn import functional as F
from src.models.cnn import ActivityCNN
from src.algorithms.sdmix import class_radii,mixed_loss,pair_indices
from src.training.run import extract,predict
from src.baselines.rf import score
from src.data.protocol import settings
from src.performance_recovery.data import load,folds,arrays_sha
from src.performance_recovery.common import config,provenance,write,sha

POSITIONS_SHA='899ea3e2bab59d68df194220512d933a323d82f0787383e4d2c36680f967b802'


def position_config():
 path=Path('configs/performance_recovery/positions.v1.json')
 if sha(path)!=POSITIONS_SHA:raise ValueError('Frozen source-position contract changed')
 return json.loads(path.read_text())


def partition_positions(data,train_users,valid_users,outer_users,source,target):
 if set(train_users)&set(valid_users) or set(train_users+valid_users)&set(outer_users):
  raise ValueError('Subject leakage')
 if target in source:raise ValueError('Outer position leaked into sources')
 return (np.flatnonzero(np.isin(data['subject'],train_users)&np.isin(data['position'],source)),
         np.flatnonzero(np.isin(data['subject'],valid_users)&np.isin(data['position'],source)),
         np.flatnonzero(np.isin(data['subject'],outer_users)&(data['position']==target)))


def sampler_weights(subject,position,balanced):
 weights=np.ones(len(subject),dtype=np.float64)
 if balanced:
  # Uniform source position, then uniform training person within that position.
  for p in np.unique(position):
   for u in np.unique(subject[position==p]):
    mask=(position==p)&(subject==u)
    weights[mask]=1/(len(np.unique(position))*len(np.unique(subject[position==p]))*mask.sum())
 return torch.tensor(weights/weights.sum(),dtype=torch.float64)


def run(target,fold_id,method,seed,output,smoke=False):
 p=position_config()
 proof=provenance();plan=config()
 if target not in p['positions'] or method not in p['methods'] or seed not in plan['seeds'] or fold_id not in range(4):
  raise ValueError('Unregistered position run')
 if smoke and (target!='chest' or fold_id!=0 or seed!=7):raise ValueError('Unregistered position smoke')
 if output.exists():raise FileExistsError(output)
 pam=load('pamap2');uci=load('uci_har');fold=folds('pamap2')[fold_id]
 source=[x for x in p['positions'] if x!=target]+['waist']
 data={}
 for key in pam:
  a=pam[key];b=uci[key]
  if key=='subject':
   a=np.array(['pamap2:'+str(u) for u in a]);b=np.array(['uci_har:'+str(u) for u in b])
  data[key]=np.concatenate([a,b])
 train_users=['pamap2:'+str(u) for u in fold['train']]+['uci_har:'+str(u) for u in p['uci_subjects']['train']]
 valid_users=['pamap2:'+str(u) for u in fold['validation']]+['uci_har:'+str(u) for u in p['uci_subjects']['validation']]
 outer_users=['pamap2:'+str(u) for u in fold['outer']]
 # Exclude ALL locations of outer people from both train and inner validation.
 train,valid,outer=partition_positions(data,train_users,valid_users,outer_users,source,target)
 for ids in (train,valid,outer):
  if (np.bincount(data['y'][ids],minlength=6)==0).any():raise ValueError('Missing six-class support')
 output.mkdir(parents=True)
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 raw=np.ascontiguousarray(data['X'][train]);mean=raw.mean((0,2),dtype=np.float64);scale=raw.std((0,2),dtype=np.float64);scale=np.where(scale>0,scale,1.)
 x=torch.from_numpy(((raw-mean[None,:,None])/scale[None,:,None]).astype(np.float32));y=torch.from_numpy(data['y'][train])
 xv=torch.from_numpy(((data['X'][valid]-mean[None,:,None])/scale[None,:,None]).astype(np.float32))
 subjects=data['subject'][train];position=data['position'][train]
 domains=sorted(set(zip(subjects,position)));d=torch.tensor([domains.index(z) for z in zip(subjects,position)])
 cfg=plan['B'];model=ActivityCNN(classes=6,bottleneck=64);opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
 order_rng=torch.Generator().manual_seed(seed);pair_rng=torch.Generator().manual_seed(seed+1000);mix_rng=np.random.default_rng(seed+2000)
 balanced=method.startswith('balanced_');base=method.removeprefix('balanced_');weights=sampler_weights(subjects,position,balanced)
 history=[];best={};radii=torch.ones(len(domains),6);start=time.perf_counter()
 epochs=1 if smoke else cfg['epochs']
 reference=int((np.isin(pam['subject'],fold['train']) & (pam['position']=='chest')).sum())
 steps=math.ceil(reference/cfg['batch_size']);draws=steps*cfg['batch_size']
 for epoch in range(1,epochs+1):
  model.eval()
  if base=='sdmix':radii=class_radii(extract(model,x,128),y,d,domains=len(domains),classes=6)
  model.train();losses=[]
  order=torch.multinomial(weights,draws,replacement=True,generator=order_rng)
  for anchors in order.split(128):
   opt.zero_grad(set_to_none=True)
   if base=='erm':loss=F.cross_entropy(model(x[anchors]),y[anchors])
   else:
    if balanced:
     partner=torch.multinomial(weights,len(anchors),replacement=True,generator=pair_rng)
     invalid=d[partner]==d[anchors]
     while invalid.any():
      partner[invalid]=torch.multinomial(weights,int(invalid.sum()),replacement=True,generator=pair_rng)
      invalid=d[partner]==d[anchors]
    else:partner=pair_indices(y,d,anchors,generator=pair_rng)
    lam=float(mix_rng.beta(cfg['alpha'],cfg['alpha']))
    loss,_=mixed_loss(model,x,y,d,partner,anchors=anchors,lam=lam,radii=radii,method='sdmix',gamma=cfg['gamma'],top_k=cfg['top_k'])
   if not torch.isfinite(loss):raise FloatingPointError('Nonfinite position loss')
   loss.backward()
   if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in model.parameters()):raise FloatingPointError('Nonfinite position gradient')
   opt.step();losses.append(float(loss.detach()))
  model.eval();pred=predict(model,xv,128)
  metrics={loc:score(data['y'][valid][data['position'][valid]==loc],pred[data['position'][valid]==loc],settings()['labels']) for loc in source}
  pooled=score(data['y'][valid],pred,settings()['labels'])
  values={'pooled':pooled['macro_f1'],'worst_source_location':min(v['macro_f1'] for v in metrics.values())}
  history.append({'epoch':epoch,'mean_loss':float(np.mean(losses)),'validation_by_location':metrics,'validation_pooled':pooled,'selection_values':values})
  for selection,value in values.items():
   if selection not in best or value>best[selection]['value']:
    best[selection]={'epoch':epoch,'value':value}
    torch.save({'model':model.state_dict(),'mean':mean.tolist(),'scale':scale.tolist(),'epoch':epoch,'selection':selection},output/(selection+'.pt'))
  write(output/'history.json',history)
  print('POSITION',target,fold_id,method,seed,epoch,values,flush=True)
 # Materialize only after both checkpoint choices are fixed.
 xo=torch.from_numpy(((data['X'][outer]-mean[None,:,None])/scale[None,:,None]).astype(np.float32));evaluations={}
 for selection in best:
  model.load_state_dict(torch.load(output/(selection+'.pt'),weights_only=True)['model']);model.eval();pred=predict(model,xo,128)
  evaluations[selection]={'metrics':score(data['y'][outer],pred,settings()['labels']),
       'by_subject':{str(u):score(data['y'][outer][data['subject'][outer]==u],pred[data['subject'][outer]==u],settings()['labels']) for u in outer_users},
       'checkpoint_sha256':sha(output/(selection+'.pt'))}
 result={'status':'PASS','track':'S2','target_position':target,'source_positions':source,'method':method,'fold':fold,'seed':seed,'smoke':smoke,'best':best,'outer':evaluations,
       'provenance':proof,'positions_config_sha256':sha('configs/performance_recovery/positions.v1.json'),'data_sha256':{k:arrays_sha(v) for k,v in data.items()},
       'normalization':{'mean':mean.tolist(),'scale':scale.tolist(),'fit_subjects':train_users,'fit_positions':source},
       'budget':{'epochs':epochs,'steps_per_epoch':steps,'draws_per_epoch':draws,'reference_chest_windows':reference,'train_windows':len(train),'validation_windows':len(valid),'outer_windows':len(outer)},
       'resource':{'seconds':time.perf_counter()-start,'parameters':sum(v.numel() for v in model.parameters()),'threads':2}}
 write(output/'result.json',result);return result


if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('position');a.add_argument('fold',type=int);a.add_argument('method');a.add_argument('seed',type=int);a.add_argument('--output',type=Path,required=True);a.add_argument('--smoke',action='store_true');v=a.parse_args()
 try:run(v.position,v.fold,v.method,v.seed,v.output,v.smoke)
 except Exception as e:write(v.output/'failure.json',{'status':'FAILED','error':repr(e)});raise
