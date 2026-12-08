"""Bounded seed7 first-divergence replay; no target data or score search."""
from pathlib import Path
import hashlib
import subprocess
import numpy as np
import torch
from src.data.source import load_source
from src.data.preprocess import TRAIN
from src.models.cnn import ActivityCNN
from src.algorithms.sdmix import class_radii, mixed_loss, pair_indices
from src.training.run import extract
from .common import provenance, write


def canonical(x):
    """Explicit new-branch numerical contract: float32 C layout before reductions."""
    return np.ascontiguousarray(x,dtype=np.float32)


def state_hash(model):
    h=hashlib.sha256()
    for key,v in sorted(model.state_dict().items()):h.update(key.encode());h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def main():
    proof=provenance()
    code=subprocess.check_output(['git','show','research/performance-v2:src/performance_v2/physics.py'],text=True)
    ns={};exec(compile(code,'frozen-v2-physics','exec'),ns)
    source=load_source('pamap2_to_uci_har');w=source.partition(TRAIN)
    mask=w.y!=5;raw=w.X[mask];y=torch.from_numpy(w.y[mask])
    people=w.metadata.subject_id.to_numpy()[mask];users=sorted(set(people));domain=torch.tensor([users.index(u) for u in people])
    inputs={'V2':raw,'V3':raw.copy(),'canonical':canonical(raw),'repeat':canonical(raw)}
    records={};traces={};ref=None
    for name,x in inputs.items():
        view=ns['representation'](x,'invariant')
        mean=view.mean((0,2),dtype=np.float64);scale=view.std((0,2),dtype=np.float64)
        z=((view-mean[None,:,None])/scale[None,:,None]).astype(np.float32)
        torch.manual_seed(7);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
        model=ActivityCNN(classes=5,bottleneck=64);optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0005)
        model.eval();xt=torch.from_numpy(z)
        radii=class_radii(extract(model,xt,128),y,domain,domains=len(users),classes=5)
        order=torch.randperm(len(y),generator=torch.Generator().manual_seed(7))
        pair_rng=torch.Generator().manual_seed(1007);mix_rng=np.random.default_rng(2007)
        model.train();steps=[];vectors=[]
        for anchors in list(order.split(128))[:3]:
            partner=pair_indices(y,domain,anchors,generator=pair_rng);lam=float(mix_rng.beta(.2,.2))
            optimizer.zero_grad(set_to_none=True)
            loss,_=mixed_loss(model,xt,y,domain,partner,anchors=anchors,lam=lam,radii=radii,method='sdmix',gamma=1.,top_k=2)
            loss.backward()
            gradient=torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).clone()
            optimizer.step();vectors.append(gradient)
            steps.append({'loss':float(loss.detach()),'gradient_sha256':hashlib.sha256(gradient.numpy().tobytes()).hexdigest(),'state_sha256':state_hash(model)})
        records[name]={'raw_strides':list(x.strides),'raw_C':bool(x.flags.c_contiguous),'raw_F':bool(x.flags.f_contiguous),
                       'view_sha256':hashlib.sha256(view.tobytes()).hexdigest(),'normalized_sha256':hashlib.sha256(z.tobytes()).hexdigest(),
                       'mean':mean.tolist(),'scale':scale.tolist(),'steps':steps}
        traces[name]=(view,z,vectors)
    pairs={}
    for a,b in [('V2','V3'),('V3','canonical'),('canonical','repeat')]:
        pairs[a+'_'+b]={'representation_max_abs':float(np.max(np.abs(traces[a][0]-traces[b][0]))),
                       'normalized_max_abs':float(np.max(np.abs(traces[a][1]-traces[b][1]))),
                       'gradient_max_abs':[float((x-y).abs().max()) for x,y in zip(traces[a][2],traces[b][2])]}
    if records['canonical']!=records['repeat']:raise AssertionError('Same canonical seed replay is not exact')
    write(Path('artifacts/performance_recovery/numeric_replay.json'),{'status':'PASS','provenance':proof,'paths':records,'differences':pairs,
          'scope':'three source-only updates; representation first divergence isolated; not proof of full 20-epoch score drift causality'})
    print(pairs,flush=True)


if __name__=='__main__':main()
