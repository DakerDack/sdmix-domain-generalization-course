"""Paper preprocessing controls. Run from repository root."""
from itertools import product
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile

import numpy as np
from scipy.io import loadmat
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import full_v2 as old
from src.performance_recovery.common import write

cfg=Path("configs/paper_replay_v3.json")
c=json.loads(cfg.read_text())
work=Path(".tools/paper_replay_v3")
sha=old.v1.sha
grid=list(product(*c["grid"].values()))


def shuffled(n):
    order=np.random.RandomState(c["seed_split"]).permutation(n)
    return order[:n*4//5],order[n*4//5:]


def trials(labels):
    """Closest feasible allocation, never split a recorded trial."""
    tr,va=shuffled(len(labels))
    proposed=np.zeros(len(labels),bool)
    proposed[va]=True
    states={0:(0,0,())}
    for k in np.unique(labels[:,0]):
        ix=np.flatnonzero(labels[:,0]==k)
        ids=labels[ix,1]
        opts={}
        for flags in product((False,True),repeat=len(np.unique(ids))):
            if all(flags):
                continue
            mask=np.isin(ids,np.unique(ids)[list(flags)])
            n=int(mask.sum())
            choice=(abs(5*n-len(ix)),int((mask!=proposed[ix]).sum()),tuple(ix[mask]))
            if n not in opts or choice<opts[n]:
                opts[n]=choice
        result={}
        for t,(loss,edits,indices) in states.items():
            for n,(c1,c2,idx) in opts.items():
                candidate=loss+c1,edits+c2,indices+idx
                if t+n not in result or candidate<result[t+n]:
                    result[t+n]=candidate
        states=result
    n=min(states,key=lambda n:(abs(n-len(va)),states[n]))
    order=np.r_[tr,va]
    isval=np.isin(order,states[n][2])
    return order[~isval],order[isval]


def position_indices(block):
    if block not in (0,1,2):
        raise ValueError("unknown block")
    ids=np.arange(9120)
    target=(ids%60)//20==block
    tr,va=shuffled(int((~target).sum()))
    return ids[~target][tr],ids[~target][va],ids[target]


def runs(indices):
    order=np.sort(indices)
    cuts=(np.diff(order)!=1)|(order[1:]%60==0)
    return np.split(order,1+np.flatnonzero(cuts))


def windows(x,indices):
    parts=[]
    labels=[]
    for seq in runs(indices):
        values=x[seq].transpose(1,0,2).reshape(9,-1)
        a=np.lib.stride_tricks.sliding_window_view(values,125,axis=1)[:,::c["stride"]].transpose(1,0,2)
        parts.append(a)
        labels.extend([int(seq[0]//60%19)]*len(a))
    return np.concatenate(parts),np.asarray(labels)


def prepare():
    old.check()
    assert old.config()["A"]["implementation_commit"]==c["upstream"]
    folder=work/"cache"
    folder.mkdir(parents=True)
    audit={}
    def save(key,x,y):
        path=folder/(key+".npz")
        np.savez(path,x=np.ascontiguousarray(x,dtype=np.float32),y=y.astype(np.int64))
        audit[key]=dict(sha=sha(path),n=len(y),counts=np.bincount(y,minlength=17 if key.startswith("s") else 19).tolist())
    p=old.v1.work/"shar.zip"
    assert sha(p)==old.v1.c["shar"]
    with zipfile.ZipFile(p) as z:
        labels=loadmat(io.BytesIO(z.read("UniMiB-SHAR/data/acc_labels.mat")))["acc_labels"]
    for i,u in enumerate(c["shar_users"]):
        x,y=old.load("shar",i,2)
        z=labels[labels[:,1]==u][:,[0,2]].astype(int)
        assert np.array_equal(z[:,0]-1,y.numpy())
        tr,va=trials(z)
        a,b=shuffled(len(z))
        def common(p,q):
            return len(set(map(tuple,z[p]))&set(map(tuple,z[q])))
        assert common(tr,va)==0 and set(tr)|set(va)==set(range(len(z)))
        assert len(np.unique(y[tr]))==17
        audit[f"s{i}"]=dict(original_trial_overlap=common(a,b),grouped_overlap=common(tr,va),
                             reassigned=len(set(tr)^set(a)),train=tr.tolist(),valid=va.tolist())
        for k,j in enumerate([tr,va,np.arange(len(z))]):
            save(f"s{i}_{k}",x.numpy()[j,:,0],y.numpy()[j])
    x=old.v1.dsads()
    for block in [2,0,1]:
        tr,va,te=position_indices(block)
        assert len(np.unique(np.r_[tr,va,te]))==9120
        audit[f"p{block}"]=dict(original_train_synchronous=7296,original_valid_synchronous=1824,
                                 train=tr.tolist(),valid=va.tolist(),test=te.tolist())
        for i in range(5):
            z=x[:,:,:,i].reshape(9120,9,125)
            for k,j in enumerate([tr,va,te]):
                save(f"p{block}_{i}_{k}",z[j],j//60%19)
            if block==2:
                save(f"p{block}_{i}_half",*windows(z,tr))
    write(work/"inputs.json",audit)


def fetch(name,arm,block,i,k):
    if k==0 and arm=="half":
        k="half"
    key=f"s{i}_{k}" if name=="shar" else f"p{block}_{i}_{k}"
    path=work/"cache"/(key+".npz")
    info=json.loads((work/"inputs.json").read_text())[key]
    if sha(path)!=info["sha"]:
        raise ValueError("Input hash changed")
    with np.load(path) as data:
        return torch.from_numpy(data["x"])[:,:,None],torch.from_numpy(data["y"])


def jobs():
    for idx in range(len(grid)):
        for h in range(4):
            yield ("shar","grid",idx,h,c["seed_search"])
    for seed in c["seeds"]:
        for h in range(4):
            for arm in c["shar_arms"]:
                yield ("shar",arm,0,h,seed)
        for block in (2,0,1):
            for h in range(5):
                for arm,blocks in c["position_arms"].items():
                    if block in blocks:
                        yield ("position",arm,block,h,seed)


def key(job):
    return "_".join(map(str,job))


def result(job):
    return json.loads((work/"runs"/key(job)/"result.json").read_text())


def choose(hold):
    rows=[result(("shar","grid",i,hold,c["seed_search"])) for i in range(len(grid))]
    assert all("confusion" not in r and r["meta"]["job"]==["shar","grid",i,hold,c["seed_search"]]
               for i,r in enumerate(rows))
    return max(range(len(grid)),key=lambda i:rows[i]["validation"])


def train(job,out,smoke):
    from alg.algs.SDMix import SDMix
    from alg.opt import get_optimizer
    from datautil.mydataloader import InfiniteDataLoader
    from network.act_network import var_size
    from utils.util import get_args,set_random_seed
    name,arm,block,hold,seed=job
    shar=name=="shar"
    argv=sys.argv
    sys.argv=["train.py"]
    args=get_args()
    sys.argv=argv
    args.dataset=name
    args.test_envs=[hold]
    args.seed,args.seed1,args.N_WORKERS=c["seed_split"],seed,0
    args.num_classes=17 if shar else 19
    args.domain_num=4 if shar else 5
    args.algorithm="SDMix"
    args.mixupregtype="ld-margin"
    choice=block if arm=="grid" else choose(hold) if arm=="search" else None
    params=c["default"] if choice is None else grid[choice]
    args.mixupalpha,args.top_k,args.mixup_ld_margin=params
    assert (args.normstyle,args.disttype)==("avg","2-norm")
    if arm=="max":
        args.normstyle="max"
    assert (args.max_epoch,args.batch_size,args.checkpoint_freq)==(c["epochs"],c["batch"],c["check"])
    assert (args.lr,args.beta1,args.weight_decay,args.r_update_feq)==(.01,.5,.0005,1)
    set_random_seed(seed)
    ids=[i for i in range(args.domain_num) if i!=hold]
    data=[fetch(name,arm,block,i,0) for i in ids]
    if arm=="scale":
        mu,sd=old.stats([a for a,b in data])
    else:
        mu,sd=torch.tensor(0.),torch.tensor(1.)
    valid=[((a-mu)/sd,b) for a,b in (fetch(name,arm,block,i,1) for i in ids)]
    ds=[TensorDataset((a-mu)/sd,b,torch.full_like(b,j)) for j,(a,b) in enumerate(data)]
    sizes=[len(d) for d in ds]
    del data
    loaders=[]
    for d in ds:
        y=d.tensors[1]
        weights=(1/torch.bincount(y).double()[y]).tolist() if arm=="balanced" else None
        loaders.append(InfiniteDataLoader(d,weights,args.batch_size,0))
    whole=[DataLoader(d,batch_size=64,shuffle=False) for d in ds]
    batches=zip(*loaders)
    channels,t=ds[0].tensors[0].shape[1::2]
    var_size[name]=dict(in_size=channels,ker_size=9,fc_size=32*((((t-8)//2)-8)//2))
    period,total=old.schedule(sizes)
    assert total==int(args.max_epoch*min(sizes)/args.batch_size)+1
    if smoke:
        total=2
    net=SDMix(args)
    opt=get_optimizer(net,args)
    logs=[]
    losses=[]
    zeros=0
    start=time.monotonic()
    best=-1
    for step in range(total):
        mb=next(batches)
        if step%period==0:
            net.update_r(whole,args.num_classes)
            for rr in net.class_r:
                for j,r in enumerate(rr):
                    if float(r)<c["guard"]:
                        zeros+=1
                        rr[j]=c["guard"]
        loss=net.update(mb,opt,None)["class"]
        if not np.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        losses.append(loss)
        if step%args.checkpoint_freq==0 or step==total-1:
            vals=[old.v1.metric(old.confusion(net,a,b,args.num_classes))["acc"] for a,b in valid]
            score=float(np.mean(vals))
            logs.append([step,float(np.mean(losses)),score,vals])
            losses=[]
            if score>best:
                best=score
                torch.save(dict(weights=net.state_dict(),mu=mu,sigma=sd,step=step),out/"best.pt")
            if step%2000==0 or step==total-1:
                write(out/"progress.json",logs)
                print(key(job),step,total,round(time.monotonic()-start,2),flush=True)
    ck=torch.load(out/"best.pt",weights_only=True)
    row=dict(params=params,selection=choice,style=args.normstyle,updates=total,period=period,
             train=sizes,valid=[len(b) for a,b in valid],validation=best,trace=logs,chosen=ck["step"],
             guards=zeros,checkpoint=sha(out/"best.pt"),parameters=sum(p.numel() for p in net.parameters()))
    if arm!="grid" and not smoke:
        net.load_state_dict(ck["weights"])
        a,b=fetch(name,arm,block,hold,2)
        cm=old.confusion(net,(a-mu)/sd,b,args.num_classes)
        row.update(confusion=cm.tolist(),**old.v1.metric(cm))
    row["seconds"]=time.monotonic()-start
    return row


def run(job,smoke=False):
    if job not in jobs():
        raise ValueError("unregistered")
    out=work/("smoke" if smoke else "runs")/key(job)
    out.mkdir(parents=True)
    old.check()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta=dict(job=job,smoke=smoke,config=sha(cfg),code=sha(Path(__file__)),inputs=sha(work/"inputs.json"),
              commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              torch=str(torch.__version__),numpy=np.__version__,python=sys.version.split()[0])
    write(out/"origin.json",meta)
    try:
        write(out/"result.json",dict(meta=meta,**train(job,out,smoke)))
    except Exception:
        (out/"failure.txt").write_text(traceback.format_exc())
        raise


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    else:
        run((*sys.argv[1:3],*map(int,sys.argv[3:6])),"--smoke" in sys.argv)
