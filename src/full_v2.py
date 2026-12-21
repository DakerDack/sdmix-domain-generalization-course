"""Full epoch SDMix controls. Run from the project root in a fresh process."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from src import paper_v1 as v1
from src.performance_recovery.common import config, write

plan_path = Path("configs/paper_full_v2.json")
plan = json.loads(plan_path.read_text())
work = Path(".tools/paper_full")
cpu = Path(".tools/recovery/official_cpu/sdmix")
sys.path.insert(0,str(cpu.resolve()))


def schedule(sizes):
    smallest = min(sizes)
    if smallest < plan["batch"]:
        raise ValueError("Source domain too small")
    return smallest//plan["batch"], smallest*plan["epochs"]//plan["batch"]+1


def prepare():
    from src.performance_recovery.author import cpu_snapshot
    _,record,changes = cpu_snapshot()
    assert record["commit"]==config()["A"]["implementation_commit"]
    write(work/"source.json",changes)


def check():
    for row in json.loads((work/"source.json").read_text()):
        assert v1.sha(cpu/Path(row["path"]).relative_to("sdmix"))==row["cpu_sha256"]
    assert v1.sha(Path(plan["input_plan"]))==json.loads(
        Path("artifacts/paper_v1/person.json").read_text())["meta"]["config"]


def make_cache(name):
    # Use the same grouped data as v1; store each domain separately to bound RAM.
    base = work/name
    base.mkdir()
    inputs = {}
    if name=="pam":
        inputs = json.loads(Path("artifacts/paper_v1/pam.json").read_text())["meta"]["inputs"]
        for f,h in inputs.items():
            assert v1.sha(Path("data/raw/pamap2/extracted/PAMAP2_Dataset/Protocol")/f)==h
    elif name=="shar":
        inputs = {name:v1.c[name]}
    else:
        inputs = {k:v1.c[k] for k in ("dsads_x","dsads_y")}
    records = []
    for i,parts in enumerate(v1.domains(name)):
        for k,(a,b) in enumerate(parts):
            file = base/f"{i}_{k}.npz"
            np.savez(file,x=np.ascontiguousarray(a,dtype=np.float32),y=b.astype(np.int64))
            records.append(dict(file=file.name,sha256=v1.sha(file),shape=list(a.shape),
                                counts=np.bincount(b).tolist()))
    write(base/"index.json",dict(inputs=inputs,records=records))


def load(name,domain,k):
    base=work/name
    p=base/f"{domain}_{k}.npz"
    info=json.loads((base/"index.json").read_text())["records"][domain*3+k]
    if info["file"]!=p.name or v1.sha(p)!=info["sha256"]:
        raise ValueError("Changed input")
    with np.load(p) as data:
        return torch.from_numpy(data["x"])[:,:,None],torch.from_numpy(data["y"])


def stats(xs):
    sd,mu=torch.std_mean(torch.cat(xs),dim=(0,2,3),keepdim=True,unbiased=False)
    return mu,sd.clamp_min(1e-6)


def author_sources(hold,recipe,args):
    from datautil.getdataloader import get_act_dataloader
    for k in ("dsads_x","dsads_y"):
        assert v1.sha(Path(args.data_dir)/"dsads"/(k+".npy"))==v1.c[k]
    loaders,tr,ev,ins,_,labels,_,_=get_act_dataloader(args)
    src=[s for s,_ in ins]
    assert len(src)==3 and all(len(s)==1824 for s in src)
    val=[dl.dataset for n,dl in zip(labels,ev) if n.endswith("_out") and n!=f"eval{hold}_out"]
    assert len(val)==3 and all(len(s)==456 for s in val)
    mu,sd=stats([s.x for s in src])
    if recipe=="author_raw":
        mu.zero_()
        sd.fill_(1)
    for s in src:
        s.x=(s.x-mu)/sd
    valid=[((s.x-mu)/sd,torch.as_tensor(s.labels).long()) for s in val]
    return zip(*loaders),tr,valid,mu,sd


def radius(net,src,classes):
    """Full training set max Euclidean radius, batched forward like the published loader."""
    net.eval()
    result=[]
    zeros=0
    with torch.no_grad():
        for a,y in src:
            z=torch.cat([net.network[:2](v) for v in a.split(64)])
            r=torch.zeros(classes)
            for k in range(classes):
                zz=z[y==k]
                if len(zz):
                    r[k]=(zz-zz.mean(0)).norm(dim=-1).max()
                    if r[k]==0:
                        zeros+=1
                        r[k]=1e-6
            result.append(r)
    net.train()
    net.class_r=result
    return zeros


def port_sources(name,hold):
    ids=[i for i in range(plan["datasets"][name]) if i!=hold]
    src=[load(name,i,0) for i in ids]
    mu,sd=stats([a for a,_ in src])
    src=[((a-mu)/sd,b) for a,b in src]
    valid=[((a-mu)/sd,b) for a,b in (load(name,i,1) for i in ids)]
    def stream():
        domains=[torch.full((plan["batch"],),i) for i in range(len(src))]
        while True:
            batches=[]
            for (a,b),di in zip(src,domains):
                idx=torch.randint(len(b),(plan["batch"],))
                batches.append((a[idx],b[idx],di))
            yield batches
    return stream(),src,valid,mu,sd


@torch.no_grad()
def confusion(net,x,y,n):
    net.eval()
    pred=torch.cat([net.predict(v).argmax(1) for v in x.split(64)])
    net.train()
    return torch.bincount(y*n+pred,minlength=n*n).reshape(n,n).numpy()


def train(name,hold,recipe,seed,out,smoke):
    from alg.algs.SDMix import SDMix
    from alg.opt import get_optimizer
    from network.act_network import var_size
    from utils.util import get_args,set_random_seed
    old=sys.argv
    sys.argv=["train.py"]
    args=get_args()
    sys.argv=old
    person=name=="person"
    args.dataset=name
    args.num_classes={"shar":17,"pam":12}.get(name,19)
    args.seed,args.seed1,args.N_WORKERS=0,seed,0
    args.test_envs=[hold]
    args.data_dir=".tools/course_sprint/"
    args.act_people={name:config()["A"]["groups"]}
    args.algorithm="SDMix"
    args.mixupregtype="ld-margin"
    task=config()["A"]["task_parameters"][hold] if person else plan["ported"]
    args.mixupalpha=task["alpha"]
    args.mixup_ld_margin=task["gamma"]
    for k in ("top_k","disttype","normstyle"):
        setattr(args,k,task[k])
    assert (args.max_epoch,args.batch_size,args.checkpoint_freq)==(150,32,100)
    assert (args.lr,args.weight_decay,args.beta1)==(.01,.0005,.5)
    set_random_seed(seed)
    if person:
        args.dataset="dsads"
        args.act_people={"dsads":config()["A"]["groups"]}
        it,src,val,mu,sd=author_sources(hold,recipe,args)
        sizes=[len(d.dataset) for d in src]
    else:
        it,src,val,mu,sd=port_sources(name,hold)
        sizes=[len(b) for _,b in src]
        channels,t=src[0][0].shape[1::2]
        var_size[name]=dict(in_size=channels,ker_size=9,fc_size=32*((((t-8)//2)-8)//2))
    period,total=schedule(sizes)
    if smoke:
        total=2
    net=SDMix(args)
    opt=get_optimizer(net,args)
    best=-1
    logs=[]
    zeros=0
    losses=[]
    start=time.monotonic()
    for step in range(total):
        mb=next(it)
        if step%period==0:
            if person:
                net.update_r(src,args.num_classes)
            else:
                zeros+=radius(net,src,args.num_classes)
        loss=net.update(mb,opt,None)["class"]
        if not np.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        losses.append(loss)
        if step%args.checkpoint_freq==0 or step==total-1:
            vals=[v1.metric(confusion(net,a,b,args.num_classes))["acc"] for a,b in val]
            score=float(np.mean(vals))
            logs.append([step,float(np.mean(losses)),score,vals])
            losses=[]
            if score>best:
                best=score
                torch.save(dict(weights=net.state_dict(),mu=mu,sigma=sd,step=step),out/"best.pt")
            if step%1000==0 or step==total-1:
                write(out/"progress.json",logs)
                print(name,hold,seed,recipe,step,total,round(time.monotonic()-start,2),flush=True)
    ck=torch.load(out/"best.pt",weights_only=True)
    net.load_state_dict(ck["weights"])
    if smoke:
        a,b=val[0]
    else:
        a,b=load(name,hold,2)
        a=(a-mu)/sd
    cm=confusion(net,a,b,args.num_classes)
    return dict(trace=logs,chosen=ck["step"],updates=total,train_sizes=sizes,
                valid_sizes=[len(b) for a,b in val],params=task,zero_radius_updates=zeros,
                radius_period=period,seconds=time.monotonic()-start,confusion=cm.tolist(),
                parameters=sum(p.numel() for p in net.parameters()),**v1.metric(cm))


def budget(hold,seed,out,smoke):
    # Keep v1 code, source statistics, RNG and validation cadence unchanged.
    from copy import copy
    old=v1.c
    v1.c=copy(old)
    v1.c["steps"]=schedule([1824])[1]
    try:
        data=list(v1.domains("person"))
        if smoke:
            data[hold][2]=data[(hold+1)%4][1]
        _,_,_,params=next(v1.jobs("person"))
        r=v1.fit(data,"person",hold,"SDMix",seed,out/"best.pt",params,smoke)
        r["updates"]=r["trace"][-1][0]
        if not smoke:
            previous=json.loads(Path("artifacts/paper_v1/person.json").read_text())
            assert previous["meta"]["code"]==v1.sha(Path(v1.__file__))
            ref=next(a for a in previous["records"] if a["target"]==hold and
                     a["method"]=="SDMix" and a["seed"]==seed)
            r["prefix_max_diff"]=float(np.abs(np.subtract(ref["trace"],r["trace"][:5])).max())
        return r
    finally:
        v1.c=old


def run(name,recipe,hold,seed,smoke=False):
    assert name in plan["datasets"] and 0<=hold<plan["datasets"][name]
    assert seed in plan["seeds"]
    assert recipe in (plan["person_recipes"] if name=="person" else ["ported"])
    out=work/("smoke" if smoke else "runs")/name/recipe/str(hold)/str(seed)
    out.mkdir(parents=True)
    try:
        torch.set_num_threads(2 if recipe=="budget_only" else 1)
        torch.use_deterministic_algorithms(True)
        meta=dict(name=name,recipe=recipe,hold=hold,seed=seed,smoke=smoke,
                  commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  config=v1.sha(plan_path),code=v1.sha(Path(__file__)),torch=str(torch.__version__),
                  python=platform.python_version(),numpy=np.__version__,threads=torch.get_num_threads(),
                  manifest=v1.sha(work/name/"index.json"))
        write(out/"origin.json",meta)
        r=budget(hold,seed,out,smoke) if recipe=="budget_only" else train(name,hold,recipe,seed,out,smoke)
        write(out/"result.json",dict(meta=meta,checkpoint=v1.sha(out/"best.pt"),result=r))
    except Exception:
        (out/"failure.txt").write_text(traceback.format_exc())
        raise


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("name",choices=plan["datasets"])
    ap.add_argument("recipe",choices=plan["person_recipes"]+["ported","cache"])
    ap.add_argument("--hold",type=int,default=0)
    ap.add_argument("--seed",type=int,default=7)
    ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.recipe=="cache":
        prepare()
        make_cache(a.name)
    else:
        check()
        run(a.name,a.recipe,a.hold,a.seed,a.smoke)
