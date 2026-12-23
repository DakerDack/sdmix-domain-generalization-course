"""Run the pre-registered source-only GILE port on the local GPU."""
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

sys.path.insert(0,str(Path.cwd()))
from src.course_gile import c,cfg,config,model,setup,step,torch,work


def fingerprint(name):
    files = [Path(__file__),Path("src/course_gile.py"),config,c.v.work/name/"index.json"]
    if c.v1.sha(files[-1])!=c.jobs(name)[0]["manifest"]:
        raise ValueError("Changed cache")
    return {p.name:c.v1.sha(p) for p in files}


def reshape(x):
    return x.contiguous().view(len(x),x.shape[-1],x.shape[1])


@torch.no_grad()
def confusion(net,x,y,k):
    net.eval()
    pred = torch.cat([net.classifier(a.to("cuda"))[1].argmax(1).cpu() for a in x.split(64)])
    return torch.bincount(y*k+pred,minlength=k*k).reshape(k,k)


def fit(name,hold,seed,dest):
    start = time.time()
    torch.manual_seed(seed)
    ids = [i for i in range(4) if i!=hold]
    src = [c.v.load(name,i,0) for i in ids]
    mu,sd = c.v.stats([a for a,_ in src])
    train = [(reshape((x-mu)/sd),y,1./y.bincount()[y].double(),i) for (x,y),i in zip(src,ids)]
    valid = [(reshape((x-mu)/sd),y) for x,y in (c.v.load(name,i,1) for i in ids)]
    net,args = model(name)
    opts = [torch.optim.Adam(net.parameters(),lr=v) for v in cfg["lr"]]
    trace = []
    batch = cfg["batch"]
    checkpoint = dest/"best.pt"
    best = -1
    count = 0
    for epoch in range(1,cfg["epochs"]+1):
        net.train()
        losses = []
        for x,y,w,i in train:
            indices = torch.multinomial(w,len(y),replacement=True)
            for ids_batch in indices[:len(y)//batch*batch].split(batch):
                d = torch.full((batch,),i,device="cuda")
                losses.append(torch.stack(step(net,args,opts,x[ids_batch].cuda(),y[ids_batch].cuda(),d)))
                count += 1
        cms = [confusion(net,x,y,args.n_class) for x,y in valid]
        accuracy = [float(cm.trace())/int(cm.sum()) for cm in cms]
        value = sum(accuracy)/len(accuracy)
        t = [epoch,count,*torch.stack(losses).mean(0).tolist(),value,accuracy]
        trace.append(t)
        with (dest/"history.jsonl").open("a") as f:
            print(json.dumps(t,allow_nan=False),file=f)
        if value>best:
            best,chosen = value,epoch
            torch.save(dict(weights=net.state_dict(),mu=mu,sigma=sd,epoch=epoch),checkpoint)
    row = dict(name=name,hold=hold,seed=seed,trace=trace,chosen=chosen,updates=count,
               checkpoint=c.v1.sha(checkpoint),seconds=time.time()-start,
               parameters=sum(p.numel() for p in net.parameters()))
    c.put(dest/"record.json",row)
    print(name,hold,seed,count,round(row["seconds"],1),flush=True)


def run(name):
    if name not in cfg["datasets"]:
        raise ValueError(name)
    base = work/name
    base.mkdir(parents=True,exist_ok=True)
    stamp = base/"origin.json"
    if not stamp.exists():
        c.put(stamp,dict(hashes=fingerprint(name),torch=torch.__version__,gpu=torch.cuda.get_device_name(),
            commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),start=time.time()))
    origin = json.loads(stamp.read_bytes())
    if origin["hashes"]!=fingerprint(name):
        raise ValueError("Changed inputs")
    prefix = "gile_"+name
    lock = c.out/(prefix+"_lock.json")
    if lock.exists():
        raise FileExistsError(lock)
    rows = []
    for seed in cfg["seeds"]:
        for hold in range(4):
            dest = base/f"{hold}-{seed}"
            if not (dest/"record.json").exists():
                dest.mkdir()
                try:
                    fit(name,hold,seed,dest)
                except Exception:
                    (dest/"failure.txt").write_text(traceback.format_exc())
                    raise
            row = json.loads((dest/"record.json").read_bytes())
            if (row["checkpoint"]!=c.v1.sha(dest/"best.pt") or len(row["trace"])!=cfg["epochs"] or
                row["chosen"]!=max(row["trace"],key=lambda a:a[4])[0] or
                (row["name"],row["hold"],row["seed"])!=(name,hold,seed)):
                raise ValueError("Invalid record")
            rows.append(row)
    if origin["hashes"]!=fingerprint(name):
        raise ValueError("Changed before lock")
    log = c.out/(prefix+"_training.jsonl")
    with log.open("x",newline="\n") as f:
        for r in rows:
            print(json.dumps(r,allow_nan=False),file=f)
    c.put(lock,dict(origin=origin,sha256=c.v1.sha(log),end=time.time()))
    print("LOCKED",prefix,flush=True)


if __name__=="__main__":
    setup()
    for name in sys.argv[1:]:
        run(name)
