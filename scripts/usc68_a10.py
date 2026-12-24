"""One-GPU GILE restart, run from SDMixUSC68 with the system CUDA Python."""
import os
import sys
import platform
import shutil
import traceback
import numpy as np
import hashlib
import json
import time
from types import SimpleNamespace
from pathlib import Path
import zipfile

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch import nn

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()

archive=Path('.tools/final9/gile2.zip')
cfg=json.loads(Path('configs/course_gile.json').read_bytes())
plan=Path('artifacts/usc68/plan.json')
sig=sha(Path("SHA256SUMS"))
if sig!="c96d93dbce1ba241e7e1494ef179827e9a6ab27461cdaa2953130e9071d961cb":
    raise SystemExit('Wrong package')
for line in Path('SHA256SUMS').read_text().splitlines():
    h,k=line.split('  ',1)
    if not k.startswith("runtime/") and sha(Path(k))!=h:
        raise SystemExit('Wrong input '+k)
class Unpool(nn.Module):
    """Non-overlapping (1,2) windows have unique absolute indices."""
    def __init__(self,width=None):
        super().__init__()
        self.width = width

    def forward(self,x,indices,output_size=None):
        width = self.width if output_size is None else output_size[-1]
        return x.new_zeros(*x.shape[:-1],width).scatter(-1,indices,x)


def model():
    import hashlib
    channels,length,classes = (6,200,12)
    if sha(archive)!=cfg["archive"]:
        raise ValueError("Unexpected GILE archive")
    with zipfile.ZipFile(archive) as z:
        code = z.read("cross-person-HAR-main/model_GILE_shar.py")
    if hashlib.sha256(code).hexdigest()!=cfg["source"]:
        raise ValueError("Unexpected GILE module")
    # Only the pinned model definition. No upstream training or data-loading scripts.
    width = (length-3+15)//16
    s = code.decode().replace("640",str(width*64)).replace("64, 1, 10)",f"64, 1, {width})")
    scope = {}
    exec(compile(s,"model_GILE_shar.py","exec"),scope)
    args = SimpleNamespace(n_feature=channels,n_class=classes,d_AE=cfg["d_AE"],target_domain="1",
        x_dim=1152,n_domains=cfg["n_domains"],device="cuda",aux_loss_multiplier_y=cfg["aux"],
        aux_loss_multiplier_d=cfg["aux"],beta_x=cfg["beta"],beta_y=cfg["beta"],
        beta_d=cfg["beta"],weight_true=cfg["aux"],weight_false=cfg["aux"])
    net = scope["GILE"](args)
    for i in range(1,5):
        setattr(net.px,"un"+str(i),Unpool(length-3))
    return net,args


def step(net,args,opts,x,y,d,probe=False):
    for opt in opts:
        opt.zero_grad()
    loss,_ = net.loss_function(d,x,y)
    false = net.loss_function_false(args,d,x,y)
    if not torch.isfinite(loss+false):
        raise ValueError("nonfinite GILE loss")
    loss.backward()
    opts[0].step()
    if probe:
        grads = [p.grad.clone() for p in net.parameters() if p.grad is not None]
    false.backward()
    if probe:
        assert grads and all(torch.equal(g,p.grad) for g,p in zip(grads,[p for p in net.parameters() if p.grad is not None]))
    opts[1].step()
    return loss.detach(),false.detach()

cache = Path(".tools/usc68/cache")
root = Path("a10_results")
stop = Path("A10_STOP")
jobs = json.loads(plan.read_bytes())["jobs"]
gpu = [j for j in jobs if j["method"]=="GILE"]
cpu = [j for j in jobs if j["method"]!="GILE"]
script_hash = sha(Path(__file__))


def load(key,k):
    with np.load(cache/f"{key}-{k}.npz",allow_pickle=False) as z:
        return torch.from_numpy(z["x"])[:,:,None],torch.from_numpy(z["y"])


def inputs(job):
    keys = [f"t{job['table']}-{i}" for i in range(4) if i!=job["hold"]]
    if keys!=job["sources"]:
        raise ValueError("Wrong source list")
    train = [load(key,0) for key in keys]
    sd,mu = torch.std_mean(torch.cat([a for a,b in train]),dim=(0,2,3),unbiased=False,keepdim=True)
    sd = sd.clamp_min(1e-6)

    def normalize(pair):
        a,b = pair
        a = ((a-mu)/sd).contiguous()
        if job["method"]=="GILE":
            a = a.view(len(a),200,6)
        return a,b

    return [normalize(p) for p in train],[normalize(load(key,1)) for key in keys],mu,sd


@torch.no_grad()
def predict(net,x,gile):
    net.eval()
    return torch.cat([(net.classifier(a)[1] if gile else net(a)).argmax(1)
                      for a in x.split(64 if gile else 256)])


def atomic(path,obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj,tmp)
    os.replace(tmp,path)


def save_json(path,obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)


def folder(j):
    return (root if j["method"]=="GILE" else Path("results"))/j["id"]


def verify(j):
    d = folder(j)
    if not (d/"train.json").exists():
        return False
    row = json.loads((d/"train.json").read_bytes())
    n = j["updates"]
    inc = n//100 if j["method"]=="GILE" else 100
    t = row["trace"]
    if (row["job"]!=j or row["signature"]!=sig or row["sha256"]!=sha(d/"best.pt")
        or [a[0] for a in t]!=list(range(inc,n,inc))+[n]
        or any(len(a[3])!=3 or not all(0<=b<=1 for b in a[3]) or
               not np.isfinite(a[2]).all() or not np.isfinite(a[1]) or
               abs(sum(a[3])/3-a[1])>1e-12 for a in t)
        or max(t,key=lambda a:a[1])[0]!=row["chosen"] or not (d/"progress.jsonl").is_file()
        or (j["method"]=="GILE" and row.get("gpu_script")!=script_hash)):
        raise ValueError("Invalid training result "+j["id"])
    return True


def setup():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available():
        raise RuntimeError("Use system python3 on the A10, not ./python/bin/python3")


def fit(j,env,remaining):
    d = folder(j)
    d.mkdir(exist_ok=True)
    resume = d/"resume.pt"
    start = time.monotonic()
    torch.manual_seed(j["seed"])
    train,valid,mu,sd = inputs(j)
    batch = cfg["batch"]
    per = sum(len(y)//batch for x,y in train)
    if per*cfg["epochs"]!=j["updates"]:
        raise ValueError("Budget mismatch")
    domains = [i for i in range(4) if i!=j["hold"]]
    source = [(x.cuda(),y.cuda(),1./y.bincount()[y].double(),
               torch.full((batch,),i,device="cuda")) for (x,y),i in zip(train,domains)]
    valid = [(x.cuda(),y.cuda()) for x,y in valid]
    net,args = model()
    opts = [torch.optim.Adam(net.parameters(),lr=lr) for lr in cfg["lr"]]
    history,best,elapsed = [],None,0
    if resume.exists():
        state = torch.load(resume,weights_only=True,map_location="cpu")
        if state["job"]!=j or state["environment"]!=env:
            raise ValueError("Resume mismatch")
        net.load_state_dict(state["net"])
        for o,s in zip(opts,state["opts"]):
            o.load_state_dict(s)
        history,best,elapsed = state["history"],state["best"],state["seconds"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        del state
    print("START",j["id"],"completed epochs",len(history),flush=True)
    for epoch in range(len(history)+1,cfg["epochs"]+1):
        net.train()
        losses = []
        for x,y,w,dom in source:
            ids = torch.multinomial(w,len(y),replacement=True)[:len(y)//batch*batch].cuda()
            for block in ids.split(batch):
                losses.append(torch.stack(step(net,args,opts,x[block],y[block],dom)))
        if len(losses)!=per:
            raise ValueError("Wrong batches")
        accuracy = [int((predict(net,x,True)==y).sum())/len(y) for x,y in valid]
        value = sum(accuracy)/len(accuracy)
        row = [epoch*per,value,torch.stack(losses).mean(0).tolist(),accuracy]
        if best is None or value>best["val"]:
            best = dict(weights={k:a.detach().cpu().clone() for k,a in net.state_dict().items()},
                        mu=mu,sigma=sd,chosen=epoch*per,val=value)
        duration = elapsed+time.monotonic()-start
        history.append([row,duration])
        atomic(resume,dict(job=j,environment=env,net=net.state_dict(),opts=[o.state_dict() for o in opts],
                           cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),
                           best=best,history=history,seconds=duration))
        with (d/"events.jsonl").open("a") as log:
            print(json.dumps([time.time(),row,duration],allow_nan=False),file=log)
        if epoch==1 or epoch%5==0:
            left = remaining-epoch*per
            print(j["id"],"epoch",epoch,"/",cfg["epochs"],"remaining batches",left,
                  "rough hours",round(duration/(epoch*per)*left/3600,2),flush=True)
        if stop.exists() and epoch<cfg["epochs"]:
            return False
    tmp = d/"progress.part"
    tmp.write_text("".join(json.dumps(v,allow_nan=False)+"\n" for v in history))
    tmp.replace(d/"progress.jsonl")
    atomic(d/"best.pt",best)
    save_json(d/"train.json",dict(job=j,signature=sig,gpu_script=script_hash,
              trace=[v[0] for v in history],chosen=best["chosen"],sha256=sha(d/"best.pt"),
              parameters=sum(p.numel() for p in net.parameters()),seconds=elapsed+time.monotonic()-start))
    return verify(j)


def export():
    if not all(verify(j) for j in jobs):
        raise ValueError("Not all 204 jobs completed")
    path = Path(f"return_usc68_A10_204_{time.time_ns()}.zip")
    tmp = path.with_suffix(".part")
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in [Path("SHA256SUMS"),plan,Path("configs/usc68.json"),Path("results/environment.json"),
                  Path("results/starts.jsonl"),root/"environment.json",root/"starts.jsonl"]:
            z.write(p)
        z.write(Path(__file__),"a10_results/usc68_a10.py")
        for j in jobs:
            for name in ("progress.jsonl","train.json","best.pt"):
                z.write(folder(j)/name,"results/"+j["id"]+"/"+name)
            if j["method"]=="GILE":
                old = Path("results")/j["id"]/"progress.jsonl"
                if old.exists():
                    z.write(old,"cpu_interrupted/"+j["id"]+"/progress.jsonl")
                z.write(folder(j)/"events.jsonl")
        for parent in [root,Path("results")]:
            for p in parent.rglob("failed-*.txt"):
                z.write(p)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or len(z.namelist())!=len(set(z.namelist())):
            raise ValueError("Archive integrity failed")
    tmp.rename(path)
    print("Verified 204 / 204",path,sha(path),flush=True)


def run(action):
    if action not in ("train","resume","check","export"):
        raise SystemExit("Use check, train, resume or export")
    if len(cpu)!=192 or len(gpu)!=12 or sum(j["updates"] for j in gpu)!=302400:
        raise ValueError("Unexpected plan")
    if not all(verify(j) for j in cpu):
        raise ValueError("Missing CPU jobs. Keep original results folder.")
    if any((Path("results")/j["id"]/"train.json").exists() for j in gpu):
        raise ValueError("Completed CPU GILE detected. Do not duplicate.")
    env_cpu = json.loads(Path("results/environment.json").read_bytes())
    if env_cpu["signature"]!=sig or env_cpu["torch"]!="2.8.0+cpu":
        raise ValueError("Wrong CPU run")
    pending = [j for j in gpu if not verify(j)]
    print("CPU 192 verified, GPU",12-len(pending),"/ 12",flush=True)
    if action=="export":
        return export()
    setup()
    env = dict(torch=str(torch.__version__),python=platform.python_version(),numpy=np.__version__,
               cuda=torch.version.cuda,device=torch.cuda.get_device_name(),signature=sig,
               script=script_hash,policy="GILE from epoch 1, CPU partial runs excluded",
               jobs=[j["id"] for j in gpu],cpu_env=sha(Path("results/environment.json")))
    print(env,flush=True)
    if "A10" not in env["device"] or env["torch"]!="2.10.0+cu128":
        raise ValueError("Expected the tested A10 system environment")
    if action=="check":
        return
    if shutil.disk_usage(".").free<3*2**30:
        raise RuntimeError("Need at least 3 GiB free")
    root.mkdir(exist_ok=True)
    meta = root/"environment.json"
    if meta.exists():
        if json.loads(meta.read_bytes())!=env:
            raise ValueError("GPU environment changed")
    else:
        save_json(meta,env)
    if stop.exists():
        if action!="resume":
            raise SystemExit("A10_STOP exists. Use resume")
        stop.rename(root/f"paused-{time.time_ns()}")
    with (root/"starts.jsonl").open("a") as f:
        print(json.dumps(dict(time=time.time(),action=action,pending=len(pending))),file=f)
    left = sum(j["updates"] for j in pending)
    for j in pending:
        if stop.exists() or not fit(j,env,left):
            print("PAUSED. Keep a10_results and use resume.",flush=True)
            return
        left -= j["updates"]
        print("DONE",j["id"],flush=True)
    export()


if __name__=="__main__":
    import fcntl
    with Path(".usc68.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run(sys.argv[1] if len(sys.argv)==2 else "check")
        except Exception:
            root.mkdir(exist_ok=True)
            (root/f"failed-{time.time_ns()}.txt").write_text(traceback.format_exc())
            raise
