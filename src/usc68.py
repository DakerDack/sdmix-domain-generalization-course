"""Isolated CPU port. Study training logic follows paper_v1.fit and course_gile."""
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src import paper_v1 as v1

sys.path.insert(0,str(Path(".tools/recovery/official_cpu/sdmix").resolve()))
plan = json.loads(Path("configs/usc68.json").read_bytes())
cfg = json.loads(Path(plan["gile"]).read_bytes())
archive = Path(".tools/final9/gile2.zip")
cache = Path(".tools/usc68/cache")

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
    if v1.sha(archive)!=cfg["archive"]:
        raise ValueError("Unexpected GILE archive")
    with zipfile.ZipFile(archive) as z:
        code = z.read("cross-person-HAR-main/model_GILE_shar.py")
    if hashlib.sha256(code).hexdigest()!=cfg["source"]:
        raise ValueError("Unexpected GILE module")
    # Only the pinned model definition. No upstream training or data-loading scripts.
    width = (length-3+15)//16
    s = code.decode().replace(".cuda()",".cpu()").replace("640",str(width*64)).replace("64, 1, 10)",f"64, 1, {width})")
    scope = {}
    exec(compile(s,"model_GILE_shar.py","exec"),scope)
    args = SimpleNamespace(n_feature=channels,n_class=classes,d_AE=cfg["d_AE"],target_domain="1",
        x_dim=1152,n_domains=cfg["n_domains"],device="cpu",aux_loss_multiplier_y=cfg["aux"],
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



def network(length,classes):
    from network.act_network import ActNetwork,var_size
    from network.common_network import feat_bottleneck,feat_classifier
    k = plan["kernel"]
    width = ((length-k+1)//2-k+1)//2
    var_size["usc68"] = dict(in_size=6,ker_size=k,fc_size=32*width)
    body = ActNetwork("usc68")
    return nn.Sequential(body,feat_bottleneck(body.in_features,256,"bn"),feat_classifier(classes,256))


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


def train(job,dest,signature,limit=None):
    """limit is used only by local resume tests in temporary directories."""
    from loss.margin_loss import LargeMarginLoss
    start = time.monotonic()
    seed,method = job["seed"],job["method"]
    gile = method=="GILE"
    torch.set_num_threads(2 if gile else 1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    trainset,valid,mu,sd = inputs(job)
    x,y = map(list,zip(*trainset))
    classes = 12 if job["table"]==4 else 6
    n = len(x)
    q = torch.ones(n)/n
    params = plan["params"]
    r = None
    if gile:
        net,args = model()
        parameters = list(net.parameters())
        opts = [torch.optim.Adam(parameters,lr=lr) for lr in cfg["lr"]]
        bs = cfg["batch"]
        per = sum(len(b)//bs for b in y)
        weights = [1./b.bincount()[b].double() for b in y]
        domains = [i for i in range(4) if i!=job["hold"]]
        steps = cfg["epochs"]
        check = 1
    else:
        net = network(x[0].shape[-1],classes)
        head = nn.Linear(256,n)
        parameters = list(net.parameters())+(list(head.parameters()) if method=="DANN" else [])
        opt = torch.optim.Adam(parameters,lr=v1.c["lr"],weight_decay=v1.c["wd"],betas=(.5,.9))
        opts = [opt]
        margin = LargeMarginLoss(params["gamma"],top_k=params["top"],loss_type="avg_top_k",reduce="none")
        bs = plan["batch"]
        per = 1
        steps = min(map(len,y))*plan["epochs"]//bs+1
        check = plan["check"]
    if steps*per!=job["updates"]:
        raise ValueError("Budget mismatch")
    resume = dest/"resume.pt"
    trace,best,first,elapsed,partial = [],None,0,0,None
    if resume.exists():
        s = torch.load(resume,weights_only=True)
        if s["job"]!=job or s["signature"]!=signature:
            raise ValueError("Resume mismatch")
        net.load_state_dict(s["net"])
        if method=="DANN":
            head.load_state_dict(s["head"])
        for o,state in zip(opts,s["opts"]):
            o.load_state_dict(state)
        q,r = s["q"],s["r"]
        torch.set_rng_state(s["torch"])
        rng.bit_generator.state = s["rng"]
        trace,best,first,elapsed = s["trace"],s["best"],s["offset"],s["seconds"]
        partial = s["partial"]
        del s
    def save(offset,progress=None):
        atomic(resume,dict(job=job,signature=signature,net=net.state_dict(),opts=[o.state_dict() for o in opts],
              head=head.state_dict() if method=="DANN" else None,q=q,r=r,torch=torch.get_rng_state(),
              rng=rng.bit_generator.state,trace=trace,best=best,offset=offset,partial=progress,
              seconds=elapsed+time.monotonic()-start))
    for index in range(first,steps):
        net.train()
        if gile:
            losses = [] if partial is None else partial["losses"]
            for pos,(a,b,w,i) in enumerate(zip(x,y,weights,domains)):
                if partial is not None and pos<partial["pos"]:
                    continue
                ids = torch.multinomial(w,len(b),replacement=True) if partial is None else partial["ids"]
                begin = 0 if partial is None else partial["begin"]
                partial = None
                for start_idx in range(begin,len(b)//bs*bs,bs):
                    block = ids[start_idx:start_idx+bs]
                    losses.append(torch.stack(step(net,args,opts,a[block],b[block],torch.full((bs,),i))))
                    if Path("STOP").exists() or limit==-(index*per+len(losses)):
                        save(index,dict(losses=losses,pos=pos,ids=ids,begin=start_idx+bs))
                        return None
            if len(losses)!=per:
                raise ValueError("Incomplete epoch")
            loss = torch.stack(losses).mean(0).tolist()
        else:
            if method=="SDMix" and index%check==0:
                r = v1.radii(net,x,y,params["radius"],classes)
            ids = [rng.integers(len(v),size=bs) for v in x]
            a = torch.stack([v[i] for v,i in zip(x,ids)])
            b = torch.stack([v[i] for v,i in zip(y,ids)])
            opt.zero_grad()
            if method in ("SDMix","Mixup"):
                order = torch.randperm(n)
                partner = torch.empty_like(order)
                partner[order] = order.roll(1)
                lam = torch.tensor(rng.beta(params["alpha"],params["alpha"],n),dtype=torch.float32)[:,None]
                z = net[:2]((a[partner]+lam[:,:,None,None,None]*(a-a[partner])).flatten(0,1))
                logits = net[2](z)
                w = lam
                if method!="Mixup":
                    rad = r.gather(1,b)
                    w = lam*rad/(lam*rad+(1-lam)*rad[partner])
                def loss(t):
                    return (margin(logits,t.flatten(),[z]) if method=="SDMix" else
                            F.cross_entropy(logits,t.flatten(),reduction="none")).reshape(n,bs)
                obj = (w*loss(b)+(1-w)*loss(b[partner])).mean()
            else:
                z = net[:2](a.flatten(0,1))
                logits = net[2](z)
                if method=="RSC":
                    grad, = torch.autograd.grad(logits.gather(1,b.reshape(-1,1)).sum(),z,retain_graph=True)
                    muted = net[2](z*(grad<grad.quantile(2/3,dim=1,keepdim=True)))
                    drop = (logits.softmax(-1)-muted.softmax(-1)).gather(1,b.reshape(-1,1)).detach()
                    logits = torch.where(drop>=drop.quantile(2/3),muted,logits)
                costs = F.cross_entropy(logits,b.flatten(),reduction="none").reshape(n,bs).mean(1)
                obj = costs.mean()
                if method=="CORAL":
                    features = z.reshape(n,bs,-1)
                    mean = features.mean(1,keepdim=True)
                    cen = features-mean
                    cov = cen.transpose(1,2)@cen/(bs-1)
                    obj = obj+mean.var(0).mean()+cov.var(0).mean()
                if method=="GroupDRO":
                    q = (q.log()+.01*costs.detach()).softmax(0)
                    obj = q@costs
                if method=="DANN":
                    obj = obj+F.cross_entropy(head(2*z.detach()-z),torch.arange(n).repeat_interleave(bs))
            if not torch.isfinite(obj):
                raise ValueError("nonfinite loss")
            if method=="ANDMask":
                grads = [torch.autograd.grad(v,parameters,retain_graph=True) for v in costs]
                for param,g in zip(parameters,zip(*grads)):
                    g = torch.stack(g)
                    param.grad = g.mean(0)*(g.sign().mean(0).abs()>=.5)
            else:
                obj.backward()
            opt.step()
            loss = [obj.item()]
        at = index+1
        if at%check and at!=steps:
            continue
        accuracy = [int((predict(net,a,gile)==b).sum())/len(b) for a,b in valid]
        val = float(np.mean(accuracy))
        trace.append([at*per,val,loss,accuracy])
        duration = elapsed+time.monotonic()-start
        with (dest/"progress.jsonl").open("a",encoding="utf8") as f:
            print(json.dumps([trace[-1],duration],allow_nan=False),file=f)
        if best is None or val>best["val"]:
            best = dict(weights={k:a.clone() for k,a in net.state_dict().items()},
                        mu=mu,sigma=sd,chosen=at*per,val=val)
        if at==steps:
            break
        pause = Path("STOP").exists() or (limit and at>=limit)
        if pause or at%(1 if gile else 2000)==0:
            save(at)
            if pause:
                return None
    path = dest/"best.pt"
    atomic(path,best)
    return dict(job=job,signature=signature,trace=trace,chosen=best["chosen"],sha256=v1.sha(path),
                parameters=sum(a.numel() for a in parameters),seconds=elapsed+time.monotonic()-start)
