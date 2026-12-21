"""Bounded, separately versioned approximations to Tables 4/6 and Figures 8–10."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile

import numpy as np
import torch
from scipy.io import loadmat
from torch import nn
from torch.nn import functional as F

config = Path("configs/paper_v1.json")
c = json.loads(config.read_text())
work = Path(".tools/final9")
root = Path("original/robustlearn")
sys.path.insert(0, str((root/"sdmix").resolve()))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dsads():
    files = [Path(".tools/course_sprint/dsads")/f"dsads_{k}.npy" for k in "xy"]
    for p in files:
        assert sha(p) == c[p.stem]
    x,y = [np.load(p) for p in files]
    a,u,_,site = np.indices((8,19,60,5))[[1,0,2,3]]
    assert np.array_equal(y,np.stack((a,u,site),-1).reshape(-1,3))
    return x.reshape(8,19,60,5,9,125)


def pam_windows(data):
    channels = [j+i for j in (4,21,38) for i in (0,1,2,6,7,8,9,10,11)]
    x = data[:, channels]
    y = data[:,1]
    cuts = np.flatnonzero((np.diff(y)!=0)|(np.diff(data[:,0])>.015)|
                          (np.diff(data[:,0])<=0))+1
    parts = [[],[],[]]
    for rows in np.split(np.arange(len(x)), cuts):
        if y[rows[0]] not in c["pam_labels"]:
            continue
        cut = len(rows)*4//5
        for k,block in enumerate((rows[:cut],rows[cut:],rows)):
            for i in range(0,len(block)-199,100):
                seg = x[block[i:i+200]]
                if np.isfinite(seg).all():
                    parts[k].append((seg.T,c["pam_labels"].index(y[rows[0]])))
    return parts


def domains(dataset):
    if dataset=="shar":
        f = work/"shar.zip"
        assert sha(f)==c["shar"]
        with zipfile.ZipFile(f) as z:
            x,y = [loadmat(io.BytesIO(z.read("UniMiB-SHAR/data/"+n+".mat")))[n]
                   for n in ("acc_data","acc_labels")]
        for u,n in zip([1,2,3,5],[384,583,304,298]):
            mask = y[:,1]==u
            assert mask.sum()==n
            a = x[mask].reshape(n,3,151)
            b = y[mask,0].astype(int)-1
            trial = y[mask,2]
            valid = np.zeros(n,dtype=bool)
            for label in np.unique(b):
                rows = b==label
                ids = np.unique(trial[rows])
                if len(ids)>1:
                    valid |= rows & np.isin(trial,ids[-max(1,round(.2*len(ids))):])
            yield [(a[~valid],b[~valid]),(a[valid],b[valid]),(a,b)]
    elif dataset=="pam":
        folder = Path("data/raw/pamap2/extracted/PAMAP2_Dataset/Protocol")
        for users in ((101,102),(103,104),(105,106),(107,108,109)):
            chunks = [pam_windows(np.loadtxt(folder/f"subject{u}.dat",dtype=np.float64)) for u in users]
            yield [(np.stack(x),np.array(y)) for x,y in
                   (zip(*(row for group in chunks for row in group[i])) for i in range(3))]
    else:
        a = dsads()
        if dataset=="position":
            for j in range(5):
                yield [pack(a[:,:,s,j]) for s in (slice(32),slice(32,40),slice(40,60))]
        else:
            for group in np.split(a,4):
                g = group.reshape(2,19,60,45,125)
                yield [pack(g[:,:,s]) for s in (slice(48),slice(48,60),slice(None))]


def pack(x):
    return x.reshape(-1,*x.shape[-2:]),np.repeat(np.tile(np.arange(19),len(x)),x.shape[2])


def iid(split,n,seed):
    rng = np.random.default_rng(seed)
    result = []
    for _,_,(x,y) in split:
        idx = np.stack([rng.permutation(48)[:n]+i*60 for i in range(38)])
        test = np.arange(60*38).reshape(38,60)[:,48:]
        k = round(.8*n)
        result.append([(x[s.flatten()],y[s.flatten()]) for s in (idx[:,:k],idx[:,k:],test)])
    return result


def network(x,classes):
    from network.act_network import ActNetwork, var_size
    from network.common_network import feat_bottleneck, feat_classifier
    channels,t = x.shape[1],x.shape[-1]
    var_size["study"] = dict(in_size=channels,ker_size=9,fc_size=32*((((t-8)//2)-8)//2))
    body = ActNetwork("study")
    return nn.Sequential(body,feat_bottleneck(body.in_features,256,"bn"),feat_classifier(classes,256))


def consistency(logits):
    probs = logits.softmax(-1)
    return (probs*(logits.log_softmax(-1)-probs.mean(0).clamp_min(1e-12).log())).sum(-1).mean()


def metric(cm):
    tp = np.diag(cm)
    recall = tp/np.maximum(cm.sum(1),1)
    return dict(acc=float(tp.sum()/cm.sum()),ba=float(recall.mean()),
                f1=float((2*tp/np.maximum(cm.sum(0)+cm.sum(1),1)).mean()),recall=recall.tolist())


def radii(net,x,y,kind,classes):
    net.eval()
    ret = torch.ones(len(x),classes)
    with torch.no_grad():
        for d,(a,b) in enumerate(zip(x,y)):
            ids = [(b==j).nonzero().flatten()[:64] for j in range(classes)]
            zs = net[:2](a[torch.cat(ids)]).split([len(v) for v in ids])
            for j,z in enumerate(zs):
                if len(z)<2:
                    continue
                mu = z.mean(0)
                if kind=="avg-cos":
                    r = (1-F.cosine_similarity(z,mu)).mean()
                elif kind=="avg-L1":
                    r = (z-mu).abs().sum(1).mean()
                else:
                    r = (z-mu).norm(dim=1).max()
                ret[d,j] = r.clamp_min(1e-6)
    net.train()
    return ret


def fit(data,dataset,hold,method,seed,path,params,smoke=False):
    from loss.margin_loss import LargeMarginLoss
    start = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    classes = {"pam":12,"shar":17}.get(dataset,19)
    train,valid = zip(*[(s[0],s[1]) for i,s in enumerate(data) if i!=hold])
    test = [s[2] for i,s in enumerate(data) if hold==-1 or i==hold]
    raw = [torch.tensor(a,dtype=torch.float32)[:, :, None].contiguous() for a,_ in train]
    sigma,mu = torch.std_mean(torch.cat(raw),dim=(0,2,3),keepdim=True,unbiased=False)
    sigma = sigma.clamp_min(1e-6)
    x = [(a-mu)/sigma for a in raw]
    y = [torch.tensor(b,dtype=torch.long) for _,b in train]
    net = network(x[0],classes)
    n,bs = len(x),c["batch"]
    head = nn.Linear(256,n)
    parameters = list(net.parameters())+(list(head.parameters()) if method=="DANN" else [])
    opt = torch.optim.Adam(parameters,lr=c["lr"],weight_decay=c["wd"],betas=(.5,.9))
    margin = LargeMarginLoss(params["gamma"],top_k=params["top"],loss_type="avg_top_k",reduce="none")
    q = torch.ones(n)/n
    def evaluate(pair):
        a,b = pair
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net((z-mu)/sigma).argmax(1) for z in
                              torch.as_tensor(a,dtype=torch.float32)[:,:,None].contiguous().split(256)]).numpy()
        net.train()
        return np.bincount(classes*b+pred,minlength=classes**2).reshape(classes,classes)
    trace,best = [],-1
    steps = 2 if smoke else c["steps"]
    for step in range(steps):
        if method in ("Semantic","SDMix") and step%c["check"]==0:
            r = radii(net,x,y,params["radius"],classes)
        ids = [rng.integers(len(v),size=bs) for v in x]
        if method in c["extension"]:
            assert dataset=="position"
            ids = [ids[0]]*n
            if method=="unpaired":
                ids = [i//32*32+rng.integers(32,size=bs) for i in ids]
        a = torch.stack([v[i] for v,i in zip(x,ids)])
        b = torch.stack([v[i] for v,i in zip(y,ids)])
        opt.zero_grad()
        if method in ("SDMix","Mixup","Semantic"):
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
            if method in c["extension"]:
                obj = obj+consistency(logits.reshape(n,bs,-1))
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
        if (step+1)%c["check"]==0 or step+1==steps:
            val = float(np.mean([metric(evaluate(t))["acc"] for t in valid]))
            trace.append([step+1,obj.item(),val])
            if val>best:
                best = val
                torch.save(dict(weights=net.state_dict(),mu=mu,sigma=sigma,step=step+1),path)
    ck = torch.load(path,weights_only=True)
    net.load_state_dict(ck["weights"])
    cm = sum(evaluate(t) for t in test)
    return dict(dataset=dataset,target=hold,method=method,seed=seed,params=params,
                support=[sum(len(pair[1]) for pair in split) for split in (train,valid,test)],
                trace=trace,chosen=ck["step"],sha256=sha(path),seconds=time.monotonic()-start,
                parameters=sum(v.numel() for v in parameters),confusion=cm.tolist(),**metric(cm))


def jobs(mode):
    base = dict(alpha=c["alpha"],gamma=c["gamma"],top=c["top"],radius="max-L2")
    for seed in c["seeds"]:
        if mode=="iid":
            for n in (5,12,24,48):
                for m in ("DeepAll","Mixup","SDMix"):
                    yield -1,m,seed,dict(base,segments=n)
        elif mode=="scan":
            for k,values in dict(alpha=[.1,.5,1,10],top=[2,5],gamma=[10,100,100000],
                                 radius=["avg-cos","avg-L1"]).items():
                for v in values:
                    for i in range(4 if k=="radius" else 1):
                        yield i,"SDMix",seed,{**base,k:v}
        else:
            for i in range(5 if mode in ("position","extension") else 4):
                for m in c["extension" if mode=="extension" else "models"]:
                    yield i,m,seed,base


def main(mode,smoke):
    assert mode in ("position","shar","pam","person","iid","scan","extension")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for f in json.loads((root/"snapshot.json").read_text())["files"]:
        assert sha(root/f["path"])==f["sha256"]
    dest = work/(mode+("_smoke" if smoke else "_full"))
    dest.mkdir()
    inputs = {}
    if mode=="pam":
        for f in sorted(Path("data/raw/pamap2/extracted/PAMAP2_Dataset/Protocol").glob("subject*.dat")):
            inputs[f.name] = sha(f)
    origin = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),inputs=inputs,
                  torch=str(torch.__version__),numpy=np.__version__,python=sys.version,
                  config=sha(config),code=sha(Path(__file__)),smoke=smoke)
    (dest/"origin.json").write_text(json.dumps(origin))
    data = list(domains("position" if mode=="extension" else mode))
    for j,(i,m,seed,p) in enumerate(jobs(mode)):
        if smoke and (i>0 or seed!=7):
            continue
        try:
            d = iid(data,p["segments"],seed) if mode=="iid" else data
            row = fit(d,"position" if mode=="extension" else mode,i,m,seed,dest/f"{j}.pt",p,smoke)
            (dest/f"{j}.json").write_text(json.dumps(row))
            print(mode,j,i,m,seed,round(row["seconds"],2),flush=True)
        except Exception:
            (dest/f"{j}.failure").write_text(traceback.format_exc())
            raise


if __name__=="__main__":
    main(sys.argv[1],"--smoke" in sys.argv)
