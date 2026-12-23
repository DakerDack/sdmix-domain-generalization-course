"""Strict source-only checkpoint diagnostics for DSADS, Replay V7."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src import replay_v6 as v
from scripts.score_replay_v6 import lines, write_lines

out = Path("artifacts/replay_v7")
work = Path(".tools/replay_v7")
cfg = v.read(Path("configs/replay_v7.json"))
floor = v.t.v.c["guard"]


def records():
    old = lines(v.t.public/"training.jsonl")
    data = [dict(r,method="bn") for r in old]+lines(v.out/"B_training.jsonl")
    assert cfg["sites"]==v.sites==[1,2,3] and cfg["seeds"]==v.seeds==[7,17,27]
    assert v.t.c["reserved"]==[0,4] and cfg["track"]=="B" and cfg["scope"]=="development"
    assert [(r["method"],r["hold"],r["seed"]) for r in data]==[
        (m,h,s) for m in v.groups for h in v.sites for s in v.seeds]
    for r in data:
        assert r["sites"]==[i for i in v.sites if i!=r["hold"]] and r["updates"]==8016
    return data


def key(r):
    return "{method}_{hold}_{seed}".format(**r)


def weights(r):
    h,s = r["hold"],r["seed"]
    folder = v.t.work/"runs"/f"{h}_{s}" if r["method"]=="bn" else v.work/"runs/B"/key(r)
    p = folder/"best.pt"
    assert v.sha(p)==r["checkpoint"]
    state = torch.load(p,weights_only=True)
    assert state["step"]==r["step"]
    return state["weights"]


def load(r):
    net = v.model(r["method"],v.t.args_for(r["seed"]))
    net.load_state_dict(weights(r))
    return net.eval()


def distribution(a):
    z = a.flatten(1)
    return dict(mean=z.mean().item(),sd=z.std(unbiased=False).item(),
                min=z.min().item(),max=z.max().item(),
                positive=(z>0).float().mean().item(),zero=int((z==0).all(1).sum()))


def geometry(a,y):
    z = a.flatten(1).double()
    centers = torch.stack([z[y==k].mean(0) for k in range(19)])
    d = torch.linalg.vector_norm(z-centers[y],dim=1)
    pair = torch.cdist(centers,centers)
    i,j = torch.triu_indices(19,19,1)
    return dict(center_dist=pair[i,j].tolist(),
                variance=[d[y==k].square().mean().item() for k in range(19)],
                mean_radius=[d[y==k].mean().item() for k in range(19)])


def forward(net,x):
    vals = {"input":x}
    for i,block in enumerate([net.featurizer.conv1,net.featurizer.conv2],1):
        vals[f"conv{i}"] = block[0](x)
        vals[f"pre{i}"] = block[1](vals[f"conv{i}"])
        vals[f"post{i}"] = block[2](vals[f"pre{i}"])
        x = block[3](vals[f"post{i}"])
    vals["linear"] = net.bottleneck.bottleneck(x.flatten(1))
    vals["embedding"] = net.bottleneck.bn(vals["linear"])
    return vals


def local(net,a,y):
    # Source training records only. Hold the second normalized tensor fixed.
    mask = (a<=0).flatten(1).all(1)
    if not mask.any():
        return None
    block = net.featurizer.conv2
    result = dict(n=int(mask.sum()),static=int((y[mask]<4).sum()))
    with torch.enable_grad():
        u = a[mask].detach().requires_grad_()
        for name,z in [("original",u.relu()),("identity",u),
                       ("no_shift",(u-block[1].bias.detach()[None,:,None,None]).relu())]:
            f = net.bottleneck(block[3](z).flatten(1))
            loss = F.cross_entropy(net.classifier(f),y[mask],reduction="sum")
            g = torch.autograd.grad(loss,u)[0].flatten(1).norm(dim=1)
            result[name] = dict(distinct=len(torch.unique(f.detach(),dim=0)),
                                nonzero_grad=int((g>0).sum()),mean_grad=g.mean().item(),
                                positive=float((z.detach()>0).float().mean()))
    return result


@torch.no_grad()
def inspect(r):
    net = load(r)
    result = dict(job=key(r),step=r["step"],checkpoint=r["checkpoint"],sites=[])
    result["affine"] = [dict(scale=b.weight.tolist(),shift=b.bias.tolist()) for b in
                        (net.featurizer.conv1[1],net.featurizer.conv2[1],net.bottleneck.bn)]
    for site in v.sites:
        for split in (["train","validate"] if site!=r["hold"] else ["validate"]):
            x,y = v.t.source(site,split)
            chunks = [forward(net,a) for a in x.split(64)]
            vals = {k:torch.cat([a[k] for a in chunks]) for k in chunks[0]}
            pred = torch.cat([net.classifier(a["embedding"]).argmax(1) for a in chunks])
            item = dict(site=site,split=split,n=len(y),cm=v.b.cm(y,pred),
                        layers={k:distribution(z) for k,z in vals.items()},
                        geometry={k:geometry(vals[k],y) for k in
                                  ("input","pre1","post1","pre2","post2","embedding")})
            for i in (1,2):
                zero = vals[f"post{i}"].flatten(1).eq(0).all(1)
                item[f"dead{i}"] = torch.bincount(y[zero],minlength=19).tolist()
            if split=="train":
                item["local"] = local(net,vals["pre2"],y)
            result["sites"].append(item)
    return result


if __name__=="__main__":
    v.setup()
    out.mkdir(parents=True,exist_ok=True)
    work.mkdir(parents=True,exist_ok=True)
    rows = []
    for r,ref in zip(records(),lines(v.out/"B_scores.jsonl"),strict=True):
        q = inspect(r)
        assert q["checkpoint"]==ref["checkpoint"]
        assert next(d["cm"] for d in q["sites"] if d["site"]==r["hold"])==ref["cm"]
        print(key(r),[d["layers"]["post2"]["zero"] for d in q["sites"]],flush=True)
        rows.append(q)
    write_lines(out/"fixed.jsonl",rows)
