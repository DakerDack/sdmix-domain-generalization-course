"""Read-only BN probes and source-calibrated predictors on locked V5 weights."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from src import replay_v5 as t


def layers(net):
    return [m for m in net.modules() if isinstance(m,(nn.BatchNorm1d,nn.BatchNorm2d))]


def cm(y,pred):
    return torch.bincount(y*19+pred,minlength=361).reshape(19,19).tolist()


def metrics(matrix):
    return t.v.old.v1.metric(np.asarray(matrix))


def load(job):
    from alg.algs.SDMix import SDMix
    folder = t.work/"runs"/("%d_%d"%job)
    row = json.loads((folder/"result.json").read_text())
    assert (row["hold"],row["seed"])==job and not row["smoke"]
    assert row["checkpoint"]==t.sha(folder/"best.pt")
    assert row["freeze"]==t.sha(t.public/"freeze.json")
    state = torch.load(folder/"best.pt",weights_only=True)
    assert row["step"]==state["step"]==max(row["trace"],key=lambda x:x[2])[0]
    alg = SDMix(t.args_for(job[1]))
    alg.load_state_dict(state["weights"])
    net = alg.network.eval()
    assert len(layers(net))==3 and all(torch.isfinite(p).all() for p in net.state_dict().values())
    return row,net


@torch.no_grad()
def moments(net, x, layer):
    """Population moments of the input to one BN under the current upstream buffers."""
    sums = []
    def hook(module, inputs):
        a = inputs[0].double().transpose(0,1).flatten(1)
        sums.append((a.sum(1),a.square().sum(1),a.size(1)))
    h = layer.register_forward_pre_hook(hook)
    try:
        for chunk in x.split(64):
            net(chunk)
    finally:
        h.remove()
    one,two,n = map(sum,zip(*sums))
    mu = one/n
    return mu,(two/n-mu.square()).clamp_min(0)


@torch.no_grad()
def calibrate(net, sources):
    result = deepcopy(net).eval()
    for layer in layers(result):
        stats = [moments(result,x,layer) for x in sources]
        m = torch.stack([a for a,b in stats]).mean(0)
        var = torch.stack([b+(a-m).square() for a,b in stats]).mean(0)
        layer.running_mean.copy_(m)
        layer.running_var.copy_(var)
    return result


def predict(models,x,size=64):
    if not models or any(m.training or any(b.training or not b.track_running_stats
                                          for b in layers(m)) for m in models):
        raise ValueError("Fixed BN buffers required")
    def forward(a):
        if len(models)==1:
            return models[0](a).argmax(1)
        return sum(m(a).double().softmax(1) for m in models).argmax(1)
    return torch.cat([forward(a) for a in x.split(size)])


def displacements(net,sources):
    rows = []
    for i,layer in enumerate(layers(net)):
        means,variances = [torch.stack(z) for z in zip(*(moments(net,x,layer) for x in sources))]
        scaled = (means-layer.running_mean)/(layer.running_var+layer.eps).sqrt()
        ratio = (variances+layer.eps)/(layer.running_var+layer.eps)
        rows.append(dict(layer=i, mean_shift_rms=scaled.square().mean(1).sqrt().tolist(),
                         variance_ratio_median=ratio.median(1).values.tolist(),
                         log2_var_abs=ratio.log2().abs().mean(1).tolist(),
                         site_gap_rms=float((scaled[0]-scaled[1]).square().mean().sqrt()),
                         running_mean=layer.running_mean.tolist(), running_var=layer.running_var.tolist(),
                         means=means.tolist(), variances=variances.tolist()))
    return rows


def composition(n,size,order,ratio):
    """Pair two batches with complementary site counts; never drop a tail."""
    rng = np.random.RandomState(order)
    a,b = rng.permutation(n),n+rng.permutation(n)
    for i in range(0,n,size):
        u,w = a[i:i+size],b[i:i+size]
        k = len(u)*ratio[0]//sum(ratio)
        yield np.r_[u[:k],w[k:]]
        yield np.r_[u[k:],w[:k]]


@torch.no_grad()
def probe(net, known, unseen):
    # Independent clone. No BN updates even in train mode.
    model = deepcopy(net)
    for b in layers(model):
        b.track_running_stats = False
    x,y = [torch.cat(z) for z in zip(*known)]
    ux,uy = unseen
    n = len(uy)
    assert len(y)==2*n
    model.train()
    original = model(x[:64])
    model.eval()
    for b in layers(model):
        b.train()
    torch.testing.assert_close(model(x[:64]),original,rtol=0,atol=0)
    rows = []
    for order in t.c["probe_orders"]:
        for size in t.c["probe_sizes"]:
            for a,b in t.c["ratios"]:
                ids = list(composition(n,size,order,(a,b)))
                assert np.array_equal(np.sort(np.concatenate(ids)),np.arange(2*n))
                pred = torch.empty_like(y)
                for j in ids:
                    pred[j] = model(x[j]).argmax(1)
                rows.append(dict(order=order,size=size,ratio=f"{a}:{b}",role="known",cm=cm(y,pred)))
            ids = np.random.RandomState(order).permutation(n)
            p = torch.cat([model(a).argmax(1) for a in ux[ids].split(size)])
            rows.append(dict(order=order,size=size,ratio="1:0",role="unseen",cm=cm(uy[ids],p)))
    assert all(torch.equal(w,model.state_dict()[k]) for k,w in net.state_dict().items())
    return rows


def freeze_models(net,train):
    return dict(original=[net],pooled=[calibrate(net,train)],
                experts=[calibrate(net,[x]) for x in train])


@torch.no_grad()
def evaluate(job):
    row,net = load(job)
    sites = row["sites"]
    assert sites==[s for s in t.c["sites"] if s!=job[0]]
    train = [t.source(s,"train")[0] for s in sites]
    stats = displacements(net,train)
    predictors = freeze_models(net,train)
    folder = t.work/"runs"/("%d_%d"%job)
    path = folder/"buffers.pt"
    with path.open("xb") as f:
        torch.save({k:[[(b.running_mean,b.running_var) for b in layers(m)] for m in ms]
                    for k,ms in predictors.items()},f)
    known = [t.source(s,"validate") for s in sites]
    unseen = t.source(job[0],"validate")
    checks = probe(net,known,unseen)
    outputs = {}
    for key, models in predictors.items():
        outputs[key] = {}
        for role,(x,y) in [("known",tuple(torch.cat(z) for z in zip(*known))),("unseen",unseen)]:
            p = predict(models,x)
            assert torch.equal(p,predict(models,x.flip(0),17).flip(0))
            assert torch.equal(p[:8],predict(models,x[:8],1))
            outputs[key][role] = cm(y,p)
    return dict(job=job,checkpoint=row["checkpoint"],buffers=t.sha(path),stats=stats,probe=checks,
                fixed=outputs,mode_equal=True,batch_invariant=True)


def gate(rows):
    limits = t.c["gate_pp"]
    assert sorted(tuple(r["job"]) for r in rows)==t.jobs
    by_job = {tuple(r["job"]):r["fixed"] for r in rows}
    results = {}
    eligible = []
    for method in t.c["methods"][1:]:
        changes,collapse = [],[]
        for h in t.c["sites"]:
            original,new = [np.array([by_job[h,s][m]["unseen"] for s in t.c["seeds"]])
                            for m in ("original",method)]
            assert np.array_equal(original.sum(2),new.sum(2)) and (new.sum(2)==20).all()
            changes.append([100*(metrics(a)["f1"]-metrics(b)["f1"]) for a,b in zip(new,original)])
            old,cur = [100*np.array(metrics(g.sum(0))["recall"]) for g in (original,new)]
            collapse.extend([[h,int(k)] for k in np.flatnonzero(
                (old>=limits["collapse_from"]) & (cur<limits["collapse_to"]))])
        delta = np.asarray(changes)
        ok = bool(delta.mean()>=limits["mean_f1"] and delta.mean(1).min()>=limits["min_site"]
                  and (delta.mean(0)>0).sum()>=2 and not collapse)
        results[method] = dict(mean=float(delta.mean()),by_site=delta.mean(1).tolist(),
                               by_seed=delta.mean(0).tolist(),new_collapse=collapse,passed=ok)
        if ok:
            eligible.append(method)
    return dict(results=results,winner=max(eligible,key=lambda k:results[k]["mean"],default=None))


if __name__=="__main__":
    t.setup()
    if sys.argv[1]=="lock":
        logs = []
        for job in t.jobs:
            row,_ = load(job)
            row["stdout"] = (t.work/("%d_%d.log"%job)).read_text().splitlines()
            logs.append(row)
        with (t.public/"training.jsonl").open("x",newline="\n") as f:
            for row in logs:
                print(json.dumps(row,separators=(",",":")),file=f)
        t.write(t.public/"locked.json",dict(training=t.sha(t.public/"training.jsonl"),
                                          code=t.sha(Path(__file__)),freeze=t.sha(t.public/"freeze.json")))
    elif sys.argv[1]=="diagnose":
        lock = json.loads((t.public/"locked.json").read_text())
        assert lock["training"]==t.sha(t.public/"training.jsonl") and lock["code"]==t.sha(Path(__file__))
        rows = []
        for job,entry in zip(t.jobs,(t.public/"training.jsonl").read_text().splitlines(),strict=True):
            assert load(job)[0]["checkpoint"]==json.loads(entry)["checkpoint"]
            result = evaluate(job)
            rows.append(result)
            t.write(t.work/"runs"/("%d_%d"%job)/"diagnosis.json",result)
            print(job,"verified",flush=True)
        with (t.public/"diagnosis.jsonl").open("x",newline="\n") as f:
            for row in rows:
                print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f)
        decision = gate(rows)
        t.write(t.public/"gate.json",decision)
        print(decision)
