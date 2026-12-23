"""Observe only the original training trajectories with unresolved floor events."""
from concurrent.futures import ThreadPoolExecutor
import importlib
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.replay_v7 import v, records, work, key, weights, floor, write_lines


def trace(r,folder):
    mod = importlib.import_module("alg.algs.SDMix")
    refresh,update = v.t.fast.update_r,mod.SDMix.update
    pairs,beta = mod.random_pairs_of_minibatches_by_domainperm,np.random.beta
    seen,draws,events,steps = [],[],[],[]

    def sample(*args):
        seen.extend(pairs(*args))
        return seen

    def draw(*args):
        draws.append(beta(*args))
        return draws[-1]

    def radius(net,loaders,n):
        zeros = []
        def capture(m,inputs,z):
            zeros.append(z.flatten(1).amax(1)==0)
        handle = net.featurizer.conv2[2].register_forward_hook(capture)
        refresh(net,loaders,n)
        handle.remove()
        for site,l,z,rr in zip(r["sites"],loaders,torch.cat(zeros).chunk(2),net.class_r,strict=True):
            y = l.dataset.tensors[1]
            dead = torch.bincount(y[z],minlength=n)
            events.append(dict(step=len(steps),site=site,dead=dead.tolist(),radius=rr.tolist(),
                               shift=net.featurizer.conv2[1].bias.mean().item()))

    def observe(net,*args):
        logits,dead = [],[]
        def read_logits(m,inputs,z):
            logits.append(z.detach())
        def read_dead(m,inputs,z):
            dead.append((z.detach().flatten(1).amax(1)==0).sum().item())
        h1 = net.classifier.register_forward_hook(read_logits)
        h2 = net.featurizer.conv2[2].register_forward_hook(read_dead)
        loss = update(net,*args)
        h1.remove()
        h2.remove()
        ce = 0.
        for ((_,a,i),(_,b,j)),lam,p in zip(seen,draws,logits,strict=True):
            x = net.class_r[int(i[0])][a]*lam
            y = net.class_r[int(j[0])][b]*(1-lam)
            logp = p.log_softmax(1)
            ix = torch.arange(len(p))
            ce -= ((x*logp[ix,a]+y*logp[ix,b])/(x+y)).mean().item()/2
        seen.clear()
        draws.clear()
        norms = [torch.stack([p.grad.norm() for p in layer.parameters()
                             if p.grad is not None]).norm().item() for layer in
                 (net.featurizer.conv1,net.featurizer.conv2,net.bottleneck,net.classifier)]
        steps.append([loss["class"],ce,sum(dead),*norms])
        if len(steps)==1:
            assert loss["class"]==r["trace"][0][1]
        return loss

    job = (r["method"],r["hold"],r["seed"])
    with patch.object(v.t.fast,"update_r",radius), patch.object(mod.SDMix,"update",observe), \
         patch.object(mod,"random_pairs_of_minibatches_by_domainperm",sample),patch.object(np.random,"beta",draw):
        new = v.train("B",job,folder,False)
    v.save(folder/"result.json",new)
    write_lines(folder/"refresh.jsonl",events)
    np.save(folder/"steps.npy",np.array(steps))
    assert len(steps)==8016 and np.isfinite(steps).all()
    assert all(new[k]==r[k] for k in ("trace","guards","step","best"))
    assert sum(a<floor for e in events for a in e["radius"])==r["guards"]
    old = weights(r)
    state = torch.load(folder/"best.pt",weights_only=True)["weights"]
    assert old.keys()==state.keys() and all(torch.equal(state[k],a) for k,a in old.items())
    v.save(folder/"verified.json",dict(job=key(r),original=r["checkpoint"],trace=len(new["trace"]),
           tensors=len(old),files={p.name:v.sha(p) for p in folder.iterdir()}))


def launch(r):
    k = key(r)
    folder = work/k
    if (folder/"verified.json").exists():
        return
    folder.mkdir()
    with (work/(k+".log")).open("x") as f:
        subprocess.run([sys.executable,"-B",__file__,k],stdout=f,stderr=subprocess.STDOUT,check=True)
    print(k,"matched",flush=True)


if __name__=="__main__":
    jobs = {key(r):r for r in records() if r["guards"]}
    if sys.argv[1]=="all":
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(launch,jobs.values()))
    else:
        v.setup()
        trace(jobs[sys.argv[1]],work/sys.argv[1])
