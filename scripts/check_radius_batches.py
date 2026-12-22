"""Post-hoc source-only batch composition probe. No updates or target features."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_radius_sources import r, ActNetwork, var_size, feat_bottleneck, feat_classifier, tab


@torch.no_grad()
def compare(job, ref):
    name, arm, block, hold, seed = job
    assert (name,arm) == ("position","raw")
    ck = r.v.work/"runs"/r.v.key(job)/"best.pt"
    assert r.v.sha(ck)==ref["checkpoint"]
    weights = torch.load(ck,weights_only=True,map_location="cpu")["weights"]
    var_size[name] = dict(in_size=9,ker_size=9,fc_size=800)
    net = torch.nn.Sequential(ActNetwork(name),feat_bottleneck(800,256,"bn"),feat_classifier(19,256))
    net.load_state_dict({k.removeprefix("network."):v for k,v in weights.items() if k.startswith("network.")})
    for layer in net.modules():
        if isinstance(layer,(torch.nn.BatchNorm1d,torch.nn.BatchNorm2d)):
            layer.track_running_stats = False
    net.train()
    sources = []
    for site in range(5):
        if site == hold:
            continue
        x,y = r.v.fetch(name,arm,block,site,0)
        order = np.random.RandomState(site).permutation(len(y))
        sources.append((x[order],y[order]))
    xs, ys = (torch.stack(t) for t in zip(*sources))
    assert xs.shape[:2] == (4,4864)
    single, mixed = [], []
    for x,y in sources:
        pred = torch.cat([net(a).argmax(1) for a in x.split(64)])
        single.append((pred==y).sum().item())
    for a,b in zip(xs.split(16,dim=1),ys.split(16,dim=1),strict=True):
        pred = net(a.flatten(0,1)).argmax(1)
        mixed.append((pred==b.flatten()).sum().item())
    assert all(torch.equal(v,weights["network."+k]) for k,v in net.state_dict().items())
    return dict(block=block,hold=hold,seed=seed,n=ys.numel(),single_hits=sum(single),mixed_hits=sum(mixed),
                checkpoint=ref["checkpoint"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    r.v.old.check()
    rows = [compare(j,x) for j,x in r.references().items() if j[:2]==("position","raw")]
    assert len(rows)==45
    tab(Path("artifacts/radius_v4/batches.csv"), rows, True)
    print("single and mixed",np.mean([[x["single_hits"],x["mixed_hits"]] for x in rows],axis=0)/19456)
