"""Trace static activity information through source checkpoints, without refitting."""
import sys
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import score_replay_v6 as score
from src import replay_v6 as v


@torch.no_grad()
def trace(r):
    h,s,k = r["hold"],r["seed"],r["method"]
    folder = v.path("B",(k,h,s)) if k!="bn" else v.t.work/"runs"/f"{h}_{s}"
    assert v.sha(folder/"best.pt")==r["checkpoint"]
    net = v.model(k,v.t.args_for(s))
    net.load_state_dict(torch.load(folder/"best.pt",weights_only=True)["weights"])
    net.eval()
    sites = [i for i in v.sites if i!=h]
    for site in sites:
        x,y = v.t.source(site,"validate")
        x = x[y<4]
        stats = {}
        def record(name,a):
            a = a.flatten(1)
            assert len(a)==80 and torch.isfinite(a).all()
            stats[name] = dict(unique=int(torch.unique(a,dim=0).size(0)),
                               zero_rows=int((a.abs().sum(1)==0).sum()),
                               spread=float((a.amax(0)-a.amin(0)).max()))
        record("input",x)
        for name,block in [("conv1",net.featurizer.conv1),("conv2",net.featurizer.conv2)]:
            for i,layer in enumerate(block):
                x = layer(x)
                record(name+"_"+str(i),x)
        z = net.bottleneck(x.flatten(1))
        record("embedding",z)
        pred = net.classifier(z).argmax(1)
        yield dict(method=k,hold=h,seed=s,site=site,stats=stats,labels=torch.bincount(pred,minlength=19).tolist())


if __name__=="__main__":
    v.setup()
    rows = [q for r in score.lines(v.out/"B_scores.jsonl") for q in trace(r)]
    score.write_lines(v.out/"B_static.jsonl",rows)
    for r in rows:
        if r["stats"]["embedding"]["unique"]==1:
            print(r)
