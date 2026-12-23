"""Source-side static-class and feature diagnostics. Uses no outer records."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import score_replay_v6 as score
from src import replay_v6 as v


@torch.no_grad()
def probe(row):
    kind,h,seed = row["method"],row["hold"],row["seed"]
    folder = v.path("B",(kind,h,seed)) if kind!="bn" else v.t.work/"runs"/f"{h}_{seed}"
    assert v.sha(folder/"best.pt")==row["checkpoint"]
    net = v.model(kind,v.t.args_for(seed))
    net.load_state_dict(torch.load(folder/"best.pt",weights_only=True)["weights"])
    net.eval()
    known = [v.t.source(s,"validate") for s in v.sites if s!=h]
    x,y = [torch.cat(g) for g in zip(*known)]
    p = v.b.predict([net.network],x)
    cm = v.b.cm(y,p)
    fixed = x[y<4][:64]
    logits = net.predict(fixed)
    gap = (logits-torch.cat([net.predict(a) for a in fixed.split(1)])).abs().max()
    times = []
    for i in range(31):
        start = time.perf_counter()
        net.predict(fixed)
        times.append((time.perf_counter()-start)*1e6)
    # Static-class separation on the two known sites, by layer (centroid scatter / residual).
    ratios = []
    for a,z in known:
        a,z = a[z<4],z[z<4]
        site = []
        for layer in (net.featurizer.conv1,net.featurizer.conv2,net.bottleneck):
            if layer is net.bottleneck:
                a = a.flatten(1)
            a = layer(a)
            feat = a.flatten(1).double()
            center = torch.stack([feat[z==k].mean(0) for k in range(4)])
            within = (feat-center[z]).square().sum()
            between = (center[z]-feat.mean(0)).square().sum()
            site.append(dict(between=float(between),within=float(within),
                             ratio=float(between/within) if within>0 else None))
        ratios.append(site)
    return dict(method=kind,hold=h,seed=seed,cm=cm,static_scatter=ratios,
                batch64_us_median=float(np.median(times[1:])),max_logit_difference=float(gap),
                parameters=sum(a.numel() for a in net.parameters()),
                buffer_elements=sum(a.numel() for a in net.buffers()))


if __name__=="__main__":
    v.setup()
    rows = [probe(r) for r in score.lines(v.out/"B_scores.jsonl")]
    score.write_lines(v.out/"B_known.jsonl",rows)
    for kind in v.groups:
        group = [r for r in rows if r["method"]==kind]
        print(kind,np.mean([v.b.metrics(r["cm"])["f1"] for r in group]),
              np.median([[l["between"] for l in site] for r in group for site in r["static_scatter"]],axis=0),
              np.median([r["batch64_us_median"] for r in group]),group[0]["buffer_elements"],
              max(r["max_logit_difference"] for r in group))
